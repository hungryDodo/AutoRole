from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from autorole.models.sensor_quantization import (
    build_affine_q7_sensor_contract,
    legacy_prequantized_q7_contract,
    quantize_raw_sensor_q7,
    sensor_input_contract_from_config,
    validate_sensor_input_contract,
)
from autorole.data.types import NormalizationStats
from autorole.utils.config import load_config


def _data():
    return SimpleNamespace(
        x=np.zeros((3, 1, 2), dtype=np.float32),
        normalization=NormalizationStats(
            mean=np.asarray([10.0, -2.0], dtype=np.float32),
            std=np.asarray([4.0, 8.0], dtype=np.float32),
            channel_names=["temperature", "pressure"],
            contract={"method": "q7_robust_symmetric", "fit_split": "train_only"},
        ),
    )


def test_affine_sensor_contract_is_config_owned_and_canonical() -> None:
    contract = build_affine_q7_sensor_contract(_data())
    cfg = deepcopy(load_config("configs/qat_q7_smoke.yaml"))
    cfg["model"]["sensor_dim"] = 2
    cfg["model"]["quantization"]["sensor_input"] = contract

    assert sensor_input_contract_from_config(cfg) == contract
    assert contract["encoding"] == "affine_normalize_then_q0.7"
    assert contract["denominator"] == [4.0, 8.0]
    assert contract["normalization_contract"]["fit_split"] == "train_only"


def test_missing_contract_remains_an_explicit_legacy_baseline() -> None:
    cfg = deepcopy(load_config("configs/qat_q7_smoke.yaml"))
    expected = legacy_prequantized_q7_contract(cfg["model"]["sensor_dim"])

    assert sensor_input_contract_from_config(cfg) == expected
    assert "unspecified_frontend" in expected["encoding"]


def test_exported_header_binds_affine_sensor_frontend(tmp_path: Path) -> None:
    import torch
    from autorole.export.int8_export import export_model_header
    from autorole.models.cell import AutoRoleCell

    cfg = deepcopy(load_config("configs/qat_q7_smoke.yaml"))
    cfg["model"]["sensor_dim"] = 2
    cfg["model"]["quantization"]["sensor_input"] = build_affine_q7_sensor_contract(
        _data()
    )
    model = AutoRoleCell(cfg)
    checkpoint = tmp_path / "qat.pt"
    torch.save({"model": model.state_dict(), "cfg": cfg}, checkpoint)

    header = tmp_path / "weights.h"
    export_model_header(cfg, checkpoint, header)
    text = header.read_text(encoding="utf-8")
    assert "AUTOROLE_SENSOR_FRONTEND_AFFINE_Q7 1" in text
    assert "autorole_sensor_normalization_mean[2] = {10.0f, -2.0f}" in text
    assert "autorole_sensor_normalization_denominator[2] = {4.0f, 8.0f}" in text


def test_raw_sensor_reference_uses_q7_rounding_and_saturation() -> None:
    contract = build_affine_q7_sensor_contract(_data())
    raw = np.asarray(
        [
            [10.0, -2.0],
            [12.0, -10.0],
            [6.0, 6.0],
            [10.015625, -2.03125],
        ]
    )

    np.testing.assert_array_equal(
        quantize_raw_sensor_q7(raw, contract),
        np.asarray([[0, 0], [64, -128], [-128, 127], [1, -1]], dtype=np.int8),
    )


@pytest.mark.parametrize(
    "change",
    [
        lambda value: value.update(denominator=[1.0]),
        lambda value: value.update(denominator=[1.0, 0.0]),
        lambda value: value.update(channel_names=["same", "same"]),
        lambda value: value.update(rounding="ties_to_even"),
    ],
)
def test_affine_sensor_contract_fails_closed(change) -> None:
    contract = build_affine_q7_sensor_contract(_data())
    change(contract)
    with pytest.raises(ValueError):
        validate_sensor_input_contract(contract, 2)


ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ROOT / "firmware/nrf52840/include"


def _compile(tmp_path, code, *extra):
    compiler = shutil.which("g++")
    assert compiler, "host C++ goldens require g++"
    source = tmp_path / "golden.cpp"
    source.write_text(code, encoding="utf-8")
    binary = tmp_path / "golden"
    result = subprocess.run(
        [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(tmp_path),
         "-I", str(INCLUDE), str(source), *map(str, extra), "-o", str(binary)],
        capture_output=True, text=True, timeout=10,
    )
    return result, binary


@pytest.fixture(scope="module")
def affine_cpp(tmp_path_factory):
    result, binary = _compile(tmp_path_factory.mktemp("affine_q7"), r'''
#include "sensor_source_quantize.h"
#include <cassert>
#include <iostream>
#include <limits>
int main(int argc, char**) {
  if (argc > 1) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const double bad[][3] = {{nan,0,1},{inf,0,1},{-inf,0,1},{0,nan,1},
      {0,inf,1},{0,-inf,1},{0,0,nan},{0,0,inf},{0,0,-inf},{0,0,0},{0,0,-1}};
    for (const auto& row : bad) {
      int8_t q = 42;
      assert(!sensor_source_quantize_affine_q7(row[0],row[1],row[2],&q));
      assert(q == 0);
    }
    assert(!sensor_source_quantize_affine_q7(0,0,1,nullptr));
    const double huge = std::numeric_limits<double>::max();
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double extreme[][4] = {{huge,-huge,huge,127},{-huge,huge,huge,-128},
                                 {1,0,tiny,127},{-1,0,tiny,-128}};
    for (const auto& row : extreme) {
      int8_t q = 0;
      assert(sensor_source_quantize_affine_q7(row[0],row[1],row[2],&q));
      assert(q == static_cast<int8_t>(row[3]));
    }
    std::cout << "invalid_inputs_fail_closed\n";
    return 0;
  }
  double raw, mean, denominator;
  while (std::cin >> raw >> mean >> denominator) {
    int8_t q = 42;
    assert(sensor_source_quantize_affine_q7(raw,mean,denominator,&q));
    std::cout << static_cast<int>(q) << '\n';
  }
}
''')
    assert result.returncode == 0, result.stderr
    return binary


@pytest.mark.parametrize("mean,denominator", [
    ([10.0, -2.0], [4.0, 8.0]),
    ([0.0, 0.0], [1.0, 1.0]),
    ([float(np.float32(140.9954)), -0.02], [float(np.float32(18.4466)), 0.03125]),
])
def test_cpp_affine_q7_matches_raw_sensor_reference(affine_cpp, mean, denominator):
    contract = build_affine_q7_sensor_contract(_data())
    contract.update(mean=mean, denominator=denominator)
    rng = np.random.default_rng(20261020)
    random = rng.normal(size=(1024, 2)) * np.asarray(denominator) * 3 + mean
    # Include adjacent floating-point values, not just exactly representable ties.
    levels = np.arange(-260, 260, dtype=np.float64) / 256
    levels = np.concatenate((levels, np.nextafter(levels, np.inf), np.nextafter(levels, -np.inf)))
    boundary = levels[:, None] * denominator + mean
    raw = np.vstack((random, boundary, [[1e300, -1e300], [-1e300, 1e300]]))
    request = "\n".join(
        f"{value:.17g} {mean:.17g} {denominator:.17g}"
        for row in raw for value, mean, denominator in
        zip(row, contract["mean"], contract["denominator"])
    ) + "\n"
    result = subprocess.run([str(affine_cpp)], input=request, capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    actual = np.asarray([int(value) for value in result.stdout.splitlines()], dtype=np.int8)
    np.testing.assert_array_equal(actual.reshape(raw.shape), quantize_raw_sensor_q7(raw, contract))


def test_cpp_affine_q7_rejects_invalid_inputs(affine_cpp):
    result = subprocess.run([str(affine_cpp), "invalid"], capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "invalid_inputs_fail_closed\n"


def test_sensor_reference_import_does_not_load_torch():
    result = subprocess.run(
        [sys.executable, "-B", "-c", "from autorole.models.sensor_quantization import quantize_raw_sensor_q7; "
         "import sys; assert 'torch' not in sys.modules"],
        capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 0, result.stderr


def _driver_stubs(tmp_path, affine):
    zephyr = tmp_path / "zephyr"
    (zephyr / "drivers").mkdir(parents=True)
    (zephyr / "device.h").write_text('''#pragma once
struct device {};
extern bool test_ready;
inline bool device_is_ready(const device*) { return test_ready; }
#define DEVICE_DT_GET_ONE(name) reinterpret_cast<const device*>(1)
''')
    (zephyr / "devicetree.h").write_text("#pragma once\n")
    (zephyr / "drivers/sensor.h").write_text('''#pragma once
#include <stdint.h>
#include <zephyr/device.h>
struct sensor_value { int32_t val1; int32_t val2; };
enum sensor_channel { SENSOR_CHAN_DIE_TEMP };
extern int test_fetch, test_get;
extern sensor_value test_value;
inline int sensor_sample_fetch(const device*) { return test_fetch; }
inline int sensor_channel_get(const device*, sensor_channel, sensor_value* out) {
  *out = test_value; return test_get;
}
''')
    definition = "" if affine is None else f"#define AUTOROLE_SENSOR_FRONTEND_AFFINE_Q7 {affine}\n"
    (tmp_path / "weights_autorole.h").write_text("#pragma once\n" + definition)


DRIVER_HARNESS = r'''
#include "autorole_config.h"
#include "sensor_source.h"
#include <cassert>
#include <cstring>
#if AUTOROLE_ONCHIP_TEMP
#include <zephyr/drivers/sensor.h>
bool test_ready = true;
int test_fetch = 0, test_get = 0;
sensor_value test_value = {25,250000};
#endif
int main() {
  int8_t q[2] = {99,99}; uint8_t mask[2] = {99,99};
  assert(sensor_source_init());
  assert(!sensor_source_sample(0,nullptr,mask));
  assert(!sensor_source_sample(0,q,nullptr));
  assert(sensor_source_sample(0,q,mask));
#if AUTOROLE_ONCHIP_TEMP
  assert(q[0] == 101 && q[1] == 0 && mask[0] == 1 && mask[1] == 0);
  assert(std::strcmp(sensor_source_name(),"nrf52840_die_temp_quarter_celsius_masked_v1") == 0);
  test_value = {-1,-250000}; assert(sensor_source_sample(0,q,mask)); assert(q[0] == -5);
  test_value = {32,0}; assert(sensor_source_sample(0,q,mask)); assert(q[0] == 127);
  test_value = {-33,0}; assert(sensor_source_sample(0,q,mask)); assert(q[0] == -128);
  test_fetch = -1; assert(!sensor_source_sample(0,q,mask));
  assert(q[0] == 0 && q[1] == 0 && mask[0] == 0 && mask[1] == 0);
  test_fetch = 0; test_get = -1; assert(!sensor_source_sample(0,q,mask));
  assert(mask[0] == 0 && mask[1] == 0);
  test_get = 0; test_ready = false; assert(!sensor_source_init());
  assert(!sensor_source_sample(0,q,mask)); assert(mask[0] == 0 && mask[1] == 0);
#else
  assert(q[0] == -32 && q[1] == -25 && mask[0] == 1 && mask[1] == 1);
  assert(sensor_source_sample(65535,q,mask)); assert(q[0] == 31 && q[1] == -26);
  assert(std::strcmp(sensor_source_name(),"deterministic_replay_v1") == 0);
#endif
}
'''


@pytest.mark.parametrize("temp,affine", [(0, 1), (1, None), (1, 0), (1, 1)])
def test_production_driver_preserves_legacy_and_rejects_ambiguous_affine_temp(tmp_path, temp, affine):
    _driver_stubs(tmp_path, affine)
    result, binary = _compile(
        tmp_path, DRIVER_HARNESS, ROOT / "firmware/nrf52840/src/sensor_source.cpp",
        f"-DAUTOROLE_ONCHIP_TEMP={temp}", "-Wno-unused-parameter",
    )
    if temp and affine == 1:
        assert result.returncode != 0
        assert "explicit" in result.stderr and "mapping" in result.stderr
        return
    assert result.returncode == 0, result.stderr
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
