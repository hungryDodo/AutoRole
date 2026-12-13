"""Compare full, deterministic host workloads with the pinned pre-cleanup code."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import ModuleType

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data import gas_records
from autorole.export.host_replay import HostReplay, build_library, fixture_io, reference_replay
from autorole.export.integer_reference import IntegerAutoRoleReference

PLAN = yaml.safe_load((ROOT / "configs/maintenance/host_performance.yaml").read_text())
BASE = PLAN["baseline_commit"]
HEADER = ROOT / "firmware/nrf52840/generated/continuous_role_trajectory_v1/weights_autorole.h"


def original(path):
    # Execute only the pinned version of the project's own two reference modules.
    source = subprocess.check_output(["git", "show", f"{BASE}:src/autorole/{path}.py"], cwd=ROOT)
    name = "autorole." + path.replace("/", "._before_")
    module = sys.modules[name] = ModuleType(name)
    module.__package__ = name.rpartition(".")[0]
    exec(compile(source, f"{BASE}:{path}", "exec"), module.__dict__)
    return module


def digest(result):
    if isinstance(result, bytes):
        return sha256(result).hexdigest()
    h = sha256()
    for key, value in sorted(result.items()):
        h.update(key.encode())
        if isinstance(value, np.ndarray):
            h.update(str((value.shape, value.dtype.str)).encode())
            h.update(value.tobytes())
        else:
            h.update(json.dumps(value).encode())
    return h.hexdigest()


def measure(plan, functions, expected):
    times = {name: [] for name in functions}
    for i in range(-plan["warmup"], plan["rounds"]):
        for name in (list(functions) if i % 2 == 0 else reversed(functions)):
            count = plan["calls_per_round"][name] if i >= 0 else 1
            run = functions[name]
            start = perf_counter_ns()
            results = [run() for _ in range(count)]
            elapsed = perf_counter_ns() - start
            for value in results:
                if digest(value) != expected:
                    raise ValueError(f"{name} output mismatch")
            del results
            if i >= 0:
                times[name].append(elapsed / count)
    med = {k: median(v) for k, v in times.items()}
    return dict(ns_per_call=times, median_ns=med, output_sha256=expected,
                speedup={k: med["baseline"] / t for k, t in med.items()})


def rows(width):
    # Distinct sensor values, all nodes and all 80 seconds plus the tail.
    for ms in range(0, 80001, 10):
        fields = [str(ms)] + ["0"] * 10
        for node in range(9):
            if width == 92 or node:
                fields.append("1")
            fields.extend(f"{100 + node*3 + c + ms//4000}.{(ms*37+c*17)%100000:05d}" for c in range(8))
        yield (" ".join(fields) + "\n").encode("ascii")


def benchmark(case, so):
    if case == "trajectory":
        inputs, truth = fixture_io()
        old = original("export/integer_reference").IntegerAutoRoleReference.from_header(HEADER)
        current = IntegerAutoRoleReference.from_header(HEADER)
        start = perf_counter_ns()
        build_library(so)
        build = perf_counter_ns() - start
        native = HostReplay(so)
        result = measure(PLAN["primary"], {"baseline": lambda: reference_replay(inputs, old),
            "numpy": lambda: reference_replay(inputs, current), "native": lambda: native.replay(inputs)}, digest(truth))
        result.update(input_sha256=digest(inputs), input_bytes=len(inputs), output_bytes=len(truth))
    else:
        width = int(case)
        data = list(rows(width))
        before = original("data/gas_records").transform_lines
        start = perf_counter_ns()
        subprocess.run(["cc", "-O3", "-std=c99", "-fPIC", "-shared",
                        str(ROOT / "src/autorole/data/gas_records_fast.c"), "-o", str(so)], check=True)
        build = perf_counter_ns() - start
        os.environ["AUTOROLE_GAS_RECORDS_FAST_PATH"] = str(so)
        if gas_records._native_sums(data, width) is None:
            raise ValueError("native grammar was not exercised")
        result = measure(PLAN["secondary"], {"baseline": lambda: before(data),
            "native": lambda: gas_records.transform_lines(data)}, digest(before(data)))
        result.update(input_sha256=digest(b"".join(data)), input_bytes=sum(map(len, data)))
    compiler = "g++" if case == "trajectory" else "cc"
    return dict(result, case=case, build_ns=build, baseline=BASE, python=platform.python_version(),
                numpy=np.__version__, platform=platform.platform(),
                cpu=next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                          if s.startswith("model name")), "unknown"),
                compiler=subprocess.check_output([compiler, "--version"], text=True).splitlines()[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["trajectory", "91", "92"])
    with TemporaryDirectory() as tmp:
        print(json.dumps(benchmark(parser.parse_args().case, Path(tmp) / "bench.so"), indent=2))
