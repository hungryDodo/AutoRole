from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
FIRMWARE = ROOT / "firmware/nrf52840"
TRAJECTORY = FIRMWARE / "generated/continuous_role_trajectory_v1"


HARNESS = r"""
#include <stdio.h>
#include "trajectory_replay.h"

int main() {
  const TrajectoryReplayResult result = autorole_replay_continuous_trajectory();
  printf("%08x|%u|%u\n", static_cast<unsigned int>(result.actual_output_crc32),
         static_cast<unsigned int>(result.failed_step),
         static_cast<unsigned int>(result.exact));
  return result.exact == 1U ? 0 : 1;
}
"""


def test_production_cpp_replays_the_continuous_trajectory_exactly(tmp_path: Path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required for the trajectory replay golden")
    harness = tmp_path / "trajectory_harness.cpp"
    binary = tmp_path / "trajectory_harness"
    harness.write_text(HARNESS, encoding="utf-8")
    definitions = (
        "-DAUTOROLE_SENSOR_DIM=1",
        "-DAUTOROLE_HIDDEN_DIM=16",
        "-DAUTOROLE_MESSAGE_DIM=8",
        "-DAUTOROLE_TASK_DIM=1",
        "-DAUTOROLE_META_DIM=4",
        "-DAUTOROLE_SENSOR_EMBED_DIM=16",
        "-DAUTOROLE_MSG_EMBED_DIM=16",
        "-DAUTOROLE_STATE_DEPTH=2",
        "-DAUTOROLE_ROLE_COUNT=5",
        "-DAUTOROLE_MAX_NEIGHBORS=6",
    )
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            f"-I{FIRMWARE / 'include'}",
            f"-I{TRAJECTORY}",
            *definitions,
            str(harness),
            str(FIRMWARE / "src/dense_q7.cpp"),
            str(FIRMWARE / "src/int8_nn.cpp"),
            str(FIRMWARE / "src/mailbox.cpp"),
            str(FIRMWARE / "src/roles.cpp"),
            str(FIRMWARE / "src/trajectory_replay.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    completed = subprocess.run(
        [str(binary)], check=True, capture_output=True, text=True
    )
    assert completed.stdout.strip() == "d93334c1|65535|1"
