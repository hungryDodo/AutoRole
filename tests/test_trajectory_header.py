from pathlib import Path

from autorole.train.checkpoints import sha256_file
from autorole.train.continuous_role_trajectory import render_trajectory_header


ROOT = Path("firmware/nrf52840/generated/continuous_role_trajectory_v1")


def test_generated_trajectory_header_is_deterministic_and_current():
    manifest = ROOT / "node0_trajectory.json"
    header = ROOT / "trajectory_autorole.h"

    rendered = render_trajectory_header(manifest)

    assert rendered == header.read_text(encoding="utf-8")
    assert "AUTOROLE_TRAJECTORY_STEPS 256" in rendered
    assert "AUTOROLE_TRAJECTORY_RECORD_SIZE 122" in rendered
    assert "AUTOROLE_TRAJECTORY_EXPECTED_OUTPUT_CRC32 0xd93334c1U" in rendered
    assert sha256_file(ROOT / "weights_autorole.h") == (
        "396a5bc49f200fb38a401e5ecd794f4d5e41b3600c59ee8f1e2e0cf93281aa8c"
    )
