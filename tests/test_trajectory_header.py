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
        "e8d05e7a82ad4c5ee9a652e923ac4f53baaff8d68a85c2ca0ef2d0cb10a6ed97"
    )
