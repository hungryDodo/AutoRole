from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "firmware/nrf52840/runtime_profile"


def test_runtime_profile_is_standalone_bounded_and_no_rf() -> None:
    cmake = (PROFILE / "CMakeLists.txt").read_text(encoding="utf-8")
    config = (PROFILE / "prj.conf").read_text(encoding="utf-8")
    source = (PROFILE / "src/main.cpp").read_text(encoding="utf-8")

    assert "AUTOROLE_RUNTIME_PROFILE" in cmake
    assert "AUTOROLE_PROFILE_SCORED_STEPS must not exceed 4096" in cmake
    assert "AUTOROLE_EXPORT_CHECKPOINT_SHA256" in cmake
    assert "CONFIG_BT=n" in config
    assert "CONFIG_TIMING_FUNCTIONS=y" in config
    assert "runtime_usb_relay" not in cmake
    assert "ble_mailbox" not in cmake
    assert "ARP BOOT schema=message_aware_runtime_profile_v2" in source
    assert "operator=%s" in source
    assert "autorole_message_operator_name()" in source
    assert "AUTOROLE_PROFILE_NEIGHBORS <= AUTOROLE_MAX_NEIGHBORS" in source


def test_runtime_profile_keeps_fixture_updates_outside_timed_region() -> None:
    source = (PROFILE / "src/main.cpp").read_text(encoding="utf-8")
    prepare = source.index("prepare_step(step, &mailbox, sensor, mask);")
    start = source.index("timing_t start = timing_counter_get();")
    inference = source.index("autorole_step(&state, sensor, mask, &mailbox);")
    end = source.index("timing_t end = timing_counter_get();")
    digest = source.index("digest = state_digest(digest, state);")

    assert prepare < start < inference < end < digest
    assert "mailbox_update(" in source[:start]
    assert "printk(" not in source[start:end]
