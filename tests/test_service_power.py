from __future__ import annotations

from dataclasses import replace

import pytest

from autorole.hardware.service_power import (
    ConnectionState,
    PpkPowerRoute,
    PowerState,
    ServiceMode,
    ServicePowerState,
    ServicePowerViolation,
    SolderBridgeState,
    Sw6Position,
    Sw10Position,
    active_target_sources,
    validate_service_state,
    validate_transition,
)


def measurement_state() -> ServicePowerState:
    return ServicePowerState(
        sw6=Sw6Position.NRF_ONLY,
        sw10=Sw10Position.ON,
        sb40=SolderBridgeState.CLOSED,
        ppk_output=PowerState.ON,
        ppk_effective_mv=3000,
        ppk_power_route=PpkPowerRoute.P21_VEXT,
        ppk_digital_path=ConnectionState.CONNECTED,
        j2_support=PowerState.ON,
        j3_target=PowerState.OFF,
        other_target_supply=PowerState.OFF,
    )


def isolated_state(*, sw6: Sw6Position = Sw6Position.DEFAULT) -> ServicePowerState:
    return ServicePowerState(
        sw6=sw6,
        sw10=Sw10Position.OFF,
        sb40=SolderBridgeState.CLOSED,
        ppk_output=PowerState.OFF,
        ppk_effective_mv=0,
        ppk_power_route=PpkPowerRoute.ISOLATED,
        ppk_digital_path=ConnectionState.ISOLATED,
        j2_support=PowerState.OFF,
        j3_target=PowerState.OFF,
        other_target_supply=PowerState.OFF,
    )


def p22_standby_state() -> ServicePowerState:
    return ServicePowerState(
        sw6=Sw6Position.DEFAULT,
        sw10=Sw10Position.OFF,
        sb40=SolderBridgeState.OPEN,
        ppk_output=PowerState.OFF,
        ppk_effective_mv=0,
        ppk_power_route=PpkPowerRoute.P22_VDD_NRF,
        ppk_digital_path=ConnectionState.CONNECTED,
        j2_support=PowerState.ON,
        j3_target=PowerState.OFF,
        other_target_supply=PowerState.OFF,
    )


def test_fixed_p22_fixture_changes_only_ppk_output_state() -> None:
    standby = p22_standby_state()
    powered = replace(
        standby,
        ppk_output=PowerState.ON,
        ppk_effective_mv=3000,
    )

    assert active_target_sources(standby) == ()
    assert validate_service_state(standby) is ServiceMode.P22_STANDBY
    assert active_target_sources(powered) == ("ppk",)
    assert validate_transition(standby, powered) is ServiceMode.P22_POWERED
    assert validate_transition(powered, standby) is ServiceMode.P22_STANDBY


def test_p22_route_rejects_closed_sb40_parallel_supply() -> None:
    powered = replace(
        p22_standby_state(),
        sb40=SolderBridgeState.CLOSED,
        ppk_output=PowerState.ON,
        ppk_effective_mv=3000,
    )

    with pytest.raises(ServicePowerViolation, match="parallel target supplies"):
        validate_service_state(powered)


def test_ppk_powered_flash_changes_only_sw6_after_j2_is_on():
    measuring = measurement_state()
    flashing = replace(measuring, sw6=Sw6Position.DEFAULT)

    assert active_target_sources(measuring) == ("ppk",)
    assert validate_service_state(measuring) is ServiceMode.MEASUREMENT
    assert validate_transition(measuring, flashing) is ServiceMode.PPK_POWERED_FLASH
    assert validate_transition(flashing, measuring) is ServiceMode.MEASUREMENT


def test_measurement_requires_powered_j2_support_domain():
    with pytest.raises(ServicePowerViolation, match="approved service topology"):
        validate_service_state(
            replace(measurement_state(), j2_support=PowerState.OFF),
            expected=ServiceMode.MEASUREMENT,
        )


def test_ppk_off_sw10_on_sw6_default_fails_closed():
    forbidden = replace(
        measurement_state(),
        sw6=Sw6Position.DEFAULT,
        ppk_output=PowerState.OFF,
        ppk_effective_mv=0,
    )

    with pytest.raises(ServicePowerViolation, match="unpowered target.*service signals"):
        validate_service_state(forbidden)


def test_standard_j2_flash_starts_only_from_fully_isolated_state():
    isolated = isolated_state()
    flashing = replace(isolated, j2_support=PowerState.ON)

    assert validate_service_state(isolated) is ServiceMode.ISOLATED
    assert active_target_sources(flashing) == ("j2",)
    assert validate_transition(isolated, flashing) is ServiceMode.J2_POWERED_FLASH
    assert validate_transition(flashing, isolated) is ServiceMode.ISOLATED


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"ppk_power_route": PpkPowerRoute.P21_VEXT}, "approved service topology"),
        ({"ppk_digital_path": ConnectionState.CONNECTED}, "approved service topology"),
        ({"sw10": Sw10Position.ON}, "unpowered target"),
    ],
)
def test_j2_flash_rejects_incomplete_ppk_isolation(changes, message):
    candidate = replace(isolated_state(), j2_support=PowerState.ON, **changes)

    with pytest.raises(ServicePowerViolation, match=message):
        validate_service_state(candidate, expected=ServiceMode.J2_POWERED_FLASH)


def test_measurement_contract_requires_nrf_only_sw10_on_ppk_on_and_j3_off():
    valid = measurement_state()
    invalid_states = (
        replace(valid, sw6=Sw6Position.DEFAULT),
        replace(valid, sw10=Sw10Position.OFF),
        replace(valid, ppk_output=PowerState.OFF, ppk_effective_mv=0),
        replace(valid, j3_target=PowerState.ON),
        replace(valid, ppk_effective_mv=2999),
    )

    for candidate in invalid_states:
        with pytest.raises(ServicePowerViolation):
            validate_service_state(candidate, expected=ServiceMode.MEASUREMENT)


@pytest.mark.parametrize(
    ("field", "unknown"),
    [
        ("sw6", Sw6Position.UNKNOWN),
        ("sw10", Sw10Position.UNKNOWN),
        ("sb40", SolderBridgeState.UNKNOWN),
        ("ppk_output", PowerState.UNKNOWN),
        ("ppk_power_route", PpkPowerRoute.UNKNOWN),
        ("ppk_digital_path", ConnectionState.UNKNOWN),
        ("j2_support", PowerState.UNKNOWN),
        ("j3_target", PowerState.UNKNOWN),
        ("other_target_supply", PowerState.UNKNOWN),
        ("ppk_effective_mv", None),
    ],
)
def test_every_unknown_field_fails_closed(field, unknown):
    with pytest.raises(ServicePowerViolation, match=field):
        validate_service_state(replace(measurement_state(), **{field: unknown}))


def test_non_integer_ppk_voltage_fails_closed():
    with pytest.raises(ServicePowerViolation, match="non-negative integer"):
        validate_service_state(replace(measurement_state(), ppk_effective_mv=3000.0))


def test_parallel_target_supplies_fail_before_mode_classification():
    with pytest.raises(ServicePowerViolation, match="parallel target supplies"):
        validate_service_state(replace(measurement_state(), other_target_supply=PowerState.ON))

    j2_flash = replace(isolated_state(), j2_support=PowerState.ON)
    with pytest.raises(ServicePowerViolation, match="parallel target supplies"):
        validate_service_state(replace(j2_flash, j3_target=PowerState.ON))


def test_unpowered_target_rejects_connected_digital_or_onboard_debug_signals():
    digital_connected = replace(
        isolated_state(sw6=Sw6Position.NRF_ONLY),
        ppk_digital_path=ConnectionState.CONNECTED,
    )
    debug_connected = replace(
        measurement_state(),
        sw6=Sw6Position.DEFAULT,
        ppk_output=PowerState.OFF,
        ppk_effective_mv=0,
    )

    for candidate in (digital_connected, debug_connected):
        with pytest.raises(ServicePowerViolation, match="unpowered target"):
            validate_service_state(candidate)


def test_cross_route_transition_is_rejected_even_when_endpoints_are_valid():
    j2_flash = replace(isolated_state(), j2_support=PowerState.ON)

    with pytest.raises(ServicePowerViolation, match="not approved"):
        validate_transition(measurement_state(), j2_flash)


def test_isolated_state_can_set_sw6_default_before_j2_power_is_enabled():
    nrf_only = isolated_state(sw6=Sw6Position.NRF_ONLY)
    default = isolated_state(sw6=Sw6Position.DEFAULT)

    assert validate_transition(nrf_only, default) is ServiceMode.ISOLATED
