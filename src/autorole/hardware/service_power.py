"""Fail-closed state contract for manual PPK2 and onboard J-Link service.

The module only validates declared physical state.  It has no hardware I/O and must not be
treated as evidence that a switch or supply actually changed.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import Enum


class PowerState(str, Enum):
    OFF = "off"
    ON = "on"
    UNKNOWN = "unknown"


class ConnectionState(str, Enum):
    ISOLATED = "isolated"
    CONNECTED = "connected"
    UNKNOWN = "unknown"


class PpkPowerRoute(str, Enum):
    ISOLATED = "isolated"
    P21_VEXT = "p21_vext"
    P22_VDD_NRF = "p22_vdd_nrf"
    UNKNOWN = "unknown"


class SolderBridgeState(str, Enum):
    OPEN = "open"
    CLOSED = "closed"
    UNKNOWN = "unknown"


class Sw6Position(str, Enum):
    NRF_ONLY = "nrf_only"
    DEFAULT = "default"
    UNKNOWN = "unknown"


class Sw10Position(str, Enum):
    OFF = "off"
    ON = "on"
    UNKNOWN = "unknown"


class ServiceMode(str, Enum):
    """The only complete physical states accepted by this contract."""

    ISOLATED = "isolated"
    MEASUREMENT = "measurement"
    PPK_POWERED_FLASH = "ppk_powered_flash"
    J2_POWERED_FLASH = "j2_powered_flash"
    P22_STANDBY = "p22_standby"
    P22_POWERED = "p22_powered"


class ServicePowerViolation(ValueError):
    """Raised when declared service power is unsafe, incomplete, or out of contract."""


@dataclass(frozen=True)
class ServicePowerState:
    """A complete declared snapshot of the target's service power topology.

    ``ppk_effective_mv`` is zero while output is off and the effective commanded voltage
    while it is on. ``ppk_power_route`` distinguishes the historical P21 VEXT route from
    the SB40-open P22 target-side route. ``j2_support`` describes the J2/interface-MCU
    domain. ``other_target_supply`` covers batteries, auxiliary rails, and every otherwise
    unmodelled target source.
    """

    sw6: Sw6Position
    sw10: Sw10Position
    sb40: SolderBridgeState
    ppk_output: PowerState
    ppk_effective_mv: int | None
    ppk_power_route: PpkPowerRoute
    ppk_digital_path: ConnectionState
    j2_support: PowerState
    j3_target: PowerState
    other_target_supply: PowerState


_UNKNOWN = {
    PowerState.UNKNOWN,
    ConnectionState.UNKNOWN,
    Sw6Position.UNKNOWN,
    Sw10Position.UNKNOWN,
    PpkPowerRoute.UNKNOWN,
    SolderBridgeState.UNKNOWN,
}


def _reject_unknown(state: ServicePowerState) -> None:
    for field in fields(state):
        value = getattr(state, field.name)
        if value in _UNKNOWN:
            raise ServicePowerViolation(f"{field.name} is unknown")
    if state.ppk_effective_mv is None:
        raise ServicePowerViolation("ppk_effective_mv is unknown")
    if not isinstance(state.ppk_effective_mv, int) or isinstance(state.ppk_effective_mv, bool):
        raise ServicePowerViolation("ppk_effective_mv must be a non-negative integer")
    if state.ppk_effective_mv < 0:
        raise ServicePowerViolation("ppk_effective_mv must be a non-negative integer")
    if state.ppk_output is PowerState.OFF and state.ppk_effective_mv != 0:
        raise ServicePowerViolation("PPK output off requires ppk_effective_mv=0")
    if state.ppk_output is PowerState.ON and state.ppk_effective_mv <= 0:
        raise ServicePowerViolation("PPK output on requires a positive effective voltage")


def active_target_sources(state: ServicePowerState) -> tuple[str, ...]:
    """Return declared target sources after validating that every field is known."""
    _reject_unknown(state)
    sources: list[str] = []
    if state.ppk_output is PowerState.ON and (
        state.ppk_power_route is PpkPowerRoute.P22_VDD_NRF
        or (
            state.ppk_power_route is PpkPowerRoute.P21_VEXT
            and state.sw10 is Sw10Position.ON
        )
    ):
        sources.append("ppk")
    if (
        state.j2_support is PowerState.ON
        and state.sw10 is Sw10Position.OFF
        and state.sb40 is SolderBridgeState.CLOSED
    ):
        sources.append("j2")
    if state.j3_target is PowerState.ON:
        sources.append("j3")
    if state.other_target_supply is PowerState.ON:
        sources.append("other")
    return tuple(sources)


def _validate_global_safety(state: ServicePowerState) -> tuple[str, ...]:
    sources = active_target_sources(state)
    if len(sources) > 1:
        raise ServicePowerViolation(f"parallel target supplies are forbidden: {sources}")

    onboard_debug_connected = (
        state.j2_support is PowerState.ON and state.sw6 is Sw6Position.DEFAULT
    )
    service_signal_connected = (
        state.ppk_digital_path is ConnectionState.CONNECTED or onboard_debug_connected
    )
    p22_standby = (
        state.sw6 is Sw6Position.DEFAULT
        and state.sw10 is Sw10Position.OFF
        and state.sb40 is SolderBridgeState.OPEN
        and state.ppk_output is PowerState.OFF
        and state.ppk_effective_mv == 0
        and state.ppk_power_route is PpkPowerRoute.P22_VDD_NRF
        and state.ppk_digital_path is ConnectionState.CONNECTED
        and state.j2_support is PowerState.ON
        and state.j3_target is PowerState.OFF
        and state.other_target_supply is PowerState.OFF
    )
    if not sources and service_signal_connected and not p22_standby:
        raise ServicePowerViolation("unpowered target has connected service signals")
    return sources


def _is_common_isolated(state: ServicePowerState) -> bool:
    return (
        state.sw10 is Sw10Position.OFF
        and state.ppk_power_route is PpkPowerRoute.ISOLATED
        and state.ppk_output is PowerState.OFF
        and state.ppk_effective_mv == 0
        and state.ppk_digital_path is ConnectionState.ISOLATED
        and state.j3_target is PowerState.OFF
        and state.other_target_supply is PowerState.OFF
    )


def validate_service_state(
    state: ServicePowerState,
    *,
    expected: ServiceMode | None = None,
) -> ServiceMode:
    """Classify an exact approved state or fail closed.

    The accepted states deliberately encode only these routes:

    * the fixed SB40-open P22 route, either safely off or powered at 3.0 V;
    * the historical P21 route with explicit VEXT selection;
    * a standard J2 target-supply route only with SB40 closed and PPK isolated.
    """
    sources = _validate_global_safety(state)
    mode: ServiceMode | None = None

    if (
        state.sw6 is Sw6Position.DEFAULT
        and state.sw10 is Sw10Position.OFF
        and state.sb40 is SolderBridgeState.OPEN
        and state.ppk_output is PowerState.OFF
        and state.ppk_effective_mv == 0
        and state.ppk_power_route is PpkPowerRoute.P22_VDD_NRF
        and state.ppk_digital_path is ConnectionState.CONNECTED
        and state.j2_support is PowerState.ON
        and state.j3_target is PowerState.OFF
        and state.other_target_supply is PowerState.OFF
        and not sources
    ):
        mode = ServiceMode.P22_STANDBY
    elif (
        state.sw6 is Sw6Position.DEFAULT
        and state.sw10 is Sw10Position.OFF
        and state.sb40 is SolderBridgeState.OPEN
        and state.ppk_output is PowerState.ON
        and state.ppk_effective_mv == 3000
        and state.ppk_power_route is PpkPowerRoute.P22_VDD_NRF
        and state.ppk_digital_path is ConnectionState.CONNECTED
        and state.j2_support is PowerState.ON
        and state.j3_target is PowerState.OFF
        and state.other_target_supply is PowerState.OFF
        and sources == ("ppk",)
    ):
        mode = ServiceMode.P22_POWERED
    elif (
        state.sw6 is Sw6Position.NRF_ONLY
        and state.sw10 is Sw10Position.ON
        and state.sb40 is SolderBridgeState.CLOSED
        and state.ppk_output is PowerState.ON
        and state.ppk_effective_mv == 3000
        and state.ppk_power_route is PpkPowerRoute.P21_VEXT
        and state.ppk_digital_path is ConnectionState.CONNECTED
        and state.j2_support is PowerState.ON
        and state.j3_target is PowerState.OFF
        and state.other_target_supply is PowerState.OFF
        and sources == ("ppk",)
    ):
        mode = ServiceMode.MEASUREMENT
    elif (
        state.sw6 is Sw6Position.DEFAULT
        and state.sw10 is Sw10Position.ON
        and state.sb40 is SolderBridgeState.CLOSED
        and state.ppk_output is PowerState.ON
        and state.ppk_effective_mv == 3000
        and state.ppk_power_route is PpkPowerRoute.P21_VEXT
        and state.ppk_digital_path is ConnectionState.CONNECTED
        and state.j2_support is PowerState.ON
        and state.j3_target is PowerState.OFF
        and state.other_target_supply is PowerState.OFF
        and sources == ("ppk",)
    ):
        mode = ServiceMode.PPK_POWERED_FLASH
    elif (
        state.sw6 is Sw6Position.DEFAULT
        and state.sb40 is SolderBridgeState.CLOSED
        and _is_common_isolated(state)
        and state.j2_support is PowerState.ON
        and sources == ("j2",)
    ):
        mode = ServiceMode.J2_POWERED_FLASH
    elif (
        state.sw6 in (Sw6Position.NRF_ONLY, Sw6Position.DEFAULT)
        and _is_common_isolated(state)
        and state.j2_support is PowerState.OFF
        and not sources
    ):
        mode = ServiceMode.ISOLATED

    if mode is None:
        raise ServicePowerViolation("state does not match an approved service topology")
    if expected is not None and mode is not expected:
        raise ServicePowerViolation(f"expected {expected.value}, got {mode.value}")
    return mode


def _changed_fields(before: ServicePowerState, after: ServicePowerState) -> frozenset[str]:
    return frozenset(
        field.name
        for field in fields(before)
        if getattr(before, field.name) != getattr(after, field.name)
    )


def validate_transition(before: ServicePowerState, after: ServicePowerState) -> ServiceMode:
    """Validate a neighboring manual transition and return the resulting mode.

    Cross-route changes are rejected. Reconfiguration between routes must happen outside a
    service operation, be independently observed, and restart from an ISOLATED snapshot.
    """
    before_mode = validate_service_state(before)
    after_mode = validate_service_state(after)
    changed = _changed_fields(before, after)
    if not changed:
        return after_mode

    edge = (before_mode, after_mode)
    if edge in {
        (ServiceMode.P22_STANDBY, ServiceMode.P22_POWERED),
        (ServiceMode.P22_POWERED, ServiceMode.P22_STANDBY),
    }:
        if changed != {"ppk_output", "ppk_effective_mv"}:
            raise ServicePowerViolation(
                "P22 power handoff may change only PPK output and effective voltage"
            )
        return after_mode

    if edge in {
        (ServiceMode.MEASUREMENT, ServiceMode.PPK_POWERED_FLASH),
        (ServiceMode.PPK_POWERED_FLASH, ServiceMode.MEASUREMENT),
    }:
        if changed != {"sw6"} or before.j2_support is not PowerState.ON:
            raise ServicePowerViolation(
                "PPK flash handoff may change only SW6 while PPK 3.0 V and J2 stay on"
            )
        return after_mode

    if edge in {
        (ServiceMode.ISOLATED, ServiceMode.J2_POWERED_FLASH),
        (ServiceMode.J2_POWERED_FLASH, ServiceMode.ISOLATED),
    }:
        if changed != {"j2_support"} or before.sw6 is not Sw6Position.DEFAULT:
            raise ServicePowerViolation(
                "J2 flash handoff may change only J2 after PPK isolation and SW10 off"
            )
        return after_mode

    if before_mode is after_mode is ServiceMode.ISOLATED and changed == {"sw6"}:
        return after_mode
    raise ServicePowerViolation(
        f"transition {before_mode.value}->{after_mode.value} is not approved"
    )


__all__ = [
    "ConnectionState",
    "PpkPowerRoute",
    "PowerState",
    "ServiceMode",
    "ServicePowerState",
    "ServicePowerViolation",
    "SolderBridgeState",
    "Sw6Position",
    "Sw10Position",
    "active_target_sources",
    "validate_service_state",
    "validate_transition",
]
