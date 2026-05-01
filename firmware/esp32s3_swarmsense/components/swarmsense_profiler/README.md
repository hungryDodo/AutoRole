# swarmsense_profiler

Phase 4.0b component: GPIO and log phase markers for power measurement alignment.

## Purpose

Insert lightweight phase markers (GPIO toggles + log entries) at key points
in the sensor→infer→encode→route→tx pipeline. These markers enable
post-hoc alignment of power meter traces with firmware events.

## Usage

Enable via Kconfig: `CONFIG_AUTOROE_PROFILER_ENABLE=y`

GPIO pins (configurable per Kconfig):
- GPIO 39: inference marker (default)
- GPIO 40: TX marker (default)
- GPIO 41: route marker (default)

## Phase Events

- `PHASE_BEGIN,INFER,<timestamp>` → GPIO 39 goes HIGH
- `PHASE_END,INFER,<timestamp>` → GPIO 39 goes LOW
- Same pattern for TX, ROUTE, SAMPLE, ENCODE, RX

## Build

Default: all functions are no-ops (zero overhead when disabled).
Enabled: adds ~1-2 GPIO operations per marker.

## Power Measurement Alignment

Power meter traces can be post-processed:
1. Record GPIO pins simultaneously with current measurement
2. Find GPIO rising/falling edges
3. Map edges to power trace timestamps
4. Compute per-phase energy (area under curve between markers)

## Status

Ready for power measurement experiments (Phase 4.0c).