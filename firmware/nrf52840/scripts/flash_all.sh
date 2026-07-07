#!/usr/bin/env bash
set -euo pipefail
# Example batch flash loop. Replace SERIALS with your J-Link serial numbers.
SERIALS=("000000000")
for idx in "${!SERIALS[@]}"; do
  west build -b nrf52840dk_nrf52840 firmware/nrf52840 -- \
    -DAUTOROLE_NODE_ID="${idx}" \
    -DAUTOROLE_DEBUG_LEDS=0 \
    -DAUTOROLE_TELEMETRY=0
  west flash --runner jlink --dev-id "${SERIALS[$idx]}"
done
