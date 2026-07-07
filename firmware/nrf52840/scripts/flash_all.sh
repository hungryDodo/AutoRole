#!/usr/bin/env bash
set -euo pipefail
# Example batch flash loop. Replace SERIALS with your J-Link serial numbers.
SERIALS=("000000000")
for idx in "${!SERIALS[@]}"; do
  export EXTRA_CFLAGS="-DAUTOROLE_NODE_ID=${idx}"
  west build -b nrf52840dk_nrf52840 firmware/nrf52840 -- -DEXTRA_CFLAGS="${EXTRA_CFLAGS}"
  west flash --runner jlink --dev-id "${SERIALS[$idx]}"
done
