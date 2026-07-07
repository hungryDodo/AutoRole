#!/usr/bin/env bash
set -euo pipefail
# Placeholder for mcumgr BLE/serial OTA update.
# Use after enabling prj_ota.conf and MCUboot partitions.
IMAGE=${1:-build/zephyr/app_update.bin}
TARGET=${2:-autorole-node}
mcumgr --conntype ble --connstring "peer_name=${TARGET}" image upload "${IMAGE}"
mcumgr --conntype ble --connstring "peer_name=${TARGET}" image list
