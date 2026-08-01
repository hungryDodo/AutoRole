// SPDX-License-Identifier: MIT
// Non-production BLE SMP bring-up, following Zephyr 3.7's mcumgr smp_svr sample.

#include "ota_smp.h"

#include <zephyr/bluetooth/bluetooth.h>
#include <zephyr/bluetooth/conn.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>

namespace {

// Zephyr MCUmgr SMP service UUID: 8d53dc1d-1db7-4cd3-868b-8a527460aa84.
static const bt_data kAdvertisement[] = {
    BT_DATA_BYTES(BT_DATA_FLAGS, (BT_LE_AD_GENERAL | BT_LE_AD_NO_BREDR)),
    BT_DATA_BYTES(BT_DATA_UUID128_ALL,
                  0x84, 0xaa, 0x60, 0x74, 0x52, 0x8a, 0x8b, 0x86,
                  0xd3, 0x4c, 0xb7, 0x1d, 0x1d, 0xdc, 0x53, 0x8d),
};

static const bt_data kScanResponse[] = {
    BT_DATA(BT_DATA_NAME_COMPLETE, CONFIG_BT_DEVICE_NAME,
            sizeof(CONFIG_BT_DEVICE_NAME) - 1),
};

static k_work advertise_work;

static void advertise(k_work*) {
  const int error = bt_le_adv_start(
      BT_LE_ADV_CONN_ONE_TIME, kAdvertisement, ARRAY_SIZE(kAdvertisement),
      kScanResponse, ARRAY_SIZE(kScanResponse));
  if (error != 0) {
    printk("AR1 OTA_NONPRODUCTION advertise_error=%d\n", error);
  }
}

static void connected(bt_conn*, uint8_t error) {
  if (error != 0) {
    printk("AR1 OTA_NONPRODUCTION connect_error=%u\n",
           static_cast<unsigned int>(error));
    k_work_submit(&advertise_work);
  }
}

static void disconnected(bt_conn*, uint8_t reason) {
  printk("AR1 OTA_NONPRODUCTION disconnected=%u\n",
         static_cast<unsigned int>(reason));
}

static void recycled() {
  k_work_submit(&advertise_work);
}

BT_CONN_CB_DEFINE(ota_connection_callbacks) = {
    .connected = connected,
    .disconnected = disconnected,
    .recycled = recycled,
};

static void bluetooth_ready(int error) {
  if (error != 0) {
    printk("AR1 OTA_NONPRODUCTION bt_enable_error=%d\n", error);
    return;
  }
  k_work_submit(&advertise_work);
}

}  // namespace

int ota_smp_nonproduction_start() {
  k_work_init(&advertise_work, advertise);
  return bt_enable(bluetooth_ready);
}
