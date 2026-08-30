#include "ble_mailbox_transport.h"

#include <errno.h>

#include <zephyr/bluetooth/bluetooth.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/atomic.h>
#include <zephyr/sys/util.h>

#include "mailbox.h"

namespace {

// 0xffff is a test-only placeholder, matching Zephyr's scan/advertise sample.
// This readiness path must receive an assigned company identifier before any
// production advertisement.
constexpr uint8_t kTestManufacturerPrefix[] = {0xffU, 0xffU};
constexpr size_t kAdvertisingDataBytes =
    sizeof(kTestManufacturerPrefix) + kAutoRoleBleMailboxFrameBytes;
static_assert(kAdvertisingDataBytes == kAutoRoleBleManufacturerPayloadBytes,
              "manufacturer payload accounting drifted");
static_assert(BT_GAP_ADV_FAST_INT_MIN_1 == 0x0030 &&
                  kBleMailboxAdvertisingIntervalMs == 30U,
              "Zephyr 3.7 30 ms advertising interval drifted");

static uint8_t advertising_bytes[kAdvertisingDataBytes];
static const bt_data advertising_data[] = {
    BT_DATA(BT_DATA_MANUFACTURER_DATA, advertising_bytes,
            sizeof(advertising_bytes)),
};
static const bt_le_adv_param advertising_parameters = BT_LE_ADV_PARAM_INIT(
    BT_LE_ADV_OPT_NONE, BT_GAP_ADV_FAST_INT_MIN_1,
    BT_GAP_ADV_FAST_INT_MIN_1, nullptr);
K_MSGQ_DEFINE(receive_queue, sizeof(BleMailboxPacket), 4, 4);

static uint16_t local_sender;
static BleMailboxReceiveCallback receive_callback;
static void* receive_context;
static bool started;
static bool advertising;
static bool scanning;
static atomic_t receive_admitted;
static atomic_t received_frames_queued;
static atomic_t receive_queue_drops;
static atomic_t closed_callback_drops;
static atomic_t packets_delivered;
static k_spinlock receive_admission_lock;

static bool parse_advertising_data(bt_data* data, void*) {
  if (data->type != BT_DATA_MANUFACTURER_DATA ||
      data->data_len != kAdvertisingDataBytes ||
      data->data[0] != kTestManufacturerPrefix[0] ||
      data->data[1] != kTestManufacturerPrefix[1]) {
    return true;
  }
  BleMailboxPacket packet = {};
  if (ble_mailbox_decode(data->data + sizeof(kTestManufacturerPrefix),
                         kAutoRoleBleMailboxFrameBytes, local_sender,
                         &packet) == BleMailboxDecodeStatus::kAccepted) {
    if (k_msgq_put(&receive_queue, &packet, K_NO_WAIT) == 0) {
      atomic_inc(&received_frames_queued);
    } else {
      atomic_inc(&receive_queue_drops);
    }
  }
  return true;
}

static void scan_callback(const bt_addr_le_t*, int8_t, uint8_t,
                          net_buf_simple* advertising_data_buffer) {
  if (!atomic_get(&receive_admitted)) {
    atomic_inc(&closed_callback_drops);
    return;
  }
  const k_spinlock_key_t key = k_spin_lock(&receive_admission_lock);
  if (atomic_get(&receive_admitted)) {
    bt_data_parse(advertising_data_buffer, parse_advertising_data, nullptr);
  } else {
    atomic_inc(&closed_callback_drops);
  }
  k_spin_unlock(&receive_admission_lock, key);
}

static int set_receive_enabled(bool enabled) {
  if (!started) return -EACCES;
  if (enabled) {
    if (scanning) {
      const k_spinlock_key_t key = k_spin_lock(&receive_admission_lock);
      atomic_set(&receive_admitted, 1);
      k_spin_unlock(&receive_admission_lock, key);
      return 0;
    }
    const bt_le_scan_param scan_parameters = {
        .type = BT_LE_SCAN_TYPE_PASSIVE,
        .options = BT_LE_SCAN_OPT_NONE,
        .interval = BT_GAP_SCAN_FAST_INTERVAL_MIN,
        .window = BT_GAP_SCAN_FAST_WINDOW,
    };
    const int error = bt_le_scan_start(&scan_parameters, scan_callback);
    if (error != 0) return error;
    scanning = true;
    const k_spinlock_key_t key = k_spin_lock(&receive_admission_lock);
    atomic_set(&receive_admitted, 1);
    k_spin_unlock(&receive_admission_lock, key);
    return 0;
  }
  const k_spinlock_key_t key = k_spin_lock(&receive_admission_lock);
  atomic_clear(&receive_admitted);
  k_spin_unlock(&receive_admission_lock, key);
  if (!scanning) return 0;
  const int error = bt_le_scan_stop();
  if (error == 0) scanning = false;
  return error;
}

static int stop_publish() {
  if (!started) return -EACCES;
  if (!advertising) return 0;
  const int error = bt_le_adv_stop();
  if (error == 0) advertising = false;
  return error;
}

}  // namespace

int ble_mailbox_transport_start(uint16_t local_sender_id,
                                BleMailboxReceiveCallback callback,
                                void* context) {
  if (started) return -EALREADY;
  if (callback == nullptr || local_sender_id == kAutoRoleMailboxEmptySenderId) {
    return -EINVAL;
  }
  const int enable_error = bt_enable(nullptr);
  if (enable_error != 0) return enable_error;
  local_sender = local_sender_id;
  receive_callback = callback;
  receive_context = context;
  k_msgq_purge(&receive_queue);
  scanning = false;
  advertising = false;
  atomic_clear(&receive_admitted);
  atomic_clear(&received_frames_queued);
  atomic_clear(&receive_queue_drops);
  atomic_clear(&closed_callback_drops);
  atomic_clear(&packets_delivered);
  started = true;
  return 0;
}

int ble_mailbox_transport_publish(uint16_t sender_id, uint16_t sequence,
                                  const int8_t* payload) {
  if (!started || sender_id != local_sender) return -EINVAL;
  advertising_bytes[0] = kTestManufacturerPrefix[0];
  advertising_bytes[1] = kTestManufacturerPrefix[1];
  if (!ble_mailbox_encode(sender_id, sequence, payload,
                          advertising_bytes + sizeof(kTestManufacturerPrefix),
                          kAutoRoleBleMailboxFrameBytes)) {
    return -EINVAL;
  }
  if (advertising) {
    return bt_le_adv_update_data(advertising_data, ARRAY_SIZE(advertising_data),
                                 nullptr, 0U);
  }
  const int advertising_error = bt_le_adv_start(
      &advertising_parameters, advertising_data, ARRAY_SIZE(advertising_data),
      nullptr, 0U);
  if (advertising_error == 0) advertising = true;
  return advertising_error;
}

uint32_t ble_mailbox_transport_poll() {
  if (receive_callback == nullptr) return 0U;
  uint32_t delivered = 0U;
  BleMailboxPacket packet = {};
  while (k_msgq_get(&receive_queue, &packet, K_NO_WAIT) == 0) {
    receive_callback(&packet, receive_context);
    ++delivered;
  }
  atomic_add(&packets_delivered, static_cast<atomic_val_t>(delivered));
  return delivered;
}

BleMailboxWindowResult ble_mailbox_transport_run_window(
    uint16_t sender_id, uint16_t sequence, const int8_t* payload,
    uint16_t receive_window_ms, uint16_t transmit_window_ms,
    uint16_t poll_interval_ms) {
  BleMailboxWindowResult result = {};
  result.receive_stop_error = set_receive_enabled(false);
  result.transmit_stop_error = stop_publish();
  bool receive_active = false;
  bool transmit_active = false;
  if (receive_window_ms > 0U) {
    result.receive_start_error = set_receive_enabled(true);
    receive_active = result.receive_start_error == 0;
  }
  if (transmit_window_ms > 0U) {
    result.transmit_start_error =
        ble_mailbox_transport_publish(sender_id, sequence, payload);
    transmit_active = result.transmit_start_error == 0;
  }

  const uint32_t start_ms = k_uptime_get_32();
  while (receive_active || transmit_active) {
    (void)ble_mailbox_transport_poll();
    const uint32_t elapsed_ms = k_uptime_get_32() - start_ms;
    if (receive_active && elapsed_ms >= receive_window_ms) {
      const int error = set_receive_enabled(false);
      if (result.receive_stop_error == 0) result.receive_stop_error = error;
      receive_active = false;
    }
    if (transmit_active && elapsed_ms >= transmit_window_ms) {
      const int error = stop_publish();
      if (result.transmit_stop_error == 0) result.transmit_stop_error = error;
      transmit_active = false;
    }
    if (receive_active || transmit_active) {
      uint32_t sleep_ms = MAX(1U, poll_interval_ms);
      if (receive_active) {
        sleep_ms = MIN(sleep_ms, MAX(1U, receive_window_ms - elapsed_ms));
      }
      if (transmit_active) {
        sleep_ms = MIN(sleep_ms, MAX(1U, transmit_window_ms - elapsed_ms));
      }
      k_sleep(K_MSEC(sleep_ms));
    }
  }
  result.elapsed_ms = k_uptime_get_32() - start_ms;
  (void)ble_mailbox_transport_poll();
  return result;
}

BleMailboxTransportStats ble_mailbox_transport_stats() {
  return {
      static_cast<uint32_t>(atomic_get(&received_frames_queued)),
      static_cast<uint32_t>(atomic_get(&receive_queue_drops)),
      static_cast<uint32_t>(atomic_get(&closed_callback_drops)),
      static_cast<uint32_t>(atomic_get(&packets_delivered)),
  };
}
