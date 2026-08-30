#include "runtime_usb_relay.h"

#include <stddef.h>
#include <string.h>

#include <zephyr/device.h>
#include <zephyr/devicetree.h>
#include <zephyr/drivers/uart.h>
#include <zephyr/sys/printk.h>

#include "autorole_config.h"

namespace {

constexpr size_t kRelayLineBytes = 192U;

const device* relay_uart = DEVICE_DT_GET(DT_CHOSEN(zephyr_console));
char relay_rx_line[kRelayLineBytes];
size_t relay_rx_length;
Mailbox* relay_mailbox;
k_mutex* relay_state_mutex;
k_mutex* relay_telemetry_mutex;
int relay_node_id;
K_MSGQ_DEFINE(relay_rx_queue, sizeof(uint8_t), 128, 1);

void relay_uart_isr(const struct device* uart, void*) {
  if (!uart_irq_update(uart)) return;
  while (uart_irq_rx_ready(uart)) {
    uint8_t bytes[16];
    const int received = uart_fifo_read(uart, bytes, sizeof(bytes));
    if (received <= 0) break;
    for (int index = 0; index < received; ++index) {
      (void)k_msgq_put(&relay_rx_queue, &bytes[index], K_NO_WAIT);
    }
  }
}

bool parse_uint16(const char*& cursor, uint16_t& value) {
  if (*cursor < '0' || *cursor > '9') return false;
  uint32_t parsed = 0;
  do {
    parsed = parsed * 10U + static_cast<uint32_t>(*cursor - '0');
    if (parsed > UINT16_MAX) return false;
    ++cursor;
  } while (*cursor >= '0' && *cursor <= '9');
  value = static_cast<uint16_t>(parsed);
  return true;
}

bool parse_int8(const char*& cursor, int8_t& value) {
  const bool negative = *cursor == '-';
  if (negative) ++cursor;
  if (*cursor < '0' || *cursor > '9') return false;
  uint16_t parsed = 0;
  do {
    parsed = static_cast<uint16_t>(
        parsed * 10U + static_cast<uint16_t>(*cursor - '0'));
    if (parsed > (negative ? 128U : 127U)) return false;
    ++cursor;
  } while (*cursor >= '0' && *cursor <= '9');
  value = static_cast<int8_t>(
      negative ? -static_cast<int16_t>(parsed) : parsed);
  return true;
}

bool parse_relay_payload(const char* cursor, int8_t* payload) {
  for (int index = 0; index < AUTOROLE_MESSAGE_DIM; ++index) {
    if (!parse_int8(cursor, payload[index])) return false;
    if (index + 1 < AUTOROLE_MESSAGE_DIM) {
      if (*cursor != ',') return false;
      ++cursor;
    } else if (*cursor != '\0') {
      return false;
    }
  }
  return true;
}

void handle_relay_line(char* line) {
  if (strcmp(line, "AR1 CLEAR") == 0) {
    k_mutex_lock(relay_state_mutex, K_FOREVER);
    mailbox_init(relay_mailbox);
    k_mutex_unlock(relay_state_mutex);
    k_mutex_lock(relay_telemetry_mutex, K_FOREVER);
    printk("AR1 CLEAR_OK node=%d\n", relay_node_id);
    k_mutex_unlock(relay_telemetry_mutex);
    return;
  }

  constexpr char kPrefix[] = "AR1 RX src=";
  constexpr char kSequence[] = " seq=";
  constexpr char kPayload[] = " payload=";
  if (strncmp(line, kPrefix, sizeof(kPrefix) - 1) != 0) return;
  const char* cursor = line + sizeof(kPrefix) - 1;
  uint16_t sender = 0;
  uint16_t received_seq = 0;
  if (!parse_uint16(cursor, sender)) return;
  if (strncmp(cursor, kSequence, sizeof(kSequence) - 1) != 0) return;
  cursor += sizeof(kSequence) - 1;
  if (!parse_uint16(cursor, received_seq)) return;
  if (strncmp(cursor, kPayload, sizeof(kPayload) - 1) != 0) return;
  cursor += sizeof(kPayload) - 1;
  int8_t payload[AUTOROLE_MESSAGE_DIM];
  if (!parse_relay_payload(cursor, payload)) return;

  k_mutex_lock(relay_state_mutex, K_FOREVER);
  const bool accepted = mailbox_update(
      relay_mailbox, sender, received_seq, payload);
  const uint8_t neighbor_count = mailbox_valid_count(relay_mailbox);
  k_mutex_unlock(relay_state_mutex);

  k_mutex_lock(relay_telemetry_mutex, K_FOREVER);
  if (accepted) {
    printk("AR1 RX_OK node=%d src=%u seq=%u neighbors=%u\n",
           relay_node_id, static_cast<unsigned int>(sender),
           static_cast<unsigned int>(received_seq),
           static_cast<unsigned int>(neighbor_count));
  } else {
    printk("AR1 RX_REJECT node=%d src=%u seq=%u reason=stale_or_invalid\n",
           relay_node_id, static_cast<unsigned int>(sender),
           static_cast<unsigned int>(received_seq));
  }
  k_mutex_unlock(relay_telemetry_mutex);
}

}  // namespace

bool runtime_usb_relay_init(
    Mailbox* mailbox, k_mutex* state_mutex, k_mutex* telemetry_mutex,
    int node_id) {
  relay_mailbox = mailbox;
  relay_state_mutex = state_mutex;
  relay_telemetry_mutex = telemetry_mutex;
  relay_node_id = node_id;
  if (!device_is_ready(relay_uart)) return false;
  if (uart_irq_callback_user_data_set(relay_uart, relay_uart_isr, nullptr) != 0) {
    return false;
  }
  uart_irq_rx_enable(relay_uart);
  return true;
}

void runtime_usb_relay_poll() {
  uint8_t byte = 0;
  while (k_msgq_get(&relay_rx_queue, &byte, K_NO_WAIT) == 0) {
    if (byte == '\r') continue;
    if (byte == '\n') {
      relay_rx_line[relay_rx_length] = '\0';
      handle_relay_line(relay_rx_line);
      relay_rx_length = 0;
      continue;
    }
    if (relay_rx_length + 1 < sizeof(relay_rx_line)) {
      relay_rx_line[relay_rx_length++] = static_cast<char>(byte);
    } else {
      relay_rx_length = 0;
    }
  }
}

void runtime_usb_relay_print_tx(uint16_t sequence, const int8_t* payload) {
  char line[kRelayLineBytes];
  int offset = snprintk(line, sizeof(line),
                        "AR1 TX node=%d seq=%u payload=", relay_node_id,
                        sequence);
  for (int index = 0;
       index < AUTOROLE_MESSAGE_DIM && offset > 0 &&
       offset < static_cast<int>(sizeof(line));
       ++index) {
    offset += snprintk(line + offset,
                       sizeof(line) - static_cast<size_t>(offset),
                       index == 0 ? "%d" : ",%d", payload[index]);
  }
  if (offset > 0 && offset < static_cast<int>(sizeof(line))) {
    k_mutex_lock(relay_telemetry_mutex, K_FOREVER);
    printk("%s\n", line);
    k_mutex_unlock(relay_telemetry_mutex);
  }
}
