#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>
#include "autorole_config.h"
#include "debug.h"
#include "int8_nn.h"
#include "mailbox.h"
#include "roles.h"

static AutoRoleState state;
static Mailbox mailbox;
static uint16_t seq = 0;

static void replay_sensor_sample(int8_t* sensor, uint8_t* mask) {
  // Data-replay milestone: replace with flash-backed stream or live sensors.
  for (int i = 0; i < AUTOROLE_SENSOR_DIM; ++i) {
    sensor[i] = static_cast<int8_t>((seq + i * 7) % 64 - 32);
    mask[i] = 1;
  }
}

int main(void) {
  debug_init();
  mailbox_init(&mailbox);
  autorole_init(&state);
  printk("AutoRole-Tiny node %d boot\n", AUTOROLE_NODE_ID);

  while (true) {
    int8_t sensor[AUTOROLE_SENSOR_DIM];
    uint8_t mask[AUTOROLE_SENSOR_DIM];
    replay_sensor_sample(sensor, mask);
    mailbox_tick(&mailbox, 4);
    autorole_step(&state, sensor, mask, &mailbox);
    debug_set_role(state.role);

#if AUTOROLE_TELEMETRY
    printk("node=%d seq=%u role=%s logit1=%d\n", AUTOROLE_NODE_ID, seq, role_name(state.role), state.task_logits[1]);
#endif

    // TODO: transmit state.outgoing according to role_behavior(state.role).
    seq++;
    k_sleep(K_MSEC(250));
  }
  return 0;
}
