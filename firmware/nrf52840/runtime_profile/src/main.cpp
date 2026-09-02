#include <stddef.h>
#include <stdint.h>

#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>
#include <zephyr/timing/timing.h>

#include "int8_nn.h"
#include "mailbox.h"

namespace {

static_assert(AUTOROLE_PROFILE_SCORED_STEPS > 0,
              "runtime profile needs retained steps");
static_assert(AUTOROLE_PROFILE_SCORED_STEPS <= 4096,
              "runtime profile cycle ledger is bounded");
static_assert(AUTOROLE_PROFILE_NEIGHBORS > 0,
              "runtime profile needs valid mailbox rows");
static_assert(AUTOROLE_PROFILE_NEIGHBORS <= AUTOROLE_MAX_NEIGHBORS,
              "runtime profile exceeds mailbox capacity");

uint32_t retained_cycles[AUTOROLE_PROFILE_SCORED_STEPS];
#if AUTOROLE_RUNTIME_STAGE_PROFILE
AutoRoleRuntimeStageCycles retained_stage_cycles[AUTOROLE_PROFILE_SCORED_STEPS];
#endif

uint32_t fnv_byte(uint32_t digest, uint8_t value) {
  return (digest ^ value) * 16777619U;
}

uint32_t state_digest(uint32_t digest, const AutoRoleState& state) {
  for (int index = 0; index < AUTOROLE_HIDDEN_DIM; ++index) {
    digest = fnv_byte(digest, static_cast<uint8_t>(state.hidden[index]));
  }
  for (int index = 0; index < AUTOROLE_ROLE_COUNT; ++index) {
    digest = fnv_byte(digest, static_cast<uint8_t>(state.role_latent[index]));
  }
  for (int index = 0; index < AUTOROLE_MESSAGE_DIM; ++index) {
    digest = fnv_byte(digest, static_cast<uint8_t>(state.outgoing[index]));
  }
  for (int index = 0; index < AUTOROLE_TASK_DIM; ++index) {
    digest = fnv_byte(digest, static_cast<uint8_t>(state.task_logits[index]));
  }
  digest = fnv_byte(digest, state.action.sensing_q8);
  digest = fnv_byte(digest, state.action.communication_q8);
  digest = fnv_byte(digest, state.action.compute_q8);
  digest = fnv_byte(digest, state.action.message_q8);
  digest = fnv_byte(digest, state.action.task_q8);
  digest = fnv_byte(digest, state.message_head_active);
  digest = fnv_byte(digest, state.task_head_active);
  return fnv_byte(digest, static_cast<uint8_t>(state.role));
}

void prepare_step(int step, Mailbox* mailbox, int8_t* sensor, uint8_t* mask) {
  for (int dimension = 0; dimension < AUTOROLE_SENSOR_DIM; ++dimension) {
    sensor[dimension] = static_cast<int8_t>(
        ((step * 11 + dimension * 17 + 23) % 255) - 127);
    mask[dimension] = static_cast<uint8_t>((step + dimension) % 5 != 0);
  }
  for (int slot = 0; slot < AUTOROLE_PROFILE_NEIGHBORS; ++slot) {
    int8_t payload[AUTOROLE_MESSAGE_DIM];
    for (int dimension = 0; dimension < AUTOROLE_MESSAGE_DIM; ++dimension) {
      payload[dimension] = static_cast<int8_t>(
          ((step * 7 + slot * 19 + dimension * 13 + 31) % 255) - 127);
    }
    const bool accepted = mailbox_update(
        mailbox, static_cast<uint16_t>(slot + 1),
        static_cast<uint16_t>(step + 1), payload);
    if (!accepted) {
      k_panic();
    }
  }
}

}  // namespace

int main() {
  AutoRoleState state = {};
  Mailbox mailbox = {};
  int8_t sensor[AUTOROLE_SENSOR_DIM] = {};
  uint8_t mask[AUTOROLE_SENSOR_DIM] = {};
  autorole_init(&state);
  mailbox_init(&mailbox);
  timing_init();
  timing_start();

  uint32_t digest = 2166136261U;
  const int total_steps =
      AUTOROLE_PROFILE_WARMUP_STEPS + AUTOROLE_PROFILE_SCORED_STEPS;
  for (int step = 0; step < total_steps; ++step) {
    prepare_step(step, &mailbox, sensor, mask);
#if AUTOROLE_RUNTIME_STAGE_PROFILE
    autorole_reset_runtime_stage_cycles();
#endif
    timing_t start = timing_counter_get();
    autorole_step(&state, sensor, mask, &mailbox);
    timing_t end = timing_counter_get();
    digest = state_digest(digest, state);
    if (step >= AUTOROLE_PROFILE_WARMUP_STEPS) {
      retained_cycles[step - AUTOROLE_PROFILE_WARMUP_STEPS] =
          static_cast<uint32_t>(timing_cycles_get(&start, &end));
#if AUTOROLE_RUNTIME_STAGE_PROFILE
      retained_stage_cycles[step - AUTOROLE_PROFILE_WARMUP_STEPS] =
          autorole_runtime_stage_cycles();
#endif
    }
  }

  printk("ARP BOOT schema=message_aware_runtime_profile_v2 artifact=%s "
         "checkpoint=%s kernel=%s operator=%s neighbors=%d warmup=%d steps=%d "
         "profile_hz=%llu workspace=%d kernel_scratch=%d batch=%d tile=%d\n",
         AUTOROLE_PROFILE_ARTIFACT_LABEL,
         AUTOROLE_PROFILE_ARTIFACT_SHA256,
         autorole_kernel_name(), autorole_message_operator_name(),
         AUTOROLE_PROFILE_NEIGHBORS,
         AUTOROLE_PROFILE_WARMUP_STEPS, AUTOROLE_PROFILE_SCORED_STEPS,
         static_cast<unsigned long long>(timing_freq_get()),
         autorole_activation_workspace_bytes(),
         autorole_kernel_scratch_bytes(), AUTOROLE_CMSIS_MESSAGE_BATCH,
         AUTOROLE_CMSIS_OUTPUT_TILE);
  for (int index = 0; index < AUTOROLE_PROFILE_SCORED_STEPS; ++index) {
    printk("ARP ROW index=%d cycles=%u\n", index,
           static_cast<unsigned int>(retained_cycles[index]));
  }
  printk("ARP DONE checksum=%08x\n", static_cast<unsigned int>(digest));
#if AUTOROLE_RUNTIME_STAGE_PROFILE
  printk("ARS BOOT schema=message_aware_runtime_stage_profile_v2 artifact=%s "
         "checkpoint=%s kernel=%s operator=%s neighbors=%d warmup=%d steps=%d "
         "profile_hz=%llu batch=%d tile=%d counter=inline_dwt_cyccnt\n",
         AUTOROLE_PROFILE_ARTIFACT_LABEL,
         AUTOROLE_PROFILE_ARTIFACT_SHA256,
         autorole_kernel_name(), autorole_message_operator_name(),
         AUTOROLE_PROFILE_NEIGHBORS, AUTOROLE_PROFILE_WARMUP_STEPS,
         AUTOROLE_PROFILE_SCORED_STEPS,
         static_cast<unsigned long long>(timing_freq_get()),
         AUTOROLE_CMSIS_MESSAGE_BATCH, AUTOROLE_CMSIS_OUTPUT_TILE);
  for (int index = 0; index < AUTOROLE_PROFILE_SCORED_STEPS; ++index) {
    const AutoRoleRuntimeStageCycles& row = retained_stage_cycles[index];
    printk("ARS ROW index=%d aggregate=%u setup=%u fill=%u dense0=%u "
           "dense2=%u reduce=%u finalize=%u\n",
           index, static_cast<unsigned int>(row.aggregate_total_cycles),
           static_cast<unsigned int>(row.setup_cycles),
           static_cast<unsigned int>(row.fill_cycles),
           static_cast<unsigned int>(row.dense0_cycles),
           static_cast<unsigned int>(row.dense2_cycles),
           static_cast<unsigned int>(row.reduce_cycles),
           static_cast<unsigned int>(row.finalize_cycles));
  }
  printk("ARS DONE checksum=%08x\n", static_cast<unsigned int>(digest));
#endif

  while (true) {
    k_sleep(K_SECONDS(60));
  }
  return 0;
}
