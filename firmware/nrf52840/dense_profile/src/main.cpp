#include <stddef.h>
#include <stdint.h>

#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>
#include <zephyr/timing/timing.h>

#include "weights_autorole.h"
#include "dense_q7.h"

namespace {

static_assert(AUTOROLE_PROFILE_SCORED_STEPS > 0,
              "dense profile needs retained steps");
static_assert(AUTOROLE_PROFILE_SCORED_STEPS <= 4096,
              "dense profile cycle ledger is bounded");
static_assert(AUTOROLE_CMSIS_MESSAGE_BATCH == 2 ||
                  AUTOROLE_CMSIS_MESSAGE_BATCH == 4,
              "dense profile schedule must be batch 2 or 4");

#if AUTOROLE_DENSE_PROFILE_LAYER == 0
constexpr int kInputDim = AUTOROLE_MESSAGE_DIM + AUTOROLE_META_DIM;
constexpr int kOutputDim = AUTOROLE_MSG_EMBED_DIM;
constexpr const char* kOperatorName = "message_encoder_0";
const int8_t* const kWeight = autorole_message_encoder_0_weight;
const int8_t* const kBias = autorole_message_encoder_0_bias;
#elif AUTOROLE_DENSE_PROFILE_LAYER == 2
constexpr int kInputDim = AUTOROLE_MSG_EMBED_DIM;
constexpr int kOutputDim = AUTOROLE_MSG_EMBED_DIM;
constexpr const char* kOperatorName = "message_encoder_2";
const int8_t* const kWeight = autorole_message_encoder_2_weight;
const int8_t* const kBias = autorole_message_encoder_2_bias;
#else
#error "AUTOROLE_DENSE_PROFILE_LAYER must be 0 or 2"
#endif

constexpr int kRows = 4;
int8_t dense_input[kRows * kInputDim];
int8_t dense_output[kRows * kOutputDim];
uint32_t retained_cycles[AUTOROLE_PROFILE_SCORED_STEPS];

uint32_t fnv_byte(uint32_t digest, uint8_t value) {
  return (digest ^ value) * 16777619U;
}

void prepare_input(int step) {
  for (int row = 0; row < kRows; ++row) {
    for (int column = 0; column < kInputDim; ++column) {
      dense_input[row * kInputDim + column] = static_cast<int8_t>(
          ((step * 7 + row * 19 + column * 13 + 31) % 255) - 127);
    }
  }
}

void run_dense_schedule() {
#if AUTOROLE_CMSIS_MESSAGE_BATCH == 2
  autorole_dense_q7_rows(dense_input, 2, kInputDim, kWeight, kBias,
                         kOutputDim, dense_output, true);
  autorole_dense_q7_rows(dense_input + 2 * kInputDim, 2, kInputDim,
                         kWeight, kBias, kOutputDim,
                         dense_output + 2 * kOutputDim, true);
#else
  autorole_dense_q7_rows(dense_input, 4, kInputDim, kWeight, kBias,
                         kOutputDim, dense_output, true);
#endif
}

}  // namespace

int main() {
  timing_init();
  timing_start();
  uint32_t digest = 2166136261U;
  const int total_steps =
      AUTOROLE_PROFILE_WARMUP_STEPS + AUTOROLE_PROFILE_SCORED_STEPS;
  for (int step = 0; step < total_steps; ++step) {
    prepare_input(step);
    timing_t start = timing_counter_get();
    run_dense_schedule();
    timing_t end = timing_counter_get();
    for (int index = 0; index < kRows * kOutputDim; ++index) {
      digest = fnv_byte(digest, static_cast<uint8_t>(dense_output[index]));
    }
    if (step >= AUTOROLE_PROFILE_WARMUP_STEPS) {
      retained_cycles[step - AUTOROLE_PROFILE_WARMUP_STEPS] =
          static_cast<uint32_t>(timing_cycles_get(&start, &end));
    }
  }

  printk("ADP BOOT schema=dense_primitive_profile_v1 artifact=%s "
         "checkpoint=%s kernel=%s operator=%s layer=%d input=%d output=%d "
         "warmup=%d steps=%d profile_hz=%llu workspace=%d "
         "kernel_scratch=%d schedule_rows=%d\n",
         AUTOROLE_PROFILE_ARTIFACT_LABEL, AUTOROLE_PROFILE_ARTIFACT_SHA256,
         autorole_kernel_name(), kOperatorName, AUTOROLE_DENSE_PROFILE_LAYER,
         kInputDim, kOutputDim, AUTOROLE_PROFILE_WARMUP_STEPS,
         AUTOROLE_PROFILE_SCORED_STEPS,
         static_cast<unsigned long long>(timing_freq_get()),
         static_cast<int>(sizeof(dense_input) + sizeof(dense_output)),
         autorole_kernel_scratch_bytes(), AUTOROLE_CMSIS_MESSAGE_BATCH);
  for (int index = 0; index < AUTOROLE_PROFILE_SCORED_STEPS; ++index) {
    printk("ADP ROW index=%d cycles=%u\n", index,
           static_cast<unsigned int>(retained_cycles[index]));
  }
  printk("ADP DONE checksum=%08x\n", static_cast<unsigned int>(digest));

  while (true) {
    k_sleep(K_SECONDS(60));
  }
  return 0;
}
