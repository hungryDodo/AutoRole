#pragma once
#include <stdint.h>
#include "autorole_config.h"
#include "mailbox.h"
#include "roles.h"

struct AutoRoleState {
  int8_t hidden[AUTOROLE_HIDDEN_DIM];
  int8_t role_latent[AUTOROLE_ROLE_COUNT];
  int8_t outgoing[AUTOROLE_MESSAGE_DIM];
  int8_t task_logits[AUTOROLE_TASK_DIM];
  RoleLatentAction action;
  uint16_t message_head_credit_q8;
  uint16_t task_head_credit_q8;
  uint8_t message_head_active;
  uint8_t task_head_active;
  Role role;
};

void autorole_init(AutoRoleState* st);
void autorole_step(AutoRoleState* st, const int8_t* sensor, const uint8_t* sensor_mask, const Mailbox* mailbox);
const char* autorole_kernel_name();
const char* autorole_message_operator_name();
const char* autorole_quant_contract_name();
const char* autorole_role_mode_name();
const char* autorole_role_action_contract_name();
int autorole_task_output_scale_log2();
int autorole_kernel_scratch_bytes();
int autorole_activation_workspace_bytes();
int autorole_inference_scratch_bytes();

#if AUTOROLE_RUNTIME_STAGE_PROFILE
struct AutoRoleRuntimeStageCycles {
  uint32_t aggregate_total_cycles;
  uint32_t setup_cycles;
  uint32_t fill_cycles;
  uint32_t dense0_cycles;
  uint32_t dense2_cycles;
  uint32_t reduce_cycles;
  uint32_t finalize_cycles;
};

void autorole_reset_runtime_stage_cycles();
AutoRoleRuntimeStageCycles autorole_runtime_stage_cycles();
#endif

#if AUTOROLE_HEAD_EXECUTION_COUNTERS
struct AutoRoleHeadExecutionCounters {
  uint32_t message_head_calls;
  uint32_t task_head_calls;
  uint32_t message_head_skips;
  uint32_t task_head_skips;
};

void autorole_reset_head_execution_counters();
AutoRoleHeadExecutionCounters autorole_head_execution_counters();
#endif
