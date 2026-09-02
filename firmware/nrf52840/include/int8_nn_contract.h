#pragma once

// Compile-time validation for generated weights_autorole.h. Keeping these
// checks separate leaves int8_nn.cpp focused on the executable graph.
#ifndef AUTOROLE_CONDITIONAL_HEAD_EXECUTION
#define AUTOROLE_CONDITIONAL_HEAD_EXECUTION 0
#endif
#ifndef AUTOROLE_CONDITIONAL_HEAD_EXECUTION_MODE_SCHEDULED_DUTY_CYCLE
#define AUTOROLE_CONDITIONAL_HEAD_EXECUTION_MODE_SCHEDULED_DUTY_CYCLE 0
#endif
#ifndef AUTOROLE_HEAD_CREDIT_DENOMINATOR_Q8
#define AUTOROLE_HEAD_CREDIT_DENOMINATOR_Q8 255
#endif
#ifndef AUTOROLE_MESSAGE_HEAD_OFF_RETAIN_PREVIOUS
#define AUTOROLE_MESSAGE_HEAD_OFF_RETAIN_PREVIOUS 1
#endif
#ifndef AUTOROLE_TASK_HEAD_OFF_RETAIN_PREVIOUS
#define AUTOROLE_TASK_HEAD_OFF_RETAIN_PREVIOUS 1
#endif
#ifndef AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_TASK_SCALE_V3
#define AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_TASK_SCALE_V3 0
#endif
#ifndef AUTOROLE_TASK_OUTPUT_SCALE_LOG2
#define AUTOROLE_TASK_OUTPUT_SCALE_LOG2 0
#endif
#ifndef AUTOROLE_MESSAGE_HEAD_HARD_DUAL_EXPERT_V1
#define AUTOROLE_MESSAGE_HEAD_HARD_DUAL_EXPERT_V1 0
#endif
#ifndef AUTOROLE_MESSAGE_HEAD_ROLE_GATED_RESIDUAL_V1
#define AUTOROLE_MESSAGE_HEAD_ROLE_GATED_RESIDUAL_V1 0
#endif

#if (AUTOROLE_QUANT_CONTRACT_Q7_V1 + AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_V2 + \
     AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_TASK_SCALE_V3) != 1
#error "weights_autorole.h must declare exactly one supported Q7 numerical contract"
#endif
#if !defined(AUTOROLE_ROLE_REPRESENTATION_LEGACY_ONE_HOT) || \
    !defined(AUTOROLE_ROLE_REPRESENTATION_CONTINUOUS_Q7)
#error "weights_autorole.h must declare the generated role representation contract"
#endif
#if (AUTOROLE_ROLE_REPRESENTATION_LEGACY_ONE_HOT + \
     AUTOROLE_ROLE_REPRESENTATION_CONTINUOUS_Q7) != 1
#error "weights_autorole.h must declare exactly one role representation"
#endif
#if AUTOROLE_ROLE_REPRESENTATION_CONTINUOUS_Q7 != AUTOROLE_ROLE_MESSAGE_CONTINUOUS_Q7
#error "generated role representation and message contracts disagree"
#endif
#if !defined(AUTOROLE_ROLE_ACTION_CONTRACT_CONTINUOUS_Q7_V1) || \
    !defined(AUTOROLE_ROLE_ACTION_CONTRACT_LEGACY_Q8_V1)
#error "weights_autorole.h must declare the generated role action contract"
#endif
#if (AUTOROLE_ROLE_ACTION_CONTRACT_CONTINUOUS_Q7_V1 + \
     AUTOROLE_ROLE_ACTION_CONTRACT_LEGACY_Q8_V1) != 1
#error "weights_autorole.h must declare exactly one role action contract"
#endif
#if AUTOROLE_ROLE_ACTION_CONTRACT_CONTINUOUS_Q7_V1 != \
    AUTOROLE_ROLE_REPRESENTATION_CONTINUOUS_Q7
#error "generated role action and representation contracts disagree"
#endif
#if AUTOROLE_QUANT_CONTRACT_Q7_V1 && AUTOROLE_ROLE_MESSAGE_CONTINUOUS_Q7
#error "legacy_q7_v1 requires argmax one-hot message conditioning"
#endif
#if (AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_V2 || \
     AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_TASK_SCALE_V3) && \
    !AUTOROLE_ROLE_MESSAGE_CONTINUOUS_Q7
#error "continuous Q7 contracts require continuous role-latent message conditioning"
#endif
#if AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_TASK_SCALE_V3 != \
    (AUTOROLE_TASK_OUTPUT_SCALE_LOG2 > 0)
#error "task-output scale and numerical contract disagree"
#endif
#if AUTOROLE_TASK_OUTPUT_SCALE_LOG2 < 0 || AUTOROLE_TASK_OUTPUT_SCALE_LOG2 > 7
#error "task-output scale log2 must be between zero and seven"
#endif
#if AUTOROLE_CONDITIONAL_HEAD_EXECUTION && !AUTOROLE_ROLE_MESSAGE_CONTINUOUS_Q7
#error "conditional head execution requires the continuous role contract"
#endif
#if AUTOROLE_CONDITIONAL_HEAD_EXECUTION != \
    AUTOROLE_CONDITIONAL_HEAD_EXECUTION_MODE_SCHEDULED_DUTY_CYCLE
#error "conditional head execution enable and mode macros disagree"
#endif
#if AUTOROLE_HEAD_CREDIT_DENOMINATOR_Q8 != 255
#error "conditional head credit denominator must be 255"
#endif
#if AUTOROLE_CONDITIONAL_HEAD_EXECUTION && \
    (!AUTOROLE_MESSAGE_HEAD_OFF_RETAIN_PREVIOUS || \
     !AUTOROLE_TASK_HEAD_OFF_RETAIN_PREVIOUS)
#error "conditional skipped heads must retain their previous outputs"
#endif
#if !defined(AUTOROLE_Q7_FRACTION_BITS) || AUTOROLE_Q7_FRACTION_BITS != 7
#error "Q7 inference requires seven fractional bits"
#endif
#if AUTOROLE_MESSAGE_HEAD_HARD_DUAL_EXPERT_V1 && \
    !AUTOROLE_ROLE_REPRESENTATION_CONTINUOUS_Q7
#error "hard dual-expert message routing requires continuous roles"
#endif
#if AUTOROLE_MESSAGE_HEAD_ROLE_GATED_RESIDUAL_V1 && \
    !AUTOROLE_ROLE_REPRESENTATION_CONTINUOUS_Q7
#error "role-gated residual message routing requires continuous roles"
#endif
#if AUTOROLE_MESSAGE_HEAD_HARD_DUAL_EXPERT_V1 && \
    AUTOROLE_MESSAGE_HEAD_ROLE_GATED_RESIDUAL_V1
#error "message-head architecture macros are mutually exclusive"
#endif
#if AUTOROLE_RUNTIME_PROFILE_ONE_LAYER_MAP_REDUCE && !AUTOROLE_RUNTIME_PROFILE
#error "the one-layer map-reduce operator is profile-only"
#endif

static_assert(AUTOROLE_ROLE_COUNT == 5,
              "the role enum and continuous decoder require five dimensions");
static_assert(AUTOROLE_STATE_DEPTH >= 2 && AUTOROLE_STATE_DEPTH <= 4,
              "the exported state-update depth must be between two and four");
static_assert(AUTOROLE_CMSIS_MESSAGE_BATCH > 0 &&
                  AUTOROLE_CMSIS_MESSAGE_BATCH <= AUTOROLE_MAX_NEIGHBORS,
              "message batch must fit the mailbox");
