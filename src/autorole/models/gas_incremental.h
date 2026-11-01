#ifndef AUTOROLE_GAS_INCREMENTAL_H
#define AUTOROLE_GAS_INCREMENTAL_H

/* Fixed 32 -> 10 affine and 32 -> 32 -> 10 integer incremental kernels.
 * Models are immutable after successful validation. State and workspaces are
 * caller-owned; this ABI performs no allocation and has no variable-length
 * arrays. Host sizeof accessors describe this C ABI, not MCU RAM. */
#include <stddef.h>
#include <stdint.h>

#define GAS_INC_DIM 32
#define GAS_INC_HIDDEN 32
#define GAS_INC_CLASSES 10

typedef struct {
    int8_t weights[GAS_INC_DIM][GAS_INC_CLASSES];
    int32_t bias[GAS_INC_CLASSES];
} gas_inc_affine_model;

typedef struct {
    int8_t w1[GAS_INC_DIM][GAS_INC_HIDDEN];
    int32_t b1[GAS_INC_HIDDEN];
    int8_t w2[GAS_INC_HIDDEN][GAS_INC_CLASSES];
    int32_t b2[GAS_INC_CLASSES];
    int32_t hidden_multiplier_q30;
} gas_inc_mlp_model;

typedef struct {
    int8_t last_input[GAS_INC_DIM];
    int32_t output[GAS_INC_CLASSES];
} gas_inc_affine_state;

typedef struct {
    int8_t last_input[GAS_INC_DIM];
    int32_t preactivation[GAS_INC_HIDDEN];
    int8_t hidden[GAS_INC_HIDDEN];
    int32_t output[GAS_INC_CLASSES];
} gas_inc_mlp_state;

typedef struct { int64_t candidate_output[GAS_INC_CLASSES]; } gas_inc_affine_workspace;
typedef struct {
    int64_t candidate_preactivation[GAS_INC_HIDDEN];
    int8_t candidate_hidden[GAS_INC_HIDDEN];
    int64_t candidate_output[GAS_INC_CLASSES];
} gas_inc_mlp_workspace;

/* Names/order match int8_incremental.py _COUNTER_KEYS. These reproduce its
 * abstract validated-kernel primitive/array-traffic schedule, not all executed
 * C operations or measured memory accesses. Repeated state scans in the C
 * loops, validation, loop control, telemetry and caller/model traffic are
 * excluded. In particular state_read_bytes is not measured C load traffic. */
typedef struct {
    uint64_t invocations, memoized_calls, macs, adds, comparisons, subtracts;
    uint64_t requantizations, clamps, state_read_bytes, state_write_bytes;
    uint64_t input_changed_codes, hidden_changed_codes;
    uint64_t dense_first_layer_calls, delta_first_layer_calls;
    uint64_t dense_output_calls, delta_output_calls, persistent_state_bytes;
} gas_inc_counters;

/* Successful-call source-level value accesses, separate from abstract counters. */
typedef struct {
    uint64_t model_read_bytes, input_read_bytes, state_read_bytes;
    uint64_t state_write_bytes, workspace_read_bytes, workspace_write_bytes;
    uint64_t caller_output_write_bytes;
} gas_inc_payload_traffic;

int gas_inc_affine_validate_model(const gas_inc_affine_model *model);
int gas_inc_mlp_validate_model(const gas_inc_mlp_model *model);
void gas_inc_affine_state_reset(gas_inc_affine_state *state);
void gas_inc_mlp_state_reset(gas_inc_mlp_state *state);
void gas_inc_affine_counters_reset(gas_inc_counters *counters);
void gas_inc_mlp_counters_reset(gas_inc_counters *counters);

/* All non-NULL model/state/workspace/counters/input/output regions must be
 * disjoint. State must originate from its reset routine and successful calls
 * using the same immutable, successfully validated model. `counters` may be
 * NULL. Return 0 (including uint64 counter overflow) leaves state, counters
 * and caller output unchanged; workspace is caller-provided scratch. Logical
 * counters exclude validation scans, model/caller loads, loop control and
 * instrumentation. */
int gas_inc_affine_infer(const gas_inc_affine_model *model, gas_inc_affine_state *state,
                         gas_inc_affine_workspace *workspace, gas_inc_counters *counters,
                         const int8_t input[GAS_INC_DIM], int32_t output[GAS_INC_CLASSES]);
int gas_inc_mlp_infer(const gas_inc_mlp_model *model, gas_inc_mlp_state *state,
                      gas_inc_mlp_workspace *workspace, gas_inc_counters *counters,
                      const int8_t input[GAS_INC_DIM], int32_t output[GAS_INC_CLASSES]);
/* Observed variants execute the same numerical transitions. `traffic` must be
 * non-NULL and disjoint from all other regions; return0 also leaves it intact.
 * Successful records include validation and repeated source-value accesses,
 * excluding telemetry, scalar locals, construction/model loading, compiler
 * stack, cache transactions and machine-instruction claims. */
int gas_inc_affine_infer_observed(const gas_inc_affine_model *model, gas_inc_affine_state *state,
                                  gas_inc_affine_workspace *workspace, gas_inc_counters *counters,
                                  const int8_t input[GAS_INC_DIM], int32_t output[GAS_INC_CLASSES],
                                  gas_inc_payload_traffic *traffic);
int gas_inc_mlp_infer_observed(const gas_inc_mlp_model *model, gas_inc_mlp_state *state,
                               gas_inc_mlp_workspace *workspace, gas_inc_counters *counters,
                               const int8_t input[GAS_INC_DIM], int32_t output[GAS_INC_CLASSES],
                               gas_inc_payload_traffic *traffic);

/* Setup-only observed variants validate the immutable model and reset caller
 * state. `traffic` is required and all three regions must be non-overlapping.
 * Return 0 leaves state and traffic unchanged. Successful traffic counts the
 * model validation reads and the reset's explicit state writes only. */
int gas_inc_affine_initialize_observed(const gas_inc_affine_model *model,
                                       gas_inc_affine_state *state,
                                       gas_inc_payload_traffic *traffic);
int gas_inc_mlp_initialize_observed(const gas_inc_mlp_model *model,
                                    gas_inc_mlp_state *state,
                                    gas_inc_payload_traffic *traffic);

int gas_inc_affine_state_snapshot(const gas_inc_affine_state *state,
                                  int8_t last_input[GAS_INC_DIM], int32_t output[GAS_INC_CLASSES]);
int gas_inc_mlp_state_snapshot(const gas_inc_mlp_state *state,
                               int8_t last_input[GAS_INC_DIM], int32_t preactivation[GAS_INC_HIDDEN],
                               int8_t hidden[GAS_INC_HIDDEN], int32_t output[GAS_INC_CLASSES]);

size_t gas_inc_affine_model_sizeof(void);
size_t gas_inc_affine_state_sizeof(void);
size_t gas_inc_affine_workspace_sizeof(void);
size_t gas_inc_mlp_model_sizeof(void);
size_t gas_inc_mlp_state_sizeof(void);
size_t gas_inc_mlp_workspace_sizeof(void);
size_t gas_inc_counters_sizeof(void);
size_t gas_inc_payload_traffic_sizeof(void);
size_t gas_inc_input_sizeof(void);
size_t gas_inc_output_sizeof(void);
size_t gas_inc_affine_logical_state_bytes(void);
size_t gas_inc_mlp_logical_state_bytes(void);

#endif
