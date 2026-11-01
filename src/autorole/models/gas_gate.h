#ifndef AUTOROLE_GAS_GATE_H
#define AUTOROLE_GAS_GATE_H

/* Frozen 30-code gate plus the opt-in observed combined ABI.  The observed
 * entry point allocates nothing: model and workspace ownership stays with its
 * caller.  Its byte counts are source-value payload accesses, not CPU loads,
 * physical RAM, cache transactions, stack, or telemetry traffic. */
#include <stddef.h>
#include <stdint.h>

#define GAS_GATE_LOGITS 10
#define GAS_GATE_FEATURES 30

typedef struct {
    int8_t weights[GAS_GATE_FEATURES];
    int32_t bias;
    int32_t fit_max_abs_accumulator;
    int32_t threshold;
} gas_gate_model;

typedef struct { int8_t features[GAS_GATE_FEATURES]; } gas_gate_workspace;

typedef struct {
    uint64_t model_read_bytes;
    uint64_t input_read_bytes;
    uint64_t workspace_read_bytes;
    uint64_t workspace_write_bytes;
    uint64_t output_write_bytes;
} gas_gate_traffic;

int gas_gate_feature_codes(const int32_t cheap[GAS_GATE_LOGITS], const uint8_t probability[GAS_GATE_LOGITS],
                           uint32_t age, uint8_t node_id, int32_t fit_max_abs_accumulator,
                           int8_t out[GAS_GATE_FEATURES]);
int gas_gate_accumulate(const int8_t features[GAS_GATE_FEATURES], const int8_t weights[GAS_GATE_FEATURES],
                        int32_t bias, int32_t *accumulator);
int gas_gate_action(const int8_t features[GAS_GATE_FEATURES], const int8_t weights[GAS_GATE_FEATURES],
                    int32_t bias, int32_t threshold, int32_t *accumulator, int *choose_full);

/* Every region is non-NULL and pairwise disjoint.  On failure caller outputs
 * and traffic remain byte-for-byte unchanged; workspace is scratch and may
 * change.  The immutable model is validated on each C call for ABI safety.
 * Scalar age/node arguments and all telemetry are intentionally uncounted. */
int gas_gate_execute_observed(const gas_gate_model *model,
                              const int32_t cheap[GAS_GATE_LOGITS],
                              const uint8_t probability[GAS_GATE_LOGITS],
                              uint32_t age, uint8_t node_id,
                              gas_gate_workspace *workspace,
                              int32_t *accumulator, uint8_t *choice,
                              gas_gate_traffic *traffic);

size_t gas_gate_model_sizeof(void);
size_t gas_gate_workspace_sizeof(void);
size_t gas_gate_traffic_sizeof(void);
size_t gas_gate_accumulator_sizeof(void);
size_t gas_gate_choice_sizeof(void);

#endif
