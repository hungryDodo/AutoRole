#include "gas_incremental.h"

#include <limits.h>
#include <string.h>

#define GAS_INC_AFFINE_STATE_BYTES (GAS_INC_DIM + 4 * GAS_INC_CLASSES)
#define GAS_INC_MLP_STATE_BYTES (GAS_INC_DIM + 5 * GAS_INC_HIDDEN + 4 * GAS_INC_CLASSES)

_Static_assert(GAS_INC_AFFINE_STATE_BYTES == 72, "fixed affine logical state");
_Static_assert(GAS_INC_MLP_STATE_BYTES == 232, "fixed MLP logical state");

static int counter_add(uint64_t *value, uint64_t increment) {
    if (UINT64_MAX - *value < increment) return 0;
    *value += increment;
    return 1;
}

static int input_valid(const int8_t input[GAS_INC_DIM]) {
    int d;
    if (!input) return 0;
    for (d = 0; d < GAS_INC_DIM; ++d) if (input[d] == INT8_MIN) return 0;
    return 1;
}

/* These helpers deliberately count source-level payload values, not compiler
 * loads, scalar temporaries, telemetry, or stack traffic. */
static int8_t pr_input(const int8_t *p, gas_inc_payload_traffic *t) { t->input_read_bytes++; return *p; }
static int8_t pr_model8(const int8_t *p, gas_inc_payload_traffic *t) { t->model_read_bytes++; return *p; }
static int32_t pr_model32(const int32_t *p, gas_inc_payload_traffic *t) { t->model_read_bytes += 4; return *p; }
static int8_t pr_state8(const int8_t *p, gas_inc_payload_traffic *t) { t->state_read_bytes++; return *p; }
static int32_t pr_state32(const int32_t *p, gas_inc_payload_traffic *t) { t->state_read_bytes += 4; return *p; }
static int64_t pr_work64(const int64_t *p, gas_inc_payload_traffic *t) { t->workspace_read_bytes += 8; return *p; }
static int8_t pr_work8(const int8_t *p, gas_inc_payload_traffic *t) { t->workspace_read_bytes++; return *p; }
static void pw_state8(int8_t *p, int8_t v, gas_inc_payload_traffic *t) { *p = v; t->state_write_bytes++; }
static void pw_state32(int32_t *p, int32_t v, gas_inc_payload_traffic *t) { *p = v; t->state_write_bytes += 4; }
static void pw_work64(int64_t *p, int64_t v, gas_inc_payload_traffic *t) { *p = v; t->workspace_write_bytes += 8; }
static void pw_work8(int8_t *p, int8_t v, gas_inc_payload_traffic *t) { *p = v; t->workspace_write_bytes++; }
static void pw_output32(int32_t *p, int32_t v, gas_inc_payload_traffic *t) { *p = v; t->caller_output_write_bytes += 4; }
static int regions_overlap(const void *left, size_t left_size, const void *right, size_t right_size) {
    uintptr_t l, r;
    if (!left || !right) return 1;
    l = (uintptr_t)left; r = (uintptr_t)right;
    if (left_size > UINTPTR_MAX - l || right_size > UINTPTR_MAX - r) return 1;
    return l < r + right_size && r < l + left_size;
}
static int setup_regions_valid(const void *model, size_t model_size, const void *state,
                               size_t state_size, const gas_inc_payload_traffic *traffic) {
    return model && state && traffic &&
           !regions_overlap(model, model_size, state, state_size) &&
           !regions_overlap(model, model_size, traffic, sizeof(*traffic)) &&
           !regions_overlap(state, state_size, traffic, sizeof(*traffic));
}
static int input_valid_observed(const int8_t in[GAS_INC_DIM], gas_inc_payload_traffic *t) {
    int d; if (!in) return 0;
    for (d = 0; d < GAS_INC_DIM; ++d) if (pr_input(&in[d], t) == INT8_MIN) return 0;
    return 1;
}
static int affine_valid_observed(const gas_inc_affine_model *m, gas_inc_payload_traffic *t) {
    int c, d; if (!m) return 0;
    for (c = 0; c < GAS_INC_CLASSES; ++c) { int32_t b = pr_model32(&m->bias[c], t); int64_t bound = b < 0 ? -(int64_t)b : b;
        for (d = 0; d < GAS_INC_DIM; ++d) { int64_t w = pr_model8(&m->weights[d][c], t); if (w == INT8_MIN) return 0; if (w < 0) w = -w; bound += 127 * w; }
        if (bound > INT32_MAX) return 0; }
    return 1;
}
static int mlp_valid_observed(const gas_inc_mlp_model *m, gas_inc_payload_traffic *t) {
    int c, d, h; int32_t multiplier; if (!m) return 0;
    multiplier = pr_model32(&m->hidden_multiplier_q30, t); if (multiplier <= 0) return 0;
    for (h = 0; h < GAS_INC_HIDDEN; ++h) { int32_t b = pr_model32(&m->b1[h], t); int64_t bound = b < 0 ? -(int64_t)b : b;
        for (d = 0; d < GAS_INC_DIM; ++d) { int64_t w = pr_model8(&m->w1[d][h], t); if (w == INT8_MIN) return 0; if (w < 0) w = -w; bound += 127 * w; }
        if (bound > INT32_MAX || bound > (INT64_MAX - (INT64_C(1) << 29)) / multiplier) return 0; }
    for (c = 0; c < GAS_INC_CLASSES; ++c) { int32_t b = pr_model32(&m->b2[c], t); int64_t bound = b < 0 ? -(int64_t)b : b;
        for (h = 0; h < GAS_INC_HIDDEN; ++h) { int64_t w = pr_model8(&m->w2[h][c], t); if (w == INT8_MIN) return 0; if (w < 0) w = -w; bound += 127 * w; }
        if (bound > INT32_MAX) return 0; }
    return 1;
}

static int counters_affine(gas_inc_counters *next, int changed, int memo, int delta) {
    next->persistent_state_bytes = GAS_INC_AFFINE_STATE_BYTES;
    if (!counter_add(&next->invocations, 1) || !counter_add(&next->comparisons, GAS_INC_DIM) ||
        !counter_add(&next->state_read_bytes, GAS_INC_DIM) ||
        !counter_add(&next->input_changed_codes, (uint64_t)changed)) return 0;
    if (memo) return counter_add(&next->memoized_calls, 1) &&
                     counter_add(&next->state_read_bytes, 4 * GAS_INC_CLASSES);
    if (delta) {
        if (!counter_add(&next->delta_output_calls, 1) ||
            !counter_add(&next->macs, (uint64_t)changed * GAS_INC_CLASSES) ||
            !counter_add(&next->subtracts, (uint64_t)changed) ||
            !counter_add(&next->state_read_bytes, (uint64_t)changed + 4 * GAS_INC_CLASSES)) return 0;
    } else if (!counter_add(&next->dense_output_calls, 1) ||
               !counter_add(&next->macs, GAS_INC_DIM * GAS_INC_CLASSES) ||
               !counter_add(&next->adds, GAS_INC_CLASSES)) return 0;
    return counter_add(&next->state_write_bytes, (uint64_t)changed + 4 * GAS_INC_CLASSES) &&
           counter_add(&next->state_read_bytes, 4 * GAS_INC_CLASSES);
}

static int counters_mlp(gas_inc_counters *next, int changed, int hidden_changed,
                        int first_delta, int output_delta) {
    next->persistent_state_bytes = GAS_INC_MLP_STATE_BYTES;
    if (!counter_add(&next->invocations, 1) || !counter_add(&next->comparisons, GAS_INC_DIM) ||
        !counter_add(&next->state_read_bytes, GAS_INC_DIM) ||
        !counter_add(&next->input_changed_codes, (uint64_t)changed)) return 0;
    if (!changed) return counter_add(&next->memoized_calls, 1) &&
                         counter_add(&next->state_read_bytes, 4 * GAS_INC_CLASSES);
    if (first_delta) {
        if (!counter_add(&next->delta_first_layer_calls, 1) ||
            !counter_add(&next->macs, (uint64_t)changed * GAS_INC_HIDDEN) ||
            !counter_add(&next->subtracts, (uint64_t)changed) ||
            !counter_add(&next->state_read_bytes, (uint64_t)changed + 4 * GAS_INC_HIDDEN)) return 0;
    } else if (!counter_add(&next->dense_first_layer_calls, 1) ||
               !counter_add(&next->macs, GAS_INC_DIM * GAS_INC_HIDDEN) ||
               !counter_add(&next->adds, GAS_INC_HIDDEN)) return 0;
    if (!counter_add(&next->requantizations, GAS_INC_HIDDEN) ||
        !counter_add(&next->clamps, GAS_INC_HIDDEN) ||
        !counter_add(&next->comparisons, GAS_INC_HIDDEN) ||
        !counter_add(&next->hidden_changed_codes, (uint64_t)hidden_changed) ||
        !counter_add(&next->state_read_bytes, GAS_INC_HIDDEN)) return 0;
    if (output_delta) {
        if (!counter_add(&next->delta_output_calls, 1) ||
            !counter_add(&next->macs, (uint64_t)hidden_changed * GAS_INC_CLASSES) ||
            !counter_add(&next->subtracts, (uint64_t)hidden_changed) ||
            !counter_add(&next->state_read_bytes, (uint64_t)hidden_changed + 4 * GAS_INC_CLASSES)) return 0;
    } else if (!counter_add(&next->dense_output_calls, 1) ||
               !counter_add(&next->macs, GAS_INC_HIDDEN * GAS_INC_CLASSES) ||
               !counter_add(&next->adds, GAS_INC_CLASSES)) return 0;
    return counter_add(&next->state_write_bytes, (uint64_t)changed + 5 * GAS_INC_HIDDEN + 4 * GAS_INC_CLASSES) &&
           counter_add(&next->state_read_bytes, 4 * GAS_INC_CLASSES);
}

int gas_inc_affine_validate_model(const gas_inc_affine_model *model) {
    int c, d;
    if (!model) return 0;
    for (c = 0; c < GAS_INC_CLASSES; ++c) {
        int64_t bound = model->bias[c] < 0 ? -(int64_t)model->bias[c] : model->bias[c];
        for (d = 0; d < GAS_INC_DIM; ++d) {
            int64_t weight = model->weights[d][c];
            if (weight == INT8_MIN) return 0;
            if (weight < 0) weight = -weight;
            bound += 127 * weight;
        }
        if (bound > INT32_MAX) return 0;
    }
    return 1;
}

int gas_inc_mlp_validate_model(const gas_inc_mlp_model *model) {
    int c, d, h;
    if (!model || model->hidden_multiplier_q30 <= 0) return 0;
    for (h = 0; h < GAS_INC_HIDDEN; ++h) {
        int64_t bound = model->b1[h] < 0 ? -(int64_t)model->b1[h] : model->b1[h];
        for (d = 0; d < GAS_INC_DIM; ++d) {
            int64_t weight = model->w1[d][h];
            if (weight == INT8_MIN) return 0;
            if (weight < 0) weight = -weight;
            bound += 127 * weight;
        }
        if (bound > INT32_MAX ||
            bound > (INT64_MAX - (INT64_C(1) << 29)) / model->hidden_multiplier_q30) return 0;
    }
    for (c = 0; c < GAS_INC_CLASSES; ++c) {
        int64_t bound = model->b2[c] < 0 ? -(int64_t)model->b2[c] : model->b2[c];
        for (h = 0; h < GAS_INC_HIDDEN; ++h) {
            int64_t weight = model->w2[h][c];
            if (weight == INT8_MIN) return 0;
            if (weight < 0) weight = -weight;
            bound += 127 * weight;
        }
        if (bound > INT32_MAX) return 0;
    }
    return 1;
}

void gas_inc_affine_state_reset(gas_inc_affine_state *state) {
    int d;
    if (!state) return;
    for (d = 0; d < GAS_INC_DIM; ++d) state->last_input[d] = INT8_MIN;
    memset(state->output, 0, sizeof(state->output));
}

void gas_inc_mlp_state_reset(gas_inc_mlp_state *state) {
    int d, h;
    if (!state) return;
    for (d = 0; d < GAS_INC_DIM; ++d) state->last_input[d] = INT8_MIN;
    for (h = 0; h < GAS_INC_HIDDEN; ++h) state->hidden[h] = INT8_MIN;
    memset(state->preactivation, 0, sizeof(state->preactivation));
    memset(state->output, 0, sizeof(state->output));
}

void gas_inc_affine_counters_reset(gas_inc_counters *counters) {
    if (!counters) return;
    memset(counters, 0, sizeof(*counters));
    counters->persistent_state_bytes = GAS_INC_AFFINE_STATE_BYTES;
}

void gas_inc_mlp_counters_reset(gas_inc_counters *counters) {
    if (!counters) return;
    memset(counters, 0, sizeof(*counters));
    counters->persistent_state_bytes = GAS_INC_MLP_STATE_BYTES;
}

int gas_inc_affine_initialize_observed(const gas_inc_affine_model *model,
                                       gas_inc_affine_state *state,
                                       gas_inc_payload_traffic *traffic) {
    gas_inc_payload_traffic next = {0};
    int d, c;
    if (!setup_regions_valid(model, sizeof(*model), state, sizeof(*state), traffic) ||
        !affine_valid_observed(model, &next)) return 0;
    for (d = 0; d < GAS_INC_DIM; ++d) pw_state8(&state->last_input[d], INT8_MIN, &next);
    for (c = 0; c < GAS_INC_CLASSES; ++c) pw_state32(&state->output[c], 0, &next);
    *traffic = next;
    return 1;
}

int gas_inc_mlp_initialize_observed(const gas_inc_mlp_model *model,
                                    gas_inc_mlp_state *state,
                                    gas_inc_payload_traffic *traffic) {
    gas_inc_payload_traffic next = {0};
    int d, h, c;
    if (!setup_regions_valid(model, sizeof(*model), state, sizeof(*state), traffic) ||
        !mlp_valid_observed(model, &next)) return 0;
    for (d = 0; d < GAS_INC_DIM; ++d) pw_state8(&state->last_input[d], INT8_MIN, &next);
    for (h = 0; h < GAS_INC_HIDDEN; ++h) {
        pw_state32(&state->preactivation[h], 0, &next);
        pw_state8(&state->hidden[h], INT8_MIN, &next);
    }
    for (c = 0; c < GAS_INC_CLASSES; ++c) pw_state32(&state->output[c], 0, &next);
    *traffic = next;
    return 1;
}

int gas_inc_affine_infer(const gas_inc_affine_model *model, gas_inc_affine_state *state,
                         gas_inc_affine_workspace *workspace, gas_inc_counters *counters,
                         const int8_t input[GAS_INC_DIM], int32_t output[GAS_INC_CLASSES]) {
    gas_inc_counters next;
    int c, d, changed = 0, delta;
    if (!model || !state || !workspace || !output || !input_valid(input) ||
        !gas_inc_affine_validate_model(model)) return 0;
    for (d = 0; d < GAS_INC_DIM; ++d) if (input[d] != state->last_input[d]) ++changed;
    if (!changed) {
        if (counters) {
            next = *counters;
            if (!counters_affine(&next, 0, 1, 0)) return 0;
        }
        memcpy(output, state->output, sizeof(state->output));
        if (counters) *counters = next;
        return 1;
    }
    delta = changed * GAS_INC_CLASSES < GAS_INC_DIM * GAS_INC_CLASSES;
    for (c = 0; c < GAS_INC_CLASSES; ++c) {
        int64_t value = delta ? state->output[c] : model->bias[c];
        for (d = 0; d < GAS_INC_DIM; ++d) {
            if (delta) {
                if (input[d] != state->last_input[d])
                    value += (int64_t)(input[d] - state->last_input[d]) * model->weights[d][c];
            } else value += (int64_t)input[d] * model->weights[d][c];
        }
        if (value < INT32_MIN || value > INT32_MAX) return 0;
        workspace->candidate_output[c] = value;
    }
    if (counters) {
        next = *counters;
        if (!counters_affine(&next, changed, 0, delta)) return 0;
    }
    for (d = 0; d < GAS_INC_DIM; ++d)
        if (input[d] != state->last_input[d]) state->last_input[d] = input[d];
    for (c = 0; c < GAS_INC_CLASSES; ++c) state->output[c] = (int32_t)workspace->candidate_output[c];
    memcpy(output, state->output, sizeof(state->output));
    if (counters) *counters = next;
    return 1;
}

int gas_inc_mlp_infer(const gas_inc_mlp_model *model, gas_inc_mlp_state *state,
                      gas_inc_mlp_workspace *workspace, gas_inc_counters *counters,
                      const int8_t input[GAS_INC_DIM], int32_t output[GAS_INC_CLASSES]) {
    gas_inc_counters next;
    int c, d, h, changed = 0, hidden_changed = 0, first_delta, output_delta;
    if (!model || !state || !workspace || !output || !input_valid(input) ||
        !gas_inc_mlp_validate_model(model)) return 0;
    for (d = 0; d < GAS_INC_DIM; ++d) if (input[d] != state->last_input[d]) ++changed;
    if (!changed) {
        if (counters) {
            next = *counters;
            if (!counters_mlp(&next, 0, 0, 0, 0)) return 0;
        }
        memcpy(output, state->output, sizeof(state->output));
        if (counters) *counters = next;
        return 1;
    }
    first_delta = changed * GAS_INC_HIDDEN < GAS_INC_DIM * GAS_INC_HIDDEN;
    for (h = 0; h < GAS_INC_HIDDEN; ++h) {
        int64_t value = first_delta ? state->preactivation[h] : model->b1[h];
        for (d = 0; d < GAS_INC_DIM; ++d) {
            if (first_delta) {
                if (input[d] != state->last_input[d])
                    value += (int64_t)(input[d] - state->last_input[d]) * model->w1[d][h];
            } else value += (int64_t)input[d] * model->w1[d][h];
        }
        if (value < INT32_MIN || value > INT32_MAX) return 0;
        workspace->candidate_preactivation[h] = value;
        if (value <= 0) workspace->candidate_hidden[h] = 0;
        else {
            int64_t scaled = (value * model->hidden_multiplier_q30 + (INT64_C(1) << 29)) >> 30;
            workspace->candidate_hidden[h] = (int8_t)(scaled > 127 ? 127 : scaled);
        }
        if (workspace->candidate_hidden[h] != state->hidden[h]) ++hidden_changed;
    }
    output_delta = hidden_changed * GAS_INC_CLASSES < GAS_INC_HIDDEN * GAS_INC_CLASSES;
    for (c = 0; c < GAS_INC_CLASSES; ++c) {
        int64_t value = output_delta ? state->output[c] : model->b2[c];
        for (h = 0; h < GAS_INC_HIDDEN; ++h) {
            if (output_delta) {
                if (workspace->candidate_hidden[h] != state->hidden[h])
                    value += (int64_t)(workspace->candidate_hidden[h] - state->hidden[h]) * model->w2[h][c];
            } else value += (int64_t)workspace->candidate_hidden[h] * model->w2[h][c];
        }
        if (value < INT32_MIN || value > INT32_MAX) return 0;
        workspace->candidate_output[c] = value;
    }
    if (counters) {
        next = *counters;
        if (!counters_mlp(&next, changed, hidden_changed, first_delta, output_delta)) return 0;
    }
    for (d = 0; d < GAS_INC_DIM; ++d)
        if (input[d] != state->last_input[d]) state->last_input[d] = input[d];
    for (h = 0; h < GAS_INC_HIDDEN; ++h) {
        state->preactivation[h] = (int32_t)workspace->candidate_preactivation[h];
        state->hidden[h] = workspace->candidate_hidden[h];
    }
    for (c = 0; c < GAS_INC_CLASSES; ++c) state->output[c] = (int32_t)workspace->candidate_output[c];
    memcpy(output, state->output, sizeof(state->output));
    if (counters) *counters = next;
    return 1;
}

int gas_inc_affine_infer_observed(const gas_inc_affine_model *m, gas_inc_affine_state *s,
                                  gas_inc_affine_workspace *w, gas_inc_counters *counters,
                                  const int8_t in[GAS_INC_DIM], int32_t out[GAS_INC_CLASSES],
                                  gas_inc_payload_traffic *traffic) {
    gas_inc_counters next;
    gas_inc_payload_traffic t = {0};
    int c, d, changed = 0, delta;
    if (!traffic || !m || !s || !w || !out || !input_valid_observed(in, &t) || !affine_valid_observed(m, &t)) return 0;
    for (d = 0; d < GAS_INC_DIM; ++d) {
        int8_t x = pr_input(&in[d], &t), old = pr_state8(&s->last_input[d], &t);
        if (x != old) ++changed;
    }
    if (!changed) {
        if (counters) { next = *counters; if (!counters_affine(&next, 0, 1, 0)) return 0; }
        for (c = 0; c < GAS_INC_CLASSES; ++c) {
            pw_output32(&out[c], pr_state32(&s->output[c], &t), &t);
        }
        if (counters) *counters = next;
        *traffic = t;
        return 1;
    }
    delta = changed * GAS_INC_CLASSES < GAS_INC_DIM * GAS_INC_CLASSES;
    for (c = 0; c < GAS_INC_CLASSES; ++c) {
        int64_t value = delta ? pr_state32(&s->output[c], &t) : pr_model32(&m->bias[c], &t);
        for (d = 0; d < GAS_INC_DIM; ++d) {
            int8_t x = pr_input(&in[d], &t);
            if (delta) {
                int8_t old = pr_state8(&s->last_input[d], &t);
                if (x != old) value += (int64_t)(x - old) * pr_model8(&m->weights[d][c], &t);
            } else value += (int64_t)x * pr_model8(&m->weights[d][c], &t);
        }
        if (value < INT32_MIN || value > INT32_MAX) return 0;
        pw_work64(&w->candidate_output[c], value, &t);
    }
    if (counters) { next = *counters; if (!counters_affine(&next, changed, 0, delta)) return 0; }
    for (d = 0; d < GAS_INC_DIM; ++d) {
        int8_t x = pr_input(&in[d], &t), old = pr_state8(&s->last_input[d], &t);
        if (x != old) pw_state8(&s->last_input[d], x, &t);
    }
    for (c = 0; c < GAS_INC_CLASSES; ++c) pw_state32(&s->output[c], (int32_t)pr_work64(&w->candidate_output[c], &t), &t);
    for (c = 0; c < GAS_INC_CLASSES; ++c) {
        pw_output32(&out[c], pr_state32(&s->output[c], &t), &t);
    }
    if (counters) *counters = next;
    *traffic = t;
    return 1;
}

int gas_inc_mlp_infer_observed(const gas_inc_mlp_model *m, gas_inc_mlp_state *s,
                               gas_inc_mlp_workspace *w, gas_inc_counters *counters,
                               const int8_t in[GAS_INC_DIM], int32_t out[GAS_INC_CLASSES],
                               gas_inc_payload_traffic *traffic) {
    gas_inc_counters next;
    gas_inc_payload_traffic t = {0};
    int c, d, h, changed = 0, hidden_changed = 0, first_delta, output_delta;
    if (!traffic || !m || !s || !w || !out || !input_valid_observed(in, &t) || !mlp_valid_observed(m, &t)) return 0;
    for (d = 0; d < GAS_INC_DIM; ++d) {
        int8_t x = pr_input(&in[d], &t), old = pr_state8(&s->last_input[d], &t);
        if (x != old) ++changed;
    }
    if (!changed) {
        if (counters) { next = *counters; if (!counters_mlp(&next, 0, 0, 0, 0)) return 0; }
        for (c = 0; c < GAS_INC_CLASSES; ++c) {
            pw_output32(&out[c], pr_state32(&s->output[c], &t), &t);
        }
        if (counters) *counters = next;
        *traffic = t;
        return 1;
    }
    first_delta = changed * GAS_INC_HIDDEN < GAS_INC_DIM * GAS_INC_HIDDEN;
    for (h = 0; h < GAS_INC_HIDDEN; ++h) {
        int8_t hidden;
        int64_t value = first_delta ? pr_state32(&s->preactivation[h], &t) : pr_model32(&m->b1[h], &t);
        for (d = 0; d < GAS_INC_DIM; ++d) {
            int8_t x = pr_input(&in[d], &t);
            if (first_delta) {
                int8_t old = pr_state8(&s->last_input[d], &t);
                if (x != old) value += (int64_t)(x - old) * pr_model8(&m->w1[d][h], &t);
            } else value += (int64_t)x * pr_model8(&m->w1[d][h], &t);
        }
        if (value < INT32_MIN || value > INT32_MAX) return 0;
        pw_work64(&w->candidate_preactivation[h], value, &t);
        if (value <= 0) hidden = 0;
        else {
            int32_t multiplier = pr_model32(&m->hidden_multiplier_q30, &t);
            int64_t scaled = (value * multiplier + (INT64_C(1) << 29)) >> 30;
            hidden = (int8_t)(scaled > 127 ? 127 : scaled);
        }
        pw_work8(&w->candidate_hidden[h], hidden, &t);
        if (hidden != pr_state8(&s->hidden[h], &t)) ++hidden_changed;
    }
    output_delta = hidden_changed * GAS_INC_CLASSES < GAS_INC_HIDDEN * GAS_INC_CLASSES;
    for (c = 0; c < GAS_INC_CLASSES; ++c) {
        int64_t value = output_delta ? pr_state32(&s->output[c], &t) : pr_model32(&m->b2[c], &t);
        for (h = 0; h < GAS_INC_HIDDEN; ++h) {
            int8_t hidden = pr_work8(&w->candidate_hidden[h], &t);
            if (output_delta) {
                int8_t old = pr_state8(&s->hidden[h], &t);
                if (hidden != old) value += (int64_t)(hidden - old) * pr_model8(&m->w2[h][c], &t);
            } else value += (int64_t)hidden * pr_model8(&m->w2[h][c], &t);
        }
        if (value < INT32_MIN || value > INT32_MAX) return 0;
        pw_work64(&w->candidate_output[c], value, &t);
    }
    if (counters) { next = *counters; if (!counters_mlp(&next, changed, hidden_changed, first_delta, output_delta)) return 0; }
    for (d = 0; d < GAS_INC_DIM; ++d) {
        int8_t x = pr_input(&in[d], &t), old = pr_state8(&s->last_input[d], &t);
        if (x != old) pw_state8(&s->last_input[d], x, &t);
    }
    for (h = 0; h < GAS_INC_HIDDEN; ++h) {
        pw_state32(&s->preactivation[h], (int32_t)pr_work64(&w->candidate_preactivation[h], &t), &t);
        pw_state8(&s->hidden[h], pr_work8(&w->candidate_hidden[h], &t), &t);
    }
    for (c = 0; c < GAS_INC_CLASSES; ++c) pw_state32(&s->output[c], (int32_t)pr_work64(&w->candidate_output[c], &t), &t);
    for (c = 0; c < GAS_INC_CLASSES; ++c) {
        pw_output32(&out[c], pr_state32(&s->output[c], &t), &t);
    }
    if (counters) *counters = next;
    *traffic = t;
    return 1;
}

int gas_inc_affine_state_snapshot(const gas_inc_affine_state *state,
                                  int8_t last_input[GAS_INC_DIM], int32_t output[GAS_INC_CLASSES]) {
    if (!state || !last_input || !output) return 0;
    memcpy(last_input, state->last_input, sizeof(state->last_input));
    memcpy(output, state->output, sizeof(state->output));
    return 1;
}

int gas_inc_mlp_state_snapshot(const gas_inc_mlp_state *state,
                               int8_t last_input[GAS_INC_DIM], int32_t preactivation[GAS_INC_HIDDEN],
                               int8_t hidden[GAS_INC_HIDDEN], int32_t output[GAS_INC_CLASSES]) {
    if (!state || !last_input || !preactivation || !hidden || !output) return 0;
    memcpy(last_input, state->last_input, sizeof(state->last_input));
    memcpy(preactivation, state->preactivation, sizeof(state->preactivation));
    memcpy(hidden, state->hidden, sizeof(state->hidden));
    memcpy(output, state->output, sizeof(state->output));
    return 1;
}

size_t gas_inc_affine_model_sizeof(void) { return sizeof(gas_inc_affine_model); }
size_t gas_inc_affine_state_sizeof(void) { return sizeof(gas_inc_affine_state); }
size_t gas_inc_affine_workspace_sizeof(void) { return sizeof(gas_inc_affine_workspace); }
size_t gas_inc_mlp_model_sizeof(void) { return sizeof(gas_inc_mlp_model); }
size_t gas_inc_mlp_state_sizeof(void) { return sizeof(gas_inc_mlp_state); }
size_t gas_inc_mlp_workspace_sizeof(void) { return sizeof(gas_inc_mlp_workspace); }
size_t gas_inc_counters_sizeof(void) { return sizeof(gas_inc_counters); }
size_t gas_inc_payload_traffic_sizeof(void) { return sizeof(gas_inc_payload_traffic); }
size_t gas_inc_input_sizeof(void) { return GAS_INC_DIM * sizeof(int8_t); }
size_t gas_inc_output_sizeof(void) { return GAS_INC_CLASSES * sizeof(int32_t); }
size_t gas_inc_affine_logical_state_bytes(void) { return GAS_INC_AFFINE_STATE_BYTES; }
size_t gas_inc_mlp_logical_state_bytes(void) { return GAS_INC_MLP_STATE_BYTES; }
