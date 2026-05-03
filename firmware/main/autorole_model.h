#ifndef AUTOROLE_MODEL_H
#define AUTOROLE_MODEL_H

#include <stdint.h>
#include <stdbool.h>

typedef struct {
    void *arena_base;
    size_t arena_size;
    void *backbone_model_data;
    void *role_heads_data;
    uint8_t active_role;
    bool initialized;
} autorole_model_t;

bool model_init(autorole_model_t *model, void *arena, size_t arena_size);
bool model_invoke(autorole_model_t *model, const float *input, float *output, int input_len);
bool model_switch_role(autorole_model_t *model, uint8_t role_id);

#endif