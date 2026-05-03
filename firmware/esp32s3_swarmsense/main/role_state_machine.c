/**
 * role_state_machine.c - Role State Machine Implementation
 *
 * Phase 4.9 Layer 0: State machine for distributed role negotiation.
 */

#include <string.h>
#include "role_state_machine.h"
#include "esp_log.h"

static const char* TAG = "role_sm";

/* Default bidding parameters */
#define DEFAULT_BID_MARGIN_Q   50   /**< 0.05 in Q8.8 format (50/1024 ≈ 0.049) */
#define DEFAULT_CONFIRM_ROUNDS 3
#define DEFAULT_FALLBACK_ROUNDS 3

esp_err_t role_sm_init(role_state_machine_t* sm) {
    if (sm == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    memset(sm, 0, sizeof(*sm));
    sm->state = RSM_INIT;
    sm->bid_margin = 0.05f;
    sm->confirm_rounds = DEFAULT_CONFIRM_ROUNDS;
    sm->fallback_rounds = DEFAULT_FALLBACK_ROUNDS;

    ESP_LOGI(TAG, "role_sm_init: state=INIT");
    return ESP_OK;
}

esp_err_t role_sm_update(role_state_machine_t* sm,
                          uint16_t my_conf,
                          uint16_t best_conf,
                          uint32_t timestamp_ms) {
    if (sm == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    /* Calculate margin as fraction: (my_conf - best_conf) / 1024.0 */
    int16_t conf_diff = (int16_t)my_conf - (int16_t)best_conf;
    float margin = (float)conf_diff / 1024.0f;

    sm->last_bid_ts_ms = timestamp_ms;

    switch (sm->state) {
        case RSM_INIT:
            sm->state = RSM_SYNC;
            ESP_LOGI(TAG, "RSM_INIT -> RSM_SYNC");
            break;

        case RSM_SYNC:
            /* After sync, move to general/competing */
            sm->state = RSM_GENERAL;
            ESP_LOGI(TAG, "RSM_SYNC -> RSM_GENERAL");
            break;

        case RSM_GENERAL:
        case RSM_COMPETING: {
            /* Check if we won this round */
            if (margin >= sm->bid_margin) {
                /* We won this round */
                sm->consecutive_wins++;
                sm->consecutive_losses = 0;

                ESP_LOGD(TAG, "Bid WIN: margin=%.3f wins=%u/%u",
                         margin, sm->consecutive_wins, sm->confirm_rounds);

                if (sm->consecutive_wins >= sm->confirm_rounds) {
                    sm->state = RSM_ASSIGNED;
                    ESP_LOGI(TAG, "RSM_GENERAL/COMPETING -> RSM_ASSIGNED (confirmed)");
                } else {
                    sm->state = RSM_COMPETING;
                }
            } else {
                /* We lost this round */
                sm->consecutive_losses++;
                sm->consecutive_wins = 0;

                ESP_LOGD(TAG, "Bid LOSS: margin=%.3f losses=%u/%u",
                         margin, sm->consecutive_losses, sm->fallback_rounds);

                if (sm->consecutive_losses >= sm->fallback_rounds) {
                    sm->state = RSM_FALLBACK;
                    ESP_LOGI(TAG, "RSM_GENERAL/COMPETING -> RSM_FALLBACK");
                } else {
                    sm->state = RSM_COMPETING;
                }
            }
            break;
        }

        case RSM_ASSIGNED:
            /* Check if we've lost enough consecutive rounds to fall back */
            if (margin < -sm->bid_margin) {
                sm->consecutive_losses++;
                sm->consecutive_wins = 0;

                if (sm->consecutive_losses >= sm->fallback_rounds) {
                    sm->state = RSM_FALLBACK;
                    ESP_LOGI(TAG, "RSM_ASSIGNED -> RSM_FALLBACK");
                }
            } else {
                sm->consecutive_losses = 0;
            }
            break;

        case RSM_FALLBACK:
            /* Try to recover - transition back to competing */
            sm->state = RSM_COMPETING;
            sm->consecutive_wins = 0;
            sm->consecutive_losses = 0;
            ESP_LOGI(TAG, "RSM_FALLBACK -> RSM_COMPETING (recovery attempt)");
            break;
    }

    return ESP_OK;
}

rsm_state_t role_sm_get_state(const role_state_machine_t* sm) {
    if (sm == NULL) {
        return RSM_INIT;
    }
    return sm->state;
}

esp_err_t role_sm_force_state(role_state_machine_t* sm, rsm_state_t state) {
    if (sm == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    ESP_LOGI(TAG, "force_state: %d -> %d", sm->state, state);
    sm->state = state;
    sm->consecutive_wins = 0;
    sm->consecutive_losses = 0;

    return ESP_OK;
}
