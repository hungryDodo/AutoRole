/**
 * role_state_machine.h - Role State Machine (RSM)
 *
 * Phase 4.9 Layer 0: State machine for distributed role negotiation.
 * Implements bidding logic with margin threshold and confirmation rounds.
 */

#pragma once

#include <stdint.h>
#include "esp_err.h"
#include "autorole_model.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Role State Machine states.
 */
typedef enum {
    RSM_INIT = 0,        /**< Initial state, no role assigned yet */
    RSM_SYNC = 1,        /**< Synchronizing with other nodes */
    RSM_GENERAL = 2,     /**< General operation, competing for specialist role */
    RSM_COMPETING = 3,   /**< Actively bidding for specialist role */
    RSM_ASSIGNED = 4,    /**< Successfully assigned as specialist */
    RSM_FALLBACK = 5     /**< Fell back to non-specialist role */
} rsm_state_t;

/**
 * Role State Machine context.
 */
typedef struct {
    rsm_state_t state;
    autorole_role_t current_role;

    /* Bidding state */
    uint8_t consecutive_wins;   /**< Consecutive rounds won */
    uint8_t consecutive_losses; /**< Consecutive rounds lost */
    uint32_t last_bid_ts_ms;    /**< Timestamp of last bid */

    /* Configuration */
    float bid_margin;           /**< Minimum margin to win bid (default 0.05) */
    uint8_t confirm_rounds;     /**< Rounds to confirm win (default 3) */
    uint8_t fallback_rounds;    /**< Rounds before fallback (default 3) */
} role_state_machine_t;

/**
 * Initialize the role state machine.
 *
 * @param sm Pointer to uninitialized state machine
 * @return ESP_OK on success
 */
esp_err_t role_sm_init(role_state_machine_t* sm);

/**
 * Update the role state machine with new observations.
 * Implements basic bidding logic:
 *   - margin = 0.05 (5% confidence margin required to win)
 *   - Confirm after 3 consecutive rounds of winning bid
 *   - Fallback after 3 consecutive rounds of losing
 *
 * @param sm          State machine to update
 * @param my_conf     My node's confidence (Q format, 0-1000)
 * @param best_conf   Best competing confidence (Q format, 0-1000)
 * @param timestamp_ms Current timestamp in milliseconds
 * @return ESP_OK on success
 */
esp_err_t role_sm_update(role_state_machine_t* sm,
                          uint16_t my_conf,
                          uint16_t best_conf,
                          uint32_t timestamp_ms);

/**
 * Get the current state of the role state machine.
 *
 * @param sm State machine
 * @return Current rsm_state_t
 */
rsm_state_t role_sm_get_state(const role_state_machine_t* sm);

/**
 * Force transition to a specific state.
 *
 * @param sm    State machine
 * @param state Target state
 * @return ESP_OK on success
 */
esp_err_t role_sm_force_state(role_state_machine_t* sm, rsm_state_t state);

#ifdef __cplusplus
}
#endif
