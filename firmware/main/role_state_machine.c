#include "role_state_machine.h"
#include <string.h>

bool role_sm_update(role_sm_t *sm,
                    const gossip_message_t *neighbor_msgs,
                    int num_neighbors,
                    float my_class_conf,
                    uint8_t my_position_tag) {
    // Find neighbor with same role at highest confidence
    float max_competitor_conf = 0.0f;

    for (int i = 0; i < num_neighbors; i++) {
        if (neighbor_msgs[i].current_role == sm->current_role) {
            float conf = (float)neighbor_msgs[i].role_confidence_fp16;
            if (conf > max_competitor_conf) {
                max_competitor_conf = conf;
            }
        }
    }

    bool need_switch = false;

    if (sm->role_confidence < max_competitor_conf - ROLE_MARGIN) {
        // Yield: fall back to GENERAL
        sm->current_role = ROLE_GENERAL;
        sm->role_confidence = my_class_conf * 0.5f;
        sm->win_streak = 0;
        sm->role_confirmed = false;
        need_switch = true;
    } else if (sm->role_confidence > max_competitor_conf + ROLE_MARGIN) {
        sm->win_streak++;
        if (sm->win_streak >= WIN_STREAK_REQUIRED) {
            sm->role_confirmed = true;
        }
    }

    return need_switch;
}