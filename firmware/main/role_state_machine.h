#ifndef ROLE_STATE_MACHINE_H
#define ROLE_STATE_MACHINE_H

#include <stdbool.h>
#include "swarmsense_transport.h"

#define MAX_NEIGHBORS 10
#define ROLE_MARGIN 0.05f
#define WIN_STREAK_REQUIRED 3

typedef enum {
    ROLE_GENERAL = 0,
    ROLE_LOC_WRIST = 1,
    ROLE_LOC_CHEST = 2,
    ROLE_LOC_ANKLE = 3,
    ROLE_FAULT_DE = 4,
    ROLE_FAULT_FE = 5,
    ROLE_RELAY = 6
} autorole_role_t;

typedef struct {
    autorole_role_t current_role;
    float role_confidence;
    int win_streak;
    bool role_confirmed;
} role_sm_t;

bool role_sm_update(role_sm_t *sm,
                    const gossip_message_t *neighbor_msgs,
                    int num_neighbors,
                    float my_class_conf,
                    uint8_t my_position_tag);

#endif