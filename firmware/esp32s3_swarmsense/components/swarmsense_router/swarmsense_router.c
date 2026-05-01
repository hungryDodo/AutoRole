/**
 * @file swarmsense_router.c
 * @brief Margin-based specialist router implementation
 */

#include "swarmsense_router.h"
#include "swarmsense_profiler.h"

int swarmsense_select_specialist(const router_msg_t* msgs, int num_nodes, const router_config_t* cfg)
{
    int result = 255;

    swarmsense_profiler_mark(PROF_PHASE_ROUTE, PROF_MARK_BEGIN);

    if (!msgs || num_nodes <= 0 || !cfg) {
        goto done;
    }

    /* Find node with maximum margin >= threshold */
    int best_node = -1;
    int16_t best_margin = -1;

    for (int i = 0; i < num_nodes; i++) {
        if (swarmsense_validate_msg(&msgs[i]) != 0) {
            continue;
        }
        if (msgs[i].margin_q >= cfg->threshold_q && msgs[i].margin_q > best_margin) {
            best_margin = msgs[i].margin_q;
            best_node = msgs[i].node_id;
        }
    }

    if (best_node >= 0) {
        result = best_node;
        goto done;
    }

    /* Fallback: highest confidence */
    if (cfg->fallback_policy == FALLBACK_HIGHEST_CONFIDENCE) {
        int16_t best_conf = -1;
        best_node = 0;
        for (int i = 0; i < num_nodes; i++) {
            if (swarmsense_validate_msg(&msgs[i]) != 0) {
                continue;
            }
            if (msgs[i].confidence_q > best_conf) {
                best_conf = msgs[i].confidence_q;
                best_node = msgs[i].node_id;
            }
        }
        result = best_node;
        goto done;
    }

    /* Fallback: node 0 */
    result = 0;

done:
    swarmsense_profiler_mark(PROF_PHASE_ROUTE, PROF_MARK_END);
    return result;
}

void swarmsense_init_default(router_config_t* cfg)
{
    if (!cfg) return;
    cfg->threshold_q = 307;  /* 0.3 * 1024 */
    cfg->num_nodes = ROUTER_NUM_NODES;
    cfg->fallback_policy = FALLBACK_HIGHEST_CONFIDENCE;
}

int swarmsense_validate_msg(const router_msg_t* msg)
{
    if (!msg) return -1;
    if (msg->node_id >= ROUTER_NUM_NODES) return -1;
    if (msg->confidence_q < 0 || msg->confidence_q > ROUTER_SCALE) return -1;
    if (msg->margin_q < 0) return -1;
    return 0;
}
