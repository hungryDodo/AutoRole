/**
 * @file test_margin_router.c
 * @brief Host smoke test for margin_router.c
 *
 * Compiles with: gcc -Wall -Wextra -std=c99 -I.. test_margin_router.c ../margin_router.c -o test_margin_router
 */

#include "../margin_router.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

/* ROUTER_SCALE = 1024, default threshold = 0.3 * 1024 = 307 */

static void test_select_by_margin_above_threshold(void)
{
    printf("Test: select_by_margin_above_threshold... ");

    router_msg_t msgs[3] = {
        { .node_id = 0, .predicted_label = 0, .confidence_q = 500, .margin_q = 100, .seq_id = 0, .timestamp_ms = 0 },
        { .node_id = 1, .predicted_label = 1, .confidence_q = 800, .margin_q = 400, .seq_id = 1, .timestamp_ms = 1 },
        { .node_id = 2, .predicted_label = 2, .confidence_q = 600, .margin_q = 200, .seq_id = 2, .timestamp_ms = 2 }
    };
    router_config_t cfg;
    router_init_default(&cfg);

    /* Node 1 has margin 400 >= threshold 307, so it should be selected */
    int result = select_specialist_node(msgs, 3, &cfg);
    assert(result == 1);

    printf("PASSED\n");
}

static void test_select_fallback_when_margin_below_threshold(void)
{
    printf("Test: select_fallback_when_margin_below_threshold... ");

    router_msg_t msgs[3] = {
        { .node_id = 0, .predicted_label = 0, .confidence_q = 500, .margin_q = 100, .seq_id = 0, .timestamp_ms = 0 },
        { .node_id = 1, .predicted_label = 1, .confidence_q = 900, .margin_q = 150, .seq_id = 1, .timestamp_ms = 1 },
        { .node_id = 2, .predicted_label = 2, .confidence_q = 600, .margin_q = 200, .seq_id = 2, .timestamp_ms = 2 }
    };
    router_config_t cfg;
    router_init_default(&cfg);

    /* All margins < threshold (307), so fallback to highest confidence (node 1) */
    int result = select_specialist_node(msgs, 3, &cfg);
    assert(result == 1);

    printf("PASSED\n");
}

static void test_select_3_nodes(void)
{
    printf("Test: select_3_nodes... ");

    router_msg_t msgs[3] = {
        { .node_id = 0, .predicted_label = 0, .confidence_q = 400, .margin_q = 350, .seq_id = 0, .timestamp_ms = 0 },
        { .node_id = 1, .predicted_label = 1, .confidence_q = 800, .margin_q = 100, .seq_id = 1, .timestamp_ms = 1 },
        { .node_id = 2, .predicted_label = 2, .confidence_q = 600, .margin_q = 250, .seq_id = 2, .timestamp_ms = 2 }
    };
    router_config_t cfg;
    router_init_default(&cfg);

    /* Node 0 has highest margin (350) >= threshold (307), so it should be selected */
    int result = select_specialist_node(msgs, 3, &cfg);
    assert(result == 0);

    printf("PASSED\n");
}

static void test_deterministic(void)
{
    printf("Test: deterministic... ");

    router_msg_t msgs1[3] = {
        { .node_id = 0, .predicted_label = 0, .confidence_q = 500, .margin_q = 100, .seq_id = 0, .timestamp_ms = 0 },
        { .node_id = 1, .predicted_label = 1, .confidence_q = 800, .margin_q = 400, .seq_id = 1, .timestamp_ms = 1 },
        { .node_id = 2, .predicted_label = 2, .confidence_q = 600, .margin_q = 200, .seq_id = 2, .timestamp_ms = 2 }
    };
    router_msg_t msgs2[3] = {
        { .node_id = 0, .predicted_label = 0, .confidence_q = 500, .margin_q = 100, .seq_id = 0, .timestamp_ms = 0 },
        { .node_id = 1, .predicted_label = 1, .confidence_q = 800, .margin_q = 400, .seq_id = 1, .timestamp_ms = 1 },
        { .node_id = 2, .predicted_label = 2, .confidence_q = 600, .margin_q = 200, .seq_id = 2, .timestamp_ms = 2 }
    };
    router_config_t cfg;
    router_init_default(&cfg);

    /* Same inputs must produce same output */
    int result1 = select_specialist_node(msgs1, 3, &cfg);
    int result2 = select_specialist_node(msgs2, 3, &cfg);
    assert(result1 == result2);
    assert(result1 == 1);  /* Node 1 has margin 400 >= threshold 307 */

    printf("PASSED\n");
}

int main(void)
{
    printf("\n=== Margin Router Smoke Tests ===\n\n");

    test_select_by_margin_above_threshold();
    test_select_fallback_when_margin_below_threshold();
    test_select_3_nodes();
    test_deterministic();

    printf("\n=== All tests passed ===\n");
    return 0;
}
