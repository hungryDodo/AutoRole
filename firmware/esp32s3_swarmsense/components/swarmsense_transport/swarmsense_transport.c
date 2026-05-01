/**
 * @file swarmsense_transport.c
 * @brief Mock transport implementation with ring buffer
 *
 * Used when CONFIG_AUTOROE_TRANSPORT_MOCK is selected.
 */

#include "swarmsense_transport.h"
#include <string.h>

#define RING_SIZE 8

struct swarmsense_transport {
    transport_config_t cfg;
    transport_stats_t stats;
    uint8_t ring[RING_SIZE][16]; /* max 16 bytes per entry */
    size_t ring_len[RING_SIZE];
    int head;
    int tail;
    int count;
};

static struct swarmsense_transport s_transport;

int swarmsense_transport_init(const transport_config_t* cfg, swarmsense_transport_t** out_transport)
{
    if (!cfg || !out_transport) return TRANSPORT_ERR_INVALID_PARAM;
    if (cfg->max_payload_size > 16) return TRANSPORT_ERR_INVALID_PARAM;

    memset(&s_transport, 0, sizeof(s_transport));
    s_transport.cfg = *cfg;
    s_transport.head = 0;
    s_transport.tail = 0;
    s_transport.count = 0;

    *out_transport = &s_transport;
    return TRANSPORT_OK;
}

int swarmsense_transport_send(swarmsense_transport_t* t, const uint8_t* data, size_t len)
{
    if (!t || !data) return TRANSPORT_ERR_INVALID_PARAM;
    if (len > t->cfg.max_payload_size) return TRANSPORT_ERR_INVALID_PARAM;
    if (t->count >= RING_SIZE) return TRANSPORT_ERR_QUEUE_FULL;

    memcpy(t->ring[t->head], data, len);
    t->ring_len[t->head] = len;
    t->head = (t->head + 1) % RING_SIZE;
    t->count++;

    t->stats.sent_count++;
    t->stats.bytes_sent += len;

    return TRANSPORT_OK;
}

int swarmsense_transport_recv(swarmsense_transport_t* t, uint8_t* out, size_t max_len, size_t* out_len)
{
    if (!t || !out || !out_len) return TRANSPORT_ERR_INVALID_PARAM;
    if (t->count <= 0) return TRANSPORT_ERR_QUEUE_EMPTY;

    size_t len = t->ring_len[t->tail];
    if (len > max_len) return TRANSPORT_ERR_INVALID_PARAM;

    memcpy(out, t->ring[t->tail], len);
    *out_len = len;
    t->tail = (t->tail + 1) % RING_SIZE;
    t->count--;

    t->stats.recv_count++;
    t->stats.bytes_recv += len;

    return TRANSPORT_OK;
}

int swarmsense_transport_poll(swarmsense_transport_t* t)
{
    if (!t) return -1;
    return t->count > 0 ? 1 : 0;
}

int swarmsense_transport_get_stats(swarmsense_transport_t* t, transport_stats_t* out_stats)
{
    if (!t || !out_stats) return TRANSPORT_ERR_INVALID_PARAM;
    *out_stats = t->stats;
    return TRANSPORT_OK;
}

void swarmsense_transport_deinit(swarmsense_transport_t* t)
{
    (void)t;
}

void swarmsense_transport_reset_stats(swarmsense_transport_t* t)
{
    if (t) memset(&t->stats, 0, sizeof(t->stats));
}
