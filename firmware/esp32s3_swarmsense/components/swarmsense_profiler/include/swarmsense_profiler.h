#ifndef SWARMSENSE_PROFILER_H
#define SWARMSENSE_PROFILER_H

#include <stdint.h>

// Phase IDs for profiling
typedef enum {
    PROF_PHASE_SAMPLE,    // Sensor sampling
    PROF_PHASE_INFER,     // Model inference
    PROF_PHASE_ENCODE,    // Metadata encoding
    PROF_PHASE_ROUTE,     // Router selection
    PROF_PHASE_TX,        // Radio transmit
    PROF_PHASE_RX,        // Radio receive / processing
    PROF_PHASE_IDLE,      // Idle / sleep
    PROF_PHASE_COUNT
} prof_phase_t;

// Marker direction
typedef enum {
    PROF_MARK_BEGIN,
    PROF_MARK_END
} prof_mark_t;

// Initialize profiler (call once at startup)
void swarmsense_profiler_init(void);

// Emit a phase marker (GPIO toggle + optional log)
void swarmsense_profiler_mark(prof_phase_t phase, prof_mark_t direction);

// Emit a log-only marker (no GPIO toggle)
void swarmsense_profiler_log(prof_phase_t phase, prof_mark_t direction, int64_t timestamp_us);

// Get current time in microseconds (uses esp_timer)
int64_t swarmsense_profiler_now_us(void);

#endif // SWARMSENSE_PROFILER_H