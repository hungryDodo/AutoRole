#ifndef AUTOROLE_MEMORY_H
#define AUTOROLE_MEMORY_H

#include <stddef.h>

#define ARENA_SIZE_INTERNAL 65536  // 64KB internal SRAM
#define ARENA_SIZE_PSRAM    131072 // 128KB PSRAM

// Memory allocation with heap caps for PSRAM support
void* arena_alloc_internal(size_t bytes);
void* arena_alloc_psram(size_t bytes);
void arena_free(void *ptr);

#endif