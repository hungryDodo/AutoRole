#ifndef SWARMSENSE_FLASH_REPLAY_H
#define SWARMSENSE_FLASH_REPLAY_H

#include <stdint.h>

// Flash replay configuration
#define FLASH_REPLAY_WINDOW_SIZE 2700  // 1 * 100 * 27

// Get the embedded replay sample window
const float* swarmsense_flash_replay_get_sample(void);

// Get sample window dimensions
void swarmsense_flash_replay_get_shape(int* batches, int* timesteps, int* channels);

#endif // SWARMSENSE_FLASH_REPLAY_H