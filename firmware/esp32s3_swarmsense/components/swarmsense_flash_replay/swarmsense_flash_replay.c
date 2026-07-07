#include "swarmsense_flash_replay.h"
#include "sample_windows.h"

const float* swarmsense_flash_replay_get_sample(void) {
    return &s_replay_sample_window[0][0][0];
}

void swarmsense_flash_replay_get_shape(int* batches, int* timesteps, int* channels) {
    if (batches) *batches = 1;
    if (timesteps) *timesteps = 100;
    if (channels) *channels = 27;
}