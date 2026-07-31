#pragma once

#include <stdint.h>

void autorole_dense_q7_rows(const int8_t* input,
                            int row_count,
                            int input_dim,
                            const int8_t* weight,
                            const int8_t* bias,
                            int output_dim,
                            int8_t* output,
                            bool relu);

inline void autorole_dense_q7(const int8_t* input,
                              int input_dim,
                              const int8_t* weight,
                              const int8_t* bias,
                              int output_dim,
                              int8_t* output,
                              bool relu) {
  autorole_dense_q7_rows(
      input, 1, input_dim, weight, bias, output_dim, output, relu);
}

const char* autorole_kernel_name();
int autorole_kernel_scratch_bytes();
