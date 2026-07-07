# Phase 4.16f: Conv2D-Equivalent INT8 Route Investigation

## Route Investigated

Route 1: Reshape Conv1D [1,100,27] input to 4D [1,100,27,1] and use Conv2D with kernel_size=(9,1) to mimic Conv1D behavior, enabling INT8 quantization.

## What Was Tested

Created `swarm_sense/export/tflite/test_conv2d_equivalent_int8.py` which:
1. Loads PAMAP2 data via `parse_pamap2()` with window_sec=1.0, stride_sec=0.5 (100 timestep windows, 27 channels)
2. Normalizes using channel-wise mean/std computed from training subjects (101-107)
3. Builds a Keras Sequential model:
   - Input: (100, 27) -- 3D Conv1D-style shape
   - Reshape: (100, 27, 1) -- converts to 4D for Conv2D
   - Conv2D(16, kernel_size=(9,1), strides=(2,1), padding='same') -- mimics Conv1D(16, k=9, s=2)
   - BatchNormalization
   - ReLU
   - MaxPooling2D(pool_size=(2,1)) -- mimics MaxPool1D
   - Conv2D(32, kernel_size=(9,1), padding='same')
   - BatchNormalization
   - ReLU
   - GlobalAveragePooling2D
   - Dense(12, activation='softmax')
4. Converts to INT8 TFLite using `tf.lite.Optimize.DEFAULT` + `TFLITE_BUILTINS_INT8`
5. Sets `inference_input_type` and `inference_output_type` to tf.int8
6. Provides a representative dataset of 100 normalized windows reshaped to (1,100,27,1)

## Result: SUCCESS

The Conv2D-equivalent INT8 route works correctly.

### Conversion Output
- INT8 TFLite model size: **10,864 bytes**
- Input shape: [1, 100, 27], dtype: int8
- Output shape: [1, 12], dtype: int8
- Model was successfully allocated and invoked with a dummy zero input

### Key Details
- Model was converted using `.venv-tflite/bin/python` (TensorFlow 2.21.0 environment)
- The reshape from 3D (100,27) to 4D (100,27,1) is folded into the model graph during conversion
- XNNPACK delegate was used for CPU inference
- The dummy invoke returned valid output (shape 1x12, sum=-1279)

## Validation

Test script ran successfully:
```
INT8 TFLite size: 10864 bytes
Input shape: [  1 100  27], dtype: <class 'numpy.int8'>
Output shape: [ 1 12], dtype: <class 'numpy.int8'>
Dummy invoke: shape=(1, 12), sum=-1279.0000
INT8+Conv2D route SUCCESS
```

## Conclusion

**Route 1 is viable.** The Conv2D[k,1] reshape approach successfully bypasses the Conv1D lowering failure in TF 2.21.0's INT8 quantization pipeline. The 4D reshape is handled internally by TFLite, meaning the deployed model accepts 3D input (1,100,27) just like the original Conv1D model would have, but the quantized ops are all Conv2D which are fully supported for INT8.

## Artifacts

| Artifact | Path |
|----------|------|
| Test script | `swarm_sense/export/tflite/test_conv2d_equivalent_int8.py` |
| INT8 TFLite model | Generated in-memory during test run (10,864 bytes) |
| Keras model weights | Not saved (untrained test model) |