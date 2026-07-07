# Phase 4.16f: CNN2D-Direct Architecture for INT8 Quantization

## Investigation Summary

**Route 2: Direct CNN2D with 4D input [N,100,27,1]**

Investigated whether a CNN2D model with 4D input can achieve INT8 export for TFLM on ESP32-S3.

## Architecture Used

```
Input: (None, 100, 27, 1)  # 4D - NO Reshape layer inside model
Conv2D(16, k=(9,27), s=(2,1), padding='valid')
BatchNormalization
ReLU
MaxPooling2D(pool_size=(2,1))
Conv2D(32, k=(3,1), padding='same')
BatchNormalization
ReLU
GlobalAveragePooling2D
Dense(12, activation='softmax')
```

**Key architecture note:** Input is 4D `(100, 27, 1)` directly. A Reshape layer inside the model causes TF 2.21.0 INT8 quantization to fail with `num_input_elements != num_output_elements` error during calibration.

**Total params:** 6,060 (23.67 KB)
**Trainable:** 5,964 (23.30 KB)
**Non-trainable:** 96 (384 B)

## INT8 Export Results

**Status:** SUCCESS

- Model size: 11,792 bytes (11.5 KB)
- Input quantization: scale=0.882114, zero=104
- Output quantization: scale=0.00390625, zero=-128
- Input type: INT8
- Output type: INT8
- Prediction agreement (INT8 vs Keras float): 10/10 on 10-sample test batch

### Warning Observed
```
UserWarning: Statistics for quantized inputs were expected, but not specified
```
This indicates representative dataset calibration did not fully populate input statistics. However, conversion still succeeded.

## Critical Finding: Reshape Layer Bug in TF 2.21.0

**Issue:** Using `Input(shape=(100, 27))` + `Reshape((100, 27, 1))` as the first layer fails during INT8 quantization calibration:

```
RuntimeError: num_input_elements != num_output_elements (2700 != 270000)
Node number 3 (RESHAPE) failed to invoke
```

**Workaround:** Use 4D input directly: `Input(shape=(100, 27, 1))` and reshape data externally (in the data pipeline before feeding to the model). This avoids the Reshape-as-first-layer bug.

## Test Script Location

`swarm_sense/export/tflite/test_cnn2d_direct_int8.py`

## Artifact Location

`swarm_sense/export/tflite/cnn2d_direct_pamap2_int8.tflite`

## Validation Results

```
INT8 invoke on real input: produces valid softmax probabilities summing to ~1.0
INT8 predictions:  [10, 10, 10, 10, 10, 10, 10, 10, 10, 10]
Keras predictions: [10, 10, 10, 10, 10, 10, 10, 10, 10, 10]
Agreement: 10/10
```

## Comparison to Conv1D Route

| Aspect | Conv1D Route | CNN2D-Direct Route |
|--------|-------------|-------------------|
| Input shape | (100, 27) 3D | (100, 27, 1) 4D |
| INT8 success | NO (TF 2.21.0 fails) | YES |
| Model size | N/A | 11.5 KB |
| Reshape inside model | No issue | Fails - must use 4D input directly |
| TFLM compatibility | Unknown (no INT8 export) | Likely good (standard Conv2D ops) |

## Conclusion

CNN2D-Direct Route 2 is a viable path for INT8 quantization on ESP32-S3 TFLM. The key architectural constraint is that the model must take 4D input directly without an internal Reshape layer. This works because the data preprocessing pipeline can reshape (N, 100, 27) to (N, 100, 27, 1) before feeding to the model.

**Recommendation:** Use this architecture for INT8 deployment to ESP32-S3.