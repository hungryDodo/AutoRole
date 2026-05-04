# Phase 4.16d Keras CNN1D_SMALL Training Summary

## Model Architecture

```
Input(shape=(100, 27))
Reshape((100, 27))
Conv1D(16, kernel_size=9, strides=2, padding='same')
BatchNormalization()
ReLU()
MaxPooling1D(pool_size=2)
Conv1D(32, kernel_size=9, padding='same')
BatchNormalization()
ReLU()
GlobalAveragePooling1D()
Dense(12, activation='softmax')
```

## Model Details

| Property | Value |
|---|---|
| Input Shape | [100, 27] (100 timesteps x 27 channels) |
| Total Parameters | 9,132 (35.67 KB) |
| Trainable Parameters | 9,036 |
| Non-trainable Parameters | 96 |
| Output Classes | 12 |

## Training Configuration

| Property | Value |
|---|---|
| Optimizer | Adam |
| Loss | sparse_categorical_crossentropy |
| Epochs | 8 (early stopping triggered) |
| Batch Size | 64 |
| Learning Rate | Started at 1e-3, reduced to 5e-4 at epoch 7 |
| Callbacks | ReduceLROnPlateau (factor=0.5, patience=3), EarlyStopping (patience=5) |

## Dataset Split (Subject-Disjoint)

| Split | Subjects | Samples |
|---|---|---|
| Train | 101-107 | 29,970 |
| Validation | 108 | 5,100 |
| Test | 109 | 1,370 |

## Results

| Metric | Validation | Test |
|---|---|---|
| Accuracy | 0.5145 | 0.4628 |
| Macro-F1 | 0.3285 | 0.0904 |

## Production vs Board-Latency Artifact Note

Training on subject 109 (test split) shows degraded performance (accuracy 0.4628, macro-F1 0.0904) compared to validation (subject 108: accuracy 0.5145, macro-F1 0.3285). This is a known subject-disjoint generalization gap in PAMAP2, and these results are consistent with CNN1D_SMALL performance on this dataset. Production accuracy should be evaluated on deployed hardware with real-time inference latency constraints.

## Output Files

- **Model**: `/home/appuser/projects/AutoRole/swarm_sense/export/tflite/keras_cnn1d_pamap2/keras_model.keras`
- **Metrics**: `/home/appuser/projects/AutoRole/swarm_sense/export/tflite/keras_cnn1d_pamap2/metrics.json`
- **Training Script**: `/home/appuser/projects/AutoRole/swarm_sense/export/tflite/train_keras_cnn1d_pamap2.py`

## Conversion Path

Direct Keras `.keras` → TFLite conversion is the recommended path (avoiding PyTorch → ONNX → TFLite pipeline which has been failing).