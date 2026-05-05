import os
import sys
import json
import numpy as np
from pathlib import Path

# Add AutoRole to path
sys.path.insert(0, '/home/appuser/projects/AutoRole')
from swarm_sense.datasets.parsers.pamap2 import parse_pamap2

# TensorFlow/Keras
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import f1_score

print(f"TensorFlow: {tf.__version__}")

# Keras CNN1D_SMALL matching board architecture
def make_cnn1d_small(input_shape=(100, 27), num_classes=12):
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Reshape((100, 27)),  # explicit reshape
        layers.Conv1D(16, kernel_size=9, strides=2, padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling1D(pool_size=2),
        layers.Conv1D(32, kernel_size=9, padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.GlobalAveragePooling1D(),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

# Load PAMAP2
print("Loading PAMAP2...")
data = parse_pamap2(Path('/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset'),
                    window_sec=1.0, stride_sec=0.5)
X = data['X']   # (N, 100, 27)
y = data['y']   # (N,)
subjects = data['subject_id']

print(f"Data: X={X.shape}, y={y.shape}, NaN count: {np.isnan(X).sum()}")

# Subject-disjoint split
train_mask = (subjects >= 101) & (subjects <= 107)
val_mask = (subjects == 108)
test_mask = (subjects == 109)

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
print(f"Train NaN: {np.isnan(X_train).sum()}")

# Handle NaN: fill with channel mean from training set before normalization
# np.nanmean ignores NaN when computing the per-channel mean
chan_mean = np.nanmean(X_train, axis=(0,1), keepdims=True)  # (1,1,27)
chan_std = np.nanstd(X_train, axis=(0,1), keepdims=True) + 1e-6  # (1,1,27)
print(f"Channel mean shape: {chan_mean.shape}, has_nan: {np.isnan(chan_mean).any()}")

# Fill NaN with 0 (then normalize - zeros will become -chan_mean/chan_std)
X_train_filled = np.nan_to_num(X_train, nan=0.0)
X_val_filled = np.nan_to_num(X_val, nan=0.0)
X_test_filled = np.nan_to_num(X_test, nan=0.0)

X_train_norm = (X_train_filled - chan_mean) / chan_std
X_val_norm = (X_val_filled - chan_mean) / chan_std
X_test_norm = (X_test_filled - chan_mean) / chan_std
print(f"After normalization - Train NaN: {np.isnan(X_train_norm).sum()}, Val NaN: {np.isnan(X_val_norm).sum()}")

# Build model
model = make_cnn1d_small()
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Train
print("\nTraining...")
callbacks = [
    keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5),
    keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
]

history = model.fit(
    X_train_norm, y_train,
    validation_data=(X_val_norm, y_val),
    epochs=30,
    batch_size=64,
    callbacks=callbacks,
    verbose=2
)

# Evaluate
val_preds = model.predict(X_val_norm, verbose=0).argmax(axis=1)
val_acc = (val_preds == y_val).mean()
val_f1 = f1_score(y_val, val_preds, average='macro')

test_preds = model.predict(X_test_norm, verbose=0).argmax(axis=1)
test_acc = (test_preds == y_test).mean()
test_f1 = f1_score(y_test, test_preds, average='macro')

print(f"\nVal accuracy: {val_acc:.4f}, macro-F1: {val_f1:.4f}")
print(f"Test accuracy: {test_acc:.4f}, macro-F1: {test_f1:.4f}")

# Save model in .keras format
os.makedirs('/home/appuser/projects/AutoRole/swarm_sense/export/tflite/keras_cnn1d_pamap2', exist_ok=True)
save_path = '/home/appuser/projects/AutoRole/swarm_sense/export/tflite/keras_cnn1d_pamap2/keras_model.keras'
model.save(save_path)
print(f"Model saved to: {save_path}")

# Save metrics
metrics = {
    'epochs': len(history.epoch),
    'val_accuracy': float(val_acc),
    'val_f1_macro': float(val_f1),
    'test_accuracy': float(test_acc),
    'test_f1_macro': float(test_f1),
    'train_samples': int(len(X_train)),
    'val_samples': int(len(X_val)),
    'test_samples': int(len(X_test)),
    'model_params': int(model.count_params()),
}
print(f"Metrics: {metrics}")

with open(os.path.join('/home/appuser/projects/AutoRole/swarm_sense/export/tflite/keras_cnn1d_pamap2', 'metrics.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

print("Training complete!")