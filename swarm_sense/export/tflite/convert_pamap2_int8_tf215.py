#!/usr/bin/env python3
"""Convert CNN1D PAMAP2 to INT8 using TF 2.15.1 (older, stable TF with working INT8+Conv1D)"""
import os, sys, json, numpy as np
from pathlib import Path

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
print(f"TF version: {tf.__version__}")

# Keras CNN1D_SMALL - no explicit Reshape needed since Input already specifies shape
def make_cnn1d_small(input_shape=(100, 27), num_classes=12):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        tf.keras.layers.Conv1D(16, kernel_size=9, strides=2, padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),
        tf.keras.layers.MaxPooling1D(pool_size=2),
        tf.keras.layers.Conv1D(32, kernel_size=9, padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    return model

# Get normalization stats from training data
data_path = Path('/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset')
sys.path.insert(0, '/home/appuser/projects/AutoRole')
from swarm_sense.datasets.parsers.pamap2 import parse_pamap2

print("Loading PAMAP2...")
data = parse_pamap2(data_path, window_sec=1.0, stride_sec=0.5)
X = data['X']
y = data['y']
subjects = data['subject_id']

# Subject-disjoint split
train_mask = (subjects >= 101) & (subjects <= 107)
val_mask = (subjects == 108)
test_mask = (subjects == 109)

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]

print(f"Train: {X_train.shape}, Val: {X_val.shape}")

# Handle NaN: fill with channel mean from training set before normalization
chan_mean = np.nanmean(X_train, axis=(0,1), keepdims=True)
chan_std = np.nanstd(X_train, axis=(0,1), keepdims=True) + 1e-6
X_train_filled = np.nan_to_num(X_train, nan=0.0)
X_val_filled = np.nan_to_num(X_val, nan=0.0)
X_train_norm = (X_train_filled - chan_mean) / chan_std
X_val_norm = (X_val_filled - chan_mean) / chan_std

# Build model
print("\nBuilding model...")
model = make_cnn1d_small()
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Train
print("\nTraining...")
callbacks = [
    tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5),
    tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
]

history = model.fit(
    X_train_norm, y_train,
    validation_data=(X_val_norm, y_val),
    epochs=8,
    batch_size=64,
    callbacks=callbacks,
    verbose=2
)

# CRITICAL: BatchNormalization layers can have stale state after training.
# Ensure the model is in inference mode by running it on some data.
print("\nEnsuring inference mode...")
dummy = np.zeros((1, 100, 27), dtype=np.float32)
model(dummy, training=False)

# Representative dataset for INT8 quantization
def representative_dataset():
    """Yields representative samples from training set.
    IMPORTANT: Yield samples as list wrapping the array to match expected format.
    """
    # Use fixed seed for reproducibility
    np.random.seed(42)
    indices = np.random.choice(len(X_train_norm), size=min(100, len(X_train_norm)), replace=False)
    for idx in indices:
        # Yield as a list containing the array
        yield [np.expand_dims(X_train_norm[idx], axis=0).astype(np.float32)]

# Convert to INT8
print("\nConverting to INT8...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
converter.representative_dataset = representative_dataset

tflite_model = converter.convert()
print(f"INT8 model size: {len(tflite_model)} bytes")

# Save INT8 model
output_dir = Path('/home/appuser/projects/AutoRole/swarm_sense/export/tflite/cnn1d_small_pamap2_int8')
output_dir.mkdir(parents=True, exist_ok=True)
tflite_path = output_dir / 'model.tflite'
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)
print(f"Saved INT8 model to: {tflite_path}")

# Test the model
print("\nTesting INT8 model...")
interpreter = tf.lite.Interpreter(model_content=tflite_model)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print(f"Input: shape={input_details[0]['shape']}, dtype={input_details[0]['dtype']}")
print(f"  quantization: scale={input_details[0]['quantization'][1]}, zero_point={input_details[0]['quantization'][0]}")
print(f"Output: shape={output_details[0]['shape']}, dtype={output_details[0]['dtype']}")
print(f"  quantization: scale={output_details[0]['quantization'][1]}, zero_point={output_details[0]['quantization'][0]}")

# Get quantization parameters
input_scale = input_details[0]['quantization'][1]
input_zero_point = input_details[0]['quantization'][0]
output_scale = output_details[0]['quantization'][1]
output_zero_point = output_details[0]['quantization'][0]

# Test with sample from validation set
sample = X_val_norm[0:1].astype(np.float32)
sample_int8 = np.round(sample / input_scale + input_zero_point).astype(np.int8)

interpreter.set_tensor(input_details[0]['index'], sample_int8)
interpreter.invoke()
output_int8 = interpreter.get_tensor(output_details[0]['index'])
output_float = (output_int8.astype(np.float32) - output_zero_point) * output_scale

print(f"\nSample test:")
print(f"  Input: shape={sample.shape}, range=[{sample.min():.4f}, {sample.max():.4f}]")
print(f"  Output probabilities: {output_float}")
print(f"  Predicted class: {np.argmax(output_float)}")
print(f"  Actual class: {y_val[0]}")

# Save metadata
metadata = {
    'model_name': 'cnn1d_small_pamap2',
    'tf_version': tf.__version__,
    'quantization': 'int8',
    'input_shape': input_details[0]['shape'],
    'input_scale': float(input_scale),
    'input_zero_point': float(input_zero_point),
    'output_scale': float(output_scale),
    'output_zero_point': float(output_zero_point),
    'tflite_size_bytes': len(tflite_model),
    'normalization': {
        'chan_mean': chan_mean.squeeze().astype(float).tolist(),
        'chan_std': chan_std.squeeze().astype(float).tolist()
    },
    'training_epochs': len(history.epoch),
    'val_accuracy': float(history.history['val_accuracy'][-1])
}

metadata_path = output_dir / 'metadata.json'
with open(metadata_path, 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"\nMetadata saved to: {metadata_path}")

print("\n=== INT8 conversion successful! ===")