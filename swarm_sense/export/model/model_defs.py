"""Random-weight model definitions for TFLite export."""

import numpy as np
import os

# Lazy import to avoid hard dependency when TF not available
_tf = None

def _get_tf():
    global _tf
    if _tf is None:
        try:
            import tensorflow as tf
            _tf = tf
        except ImportError:
            raise RuntimeError(
                "TensorFlow not available. Please activate the .venv-tflite environment:\n"
                "  source .venv-tflite/bin/activate"
            )
    return _tf


def build_dscnn(input_shape=(128, 9), num_classes=8):
    """Depthwise separable CNN — small, ESP32-S3 friendly.

    Architecture:
    - Input: (batch, 128, 9)
    - Reshape → (batch, 128, 9, 1) for 2D conv
    - DepthwiseConv2D (3x3, depth_multiplier=1, same padding) → (batch, 128, 9, 9)
    - BatchNorm → ReLU
    - PointwiseConv2D (1x1, num_classes) → (batch, 128, 9, num_classes)
    - GlobalAveragePooling2D → (batch, num_classes)
    - Softmax

    Parameter count ~14K for input_shape=(128,9), num_classes=8.
    """
    tf = _get_tf()

    model = tf.keras.Sequential([
        # Reshape (batch, 128, 9) → (batch, 128, 9, 1)
        tf.keras.layers.Reshape(target_shape=(*input_shape, 1), input_shape=input_shape),

        # Depthwise conv: separate spatial and channel-wise
        tf.keras.layers.DepthwiseConv2D(
            kernel_size=(3, 3),
            depth_multiplier=1,
            padding='same',
            activation=None
        ),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),

        # Pointwise conv: 1x1 to num_classes channels
        tf.keras.layers.Conv2D(
            filters=num_classes,
            kernel_size=(1, 1),
            padding='valid',
            activation=None
        ),

        # Global average pooling over spatial dims
        tf.keras.layers.GlobalAveragePooling2D(),

        # Softmax for classification
        tf.keras.layers.Softmax()
    ])

    # Build to initialize weights
    model.build(input_shape=(None, *input_shape))
    return model


def build_mlp(input_shape=(128, 9), num_classes=8):
    """2-layer MLP: flatten → Dense(64) → Dense(num_classes).

    Architecture:
    - Flatten (batch, 128, 9) → (batch, 1152)
    - Dense(64, ReLU) → (batch, 64)
    - Dense(num_classes) → (batch, num_classes)

    Parameter count ~74K for input_shape=(128,9), num_classes=8.
    """
    tf = _get_tf()
    flat_dim = np.prod(input_shape).item()

    model = tf.keras.Sequential([
        tf.keras.layers.Flatten(input_shape=input_shape),
        tf.keras.layers.Dense(
            64,
            activation='relu',
            kernel_initializer='random_normal',
            bias_initializer='random_normal'
        ),
        tf.keras.layers.Dense(
            num_classes,
            activation='linear',
            kernel_initializer='random_normal',
            bias_initializer='random_normal'
        )
    ])

    model.build(input_shape=(None, *input_shape))
    return model


def build_cnn1d(input_shape=(128, 9), num_classes=8):
    """1D CNN: Conv1D(16, kernel=7) → Conv1D(32, kernel=5) → GlobalAvgPool → Dense.

    Architecture:
    - Conv1D(16, kernel=7, ReLU, same padding) → (batch, 128, 16)
    - Conv1D(32, kernel=5, ReLU, same padding) → (batch, 128, 32)
    - GlobalAveragePooling1D → (batch, 32)
    - Dense(num_classes) → (batch, num_classes)

    Parameter count ~17K for input_shape=(128,9), num_classes=8.
    """
    tf = _get_tf()

    model = tf.keras.Sequential([
        tf.keras.layers.Conv1D(
            filters=16,
            kernel_size=7,
            padding='same',
            activation='relu',
            kernel_initializer='random_normal',
            bias_initializer='random_normal',
            input_shape=input_shape
        ),
        tf.keras.layers.Conv1D(
            filters=32,
            kernel_size=5,
            padding='same',
            activation='relu',
            kernel_initializer='random_normal',
            bias_initializer='random_normal'
        ),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(
            num_classes,
            activation='linear',
            kernel_initializer='random_normal',
            bias_initializer='random_normal'
        )
    ])

    model.build(input_shape=(None, *input_shape))
    return model


def count_params(model):
    """Return total trainable parameter count."""
    return sum(np.prod(v.shape) for v in model.trainable_weights)


def build_dscnn_v2(input_shape=(128, 9), num_classes=8):
    """Depthwise separable CNN v2 — deeper variant with two DSConv blocks.

    Architecture:
    - Input: (batch, 128, 9)
    - Reshape -> (batch, 128, 9, 1) for 2D conv
    - DWConv2D(3x3) -> BN -> ReLU -> PointConv2D(32, 1x1) -> BN -> ReLU
    - DWConv2D(3x3) -> BN -> ReLU -> PointConv2D(64, 1x1) -> BN -> ReLU
    - GlobalAveragePooling2D -> Dense(num_classes) -> Softmax

    Parameter count ~10-15K for input_shape=(128,9), num_classes=8.
    """
    tf = _get_tf()

    model = tf.keras.Sequential([
        # Reshape (batch, 128, 9) -> (batch, 128, 9, 1)
        tf.keras.layers.Reshape(target_shape=(*input_shape, 1), input_shape=input_shape),

        # Block 1: DWConv -> PointConv (32 channels)
        tf.keras.layers.DepthwiseConv2D(
            kernel_size=(3, 3),
            depth_multiplier=1,
            padding='same',
            activation=None
        ),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),
        tf.keras.layers.Conv2D(
            filters=32,
            kernel_size=(1, 1),
            padding='valid',
            activation=None
        ),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),

        # Block 2: DWConv -> PointConv (64 channels)
        tf.keras.layers.DepthwiseConv2D(
            kernel_size=(3, 3),
            depth_multiplier=1,
            padding='same',
            activation=None
        ),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),
        tf.keras.layers.Conv2D(
            filters=64,
            kernel_size=(1, 1),
            padding='valid',
            activation=None
        ),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),

        # Global average pooling
        tf.keras.layers.GlobalAveragePooling2D(),

        # Classification head
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])

    model.build(input_shape=(None, *input_shape))
    return model


def build_from_config(config_path):
    """Build model from YAML config dict.

    Args:
        config_path: path to YAML file with keys:
            - architecture: 'ds_cnn' | 'ds_cnn_v2' | 'mlp' | 'cnn1d'
            - input_shape: list[int] e.g. [128, 9]
            - num_classes: int

    Returns:
        (model, config_dict)
    """
    import yaml

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    arch = config.get('architecture', '').lower()
    input_shape = tuple(config.get('input_shape', [128, 9]))
    num_classes = config.get('num_classes', 8)

    if arch == 'ds_cnn':
        model = build_dscnn(input_shape=input_shape, num_classes=num_classes)
    elif arch == 'ds_cnn_v2':
        model = build_dscnn_v2(input_shape=input_shape, num_classes=num_classes)
    elif arch == 'mlp':
        model = build_mlp(input_shape=input_shape, num_classes=num_classes)
    elif arch == 'cnn1d':
        model = build_cnn1d(input_shape=input_shape, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown architecture: {arch}")

    return model, config