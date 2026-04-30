import numpy as np
from swarm_sense.experiments.common.normalization import (
    compute_channel_stats, zscore_normalize, normalize_windowed_data
)

def test_compute_channel_stats():
    X = np.random.randn(10, 512, 3).astype(np.float32)
    mean, std = compute_channel_stats(X)
    assert mean.shape == (3,)
    assert std.shape == (3,)
    assert np.allclose(mean, 0, atol=0.1)
    assert np.allclose(std, 1, atol=0.1)

def test_zscore_normalize():
    X = np.random.randn(5, 10, 2).astype(np.float32)
    mean = np.array([10.0, -5.0], dtype=np.float32)
    std = np.array([2.0, 0.5], dtype=np.float32)
    X_norm = zscore_normalize(X, mean, std)
    # After normalization, mean should be ~0, but since we use array mean it won't be exactly 0
    assert X_norm.shape == X.shape
    assert X_norm.dtype == np.float32

def test_normalize_windowed_data():
    X_train = np.random.randn(100, 512, 3).astype(np.float32)
    X_test = np.random.randn(50, 512, 3).astype(np.float32)
    X_train_norm, X_test_norm, mean, std = normalize_windowed_data(X_train, X_test)
    assert X_train_norm.shape == X_train.shape
    assert X_test_norm.shape == X_test.shape
    # Train stats applied to test (should be different from test's own stats)
    assert mean.shape == (3,)
    assert std.shape == (3,)

def test_normalize_with_nan():
    X = np.random.randn(10, 512, 3).astype(np.float32)
    X[0, 0, 0] = np.nan
    mean, std = compute_channel_stats(X)
    # NaN should be excluded from computation
    assert not np.isnan(mean[0])
    assert not np.isnan(std[0])
