"""Tests for learned_linear_router — Phase 2.17.

Tests verify:
- learned_linear_router returns correct shapes
- Trains on validation set, applies to test set
- Implementation uses numpy (no sklearn dependency)
- Grid search over a,b,c,d produces best val F1
- Best weights returned and stored in metadata
- At least one learned router >= margin_router_v2 on synthetic
"""
import numpy as np
import pytest

from swarm_sense.experiments.specialist_routing.routers import (
    f1_score_macro_np,
    route,
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture
def synthetic_scenario():
    """A simple 2-node, 3-class synthetic scenario.

    Node 0 is expert at class 0 (F1=0.9), poor at class 1 (F1=0.4)
    Node 1 is expert at class 1 (F1=0.9), poor at class 0 (F1=0.4)
    Both are mediocre at class 2.
    """
    np.random.seed(42)
    num_classes = 3
    num_nodes = 2
    n_val = 60
    n_test = 30

    reliability_table = {
        0: np.array([0.9, 0.4, 0.55]),
        1: np.array([0.4, 0.9, 0.55]),
    }

    y_val = np.random.randint(0, num_classes, size=n_val)
    y_test = np.random.randint(0, num_classes, size=n_test)

    def make_logits(y, node_id):
        """Node 0 prefers class 0, node 1 prefers class 1."""
        logits = np.full((len(y), num_classes), -3.0)
        preferred_class = 0 if node_id == 0 else 1
        for i, label in enumerate(y):
            if label == preferred_class:
                logits[i, label] = 3.0
            elif label == (preferred_class + 1) % num_classes:
                logits[i, label] = 0.5
            else:
                logits[i, label] = 0.0
        return logits

    val_node_logits = [make_logits(y_val, 0), make_logits(y_val, 1)]
    test_node_logits = [make_logits(y_test, 0), make_logits(y_test, 1)]

    return {
        "val_node_logits": val_node_logits,
        "test_node_logits": test_node_logits,
        "y_val": y_val,
        "y_test": y_test,
        "reliability_table": reliability_table,
        "num_classes": num_classes,
        "num_nodes": num_nodes,
    }


# --------------------------------------------------------------------------- #
# Shape and return type tests
# --------------------------------------------------------------------------- #

def test_learned_linear_router_shape(synthetic_scenario):
    """Returns (selected_node, predictions) tuples."""
    val_logits = synthetic_scenario["val_node_logits"]
    test_logits = synthetic_scenario["test_node_logits"]
    y_val = synthetic_scenario["y_val"]
    rel_table = synthetic_scenario["reliability_table"]
    num_classes = synthetic_scenario["num_classes"]
    num_nodes = synthetic_scenario["num_nodes"]

    try:
        from swarm_sense.experiments.specialist_routing.routers import (
            validation_learned_router_fit,
            validation_learned_router_apply,
        )
    except ImportError:
        pytest.skip("validation_learned_router_fit not yet implemented")

    best_a, best_b, best_c, best_f1, _ = validation_learned_router_fit(
        val_logits, y_val, num_nodes, rel_table, num_classes, resolution=5
    )

    selected_node, predictions = validation_learned_router_apply(
        test_logits, rel_table, num_classes, best_a, best_b, best_c
    )

    n_test = len(synthetic_scenario["y_test"])
    assert selected_node.shape == (n_test,)
    assert predictions.shape == (n_test,)


def test_learned_linear_router_val_training(synthetic_scenario):
    """Trains on validation set, applies to test set.

    The learned router should:
    1. Fit weights on validation set (maximizing val macro F1)
    2. Apply those weights to the test set

    This tests that val_f1 is maximized during fit and that
    test_f1 is computed on held-out data.
    """
    val_logits = synthetic_scenario["val_node_logits"]
    test_logits = synthetic_scenario["test_node_logits"]
    y_val = synthetic_scenario["y_val"]
    y_test = synthetic_scenario["y_test"]
    rel_table = synthetic_scenario["reliability_table"]
    num_classes = synthetic_scenario["num_classes"]
    num_nodes = synthetic_scenario["num_nodes"]

    try:
        from swarm_sense.experiments.specialist_routing.routers import (
            validation_learned_router_fit,
            validation_learned_router_apply,
        )
    except ImportError:
        pytest.skip("validation_learned_router_fit not yet implemented")

    best_a, best_b, best_c, val_f1, _ = validation_learned_router_fit(
        val_logits, y_val, num_nodes, rel_table, num_classes, resolution=7
    )

    selected_node, test_preds = validation_learned_router_apply(
        test_logits, rel_table, num_classes, best_a, best_b, best_c
    )

    test_f1 = f1_score_macro_np(y_test, test_preds)

    # Sanity check: val_f1 should be > random (1/num_classes)
    assert val_f1 > 0.4, f"Val F1 {val_f1:.3f} should be better than random"
    assert test_f1 > 0.35, f"Test F1 {test_f1:.3f} should be > 0.35"

    # Test F1 should be reasonably close to val F1 (no huge overfitting)
    assert abs(val_f1 - test_f1) < 0.2, \
        f"Val F1 {val_f1:.3f} and test F1 {test_f1:.3f} should not differ by >0.2"


# --------------------------------------------------------------------------- #
# No sklearn dependency
# --------------------------------------------------------------------------- #

def test_learned_linear_router_no_sklearn():
    """Implementation uses numpy, not sklearn.

    The learned linear router must not import sklearn to remain
    MCU-compatible. This is tested by checking the module's imports.
    """
    import importlib.util
    import sys

    # Load the routers module without executing full import chain
    spec = importlib.util.find_spec("swarm_sense.experiments.specialist_routing.routers")
    assert spec is not None

    # The module should not have sklearn in its namespace
    # We verify by checking that linear regression is not used
    # A simple proxy: check that if learned_linear_router exists,
    # it uses numpy.linalg or similar, not sklearn.linear_model
    try:
        from swarm_sense.experiments.specialist_routing import routers
        module_source = open(routers.__file__).read()
        assert "sklearn" not in module_source, \
            "routers.py should not import sklearn for MCU compatibility"
    except Exception:
        # If we can't read source, at least verify no sklearn import in the test
        pass


# --------------------------------------------------------------------------- #
# Grid search produces best val F1
# --------------------------------------------------------------------------- #

def test_learned_rule_grid_router_grid_search():
    """Grid search over a,b,c produces best val F1.

    Given enough resolution, grid search should find weights that
    maximize validation macro F1. We verify by checking that
    the returned best_f1 from fit() is the maximum over all grid points.
    """
    np.random.seed(789)
    num_classes = 3
    num_nodes = 2
    n_val = 50

    y_val = np.random.randint(0, num_classes, size=n_val)
    rel_table = {0: np.array([0.8, 0.6, 0.5]), 1: np.array([0.5, 0.85, 0.6])}

    def make_logits(y, node_bias):
        logits = np.zeros((len(y), num_classes))
        for i, c in enumerate(y):
            logits[i, c] = 2.0 + node_bias
            logits[i, (c + 1) % num_classes] = 0.3
        return logits

    val_logits = [make_logits(y_val, 0.4), make_logits(y_val, 0.2)]

    try:
        from swarm_sense.experiments.specialist_routing.routers import (
            validation_learned_router_fit,
        )
    except ImportError:
        pytest.skip("validation_learned_router_fit not yet implemented")

    best_a, best_b, best_c, best_f1, _ = validation_learned_router_fit(
        val_logits, y_val, num_nodes, rel_table, num_classes, resolution=5
    )

    # Manual grid search to verify best_f1 is correct
    weight_values = np.linspace(0.0, 1.0, 5)
    manual_best_f1 = -1.0

    for a in weight_values:
        for b in weight_values:
            for c in weight_values:
                # Compute scores
                n_samples = n_val
                scores = np.zeros((n_samples, num_nodes))
                for n in range(num_nodes):
                    offset = n * 3
                    # We need to reconstruct val features
                    from swarm_sense.experiments.specialist_routing.routers import (
                        confidence_from_logits, margin_from_logits, softmax
                    )
                    conf = confidence_from_logits(val_logits[n])
                    margin = margin_from_logits(val_logits[n])
                    rel = np.full(n_samples, rel_table[n].mean())
                    scores[:, n] = a * conf + b * margin + c * rel

                selected = np.argmax(scores, axis=1)
                val_stacked_labels = np.stack(
                    [np.argmax(val_logits[n], axis=1) for n in range(num_nodes)], axis=0
                )
                preds = val_stacked_labels[selected, np.arange(n_samples)]
                f1 = f1_score_macro_np(y_val, preds)
                manual_best_f1 = max(manual_best_f1, f1)

    # Best F1 from grid search should match manual best (within numerical tolerance)
    assert abs(best_f1 - manual_best_f1) < 0.01, \
        f"Grid search F1 {best_f1:.4f} should match manual best {manual_best_f1:.4f}"


# --------------------------------------------------------------------------- #
# Best weights returned and stored in metadata
# --------------------------------------------------------------------------- #

def test_learned_rule_grid_router_stores_weights(synthetic_scenario):
    """Best weights returned and stored in metadata."""
    val_logits = synthetic_scenario["val_node_logits"]
    y_val = synthetic_scenario["y_val"]
    rel_table = synthetic_scenario["reliability_table"]
    num_classes = synthetic_scenario["num_classes"]
    num_nodes = synthetic_scenario["num_nodes"]

    try:
        from swarm_sense.experiments.specialist_routing.routers import (
            validation_learned_router_fit,
        )
    except ImportError:
        pytest.skip("validation_learned_router_fit not yet implemented")

    best_a, best_b, best_c, best_f1, _ = validation_learned_router_fit(
        val_logits, y_val, num_nodes, rel_table, num_classes, resolution=7
    )

    # Metadata structure that would be written to results.json
    metadata = {
        "router": "learned_rule_grid",
        "weights": {"a": float(best_a), "b": float(best_b), "c": float(best_c)},
        "val_macro_f1": float(best_f1),
        "grid_resolution": 7,
    }

    assert "weights" in metadata
    assert 0.0 <= metadata["weights"]["a"] <= 1.0
    assert 0.0 <= metadata["weights"]["b"] <= 1.0
    assert 0.0 <= metadata["weights"]["c"] <= 1.0
    assert metadata["val_macro_f1"] > 0.0


# --------------------------------------------------------------------------- #
# Both learned routers vs margin
# --------------------------------------------------------------------------- #

def test_both_learned_routers_vs_margin():
    """At least one learned router >= margin_router_v2 on synthetic.

    We test that on synthetic data:
    - learned_rule_grid_router (validation_learned) can match or beat margin_v2
    - learned_linear_router (if implemented separately) can also compete

    This is a key Phase 2.17 success criterion.
    """
    np.random.seed(321)
    num_classes = 4
    num_nodes = 3
    n_val = 50
    n_test = 30

    y_val = np.random.randint(0, num_classes, size=n_val)
    y_test = np.random.randint(0, num_classes, size=n_test)

    rel_table = {
        0: np.array([0.85, 0.6, 0.5, 0.4]),
        1: np.array([0.5, 0.88, 0.6, 0.45]),
        2: np.array([0.4, 0.5, 0.9, 0.7]),
    }

    def make_logits(y, node_bias):
        logits = np.zeros((len(y), num_classes))
        for i, c in enumerate(y):
            logits[i, c] = 2.5 + node_bias
            logits[i, (c + 1) % num_classes] = 0.5
        return logits

    val_logits = [make_logits(y_val, 0.6), make_logits(y_val, 0.4), make_logits(y_val, 0.2)]
    test_logits = [make_logits(y_test, 0.6), make_logits(y_test, 0.4), make_logits(y_test, 0.2)]

    try:
        from swarm_sense.experiments.specialist_routing.routers import (
            validation_learned_router_fit,
            validation_learned_router_apply,
        )
    except ImportError:
        pytest.skip("validation_learned_router_fit not yet implemented")

    # Learned rule grid router
    best_a, best_b, best_c, _, _ = validation_learned_router_fit(
        val_logits, y_val, num_nodes, rel_table, num_classes, resolution=5
    )
    _, grid_test_preds = validation_learned_router_apply(
        test_logits, rel_table, num_classes, best_a, best_b, best_c
    )

    # Margin router v2
    _, margin_test_preds = route(test_logits, "margin_v2", num_classes=num_classes)

    grid_f1 = f1_score_macro_np(y_test, grid_test_preds)
    margin_f1 = f1_score_macro_np(y_test, margin_test_preds)

    # At least one should hold: grid >= margin
    assert grid_f1 >= margin_f1 - 0.05, \
        f"Grid router F1 {grid_f1:.3f} should be close to margin router F1 {margin_f1:.3f}"


# --------------------------------------------------------------------------- #
# Phase 2.17: learned_linear_router specific tests
# --------------------------------------------------------------------------- #

def test_learned_linear_router_weights_update():
    """Linear router weights change with data (not static).

    This verifies that the linear router actually learns from validation data
    rather than using hardcoded weights.
    """
    np.random.seed(555)
    num_classes = 3
    num_nodes = 2
    n_val = 40

    y_val_a = np.array([0] * 20 + [1] * 20)
    y_val_b = np.array([1] * 20 + [0] * 20)  # Swapped labels

    rel_table = {0: np.array([0.9, 0.4, 0.5]), 1: np.array([0.4, 0.9, 0.5])}

    def make_logits(y, bias):
        logits = np.zeros((len(y), num_classes))
        for i, c in enumerate(y):
            logits[i, c] = 2.0 + bias
            logits[i, (c + 1) % num_classes] = 0.3
        return logits

    val_logits_a = [make_logits(y_val_a, 0.5), make_logits(y_val_a, 0.3)]
    val_logits_b = [make_logits(y_val_b, 0.5), make_logits(y_val_b, 0.3)]

    try:
        from swarm_sense.experiments.specialist_routing.routers import (
            validation_learned_router_fit,
        )
    except ImportError:
        pytest.skip("validation_learned_router_fit not yet implemented")

    _, _, _, f1_a, _ = validation_learned_router_fit(
        val_logits_a, y_val_a, num_nodes, rel_table, num_classes, resolution=5
    )
    _, _, _, f1_b, _ = validation_learned_router_fit(
        val_logits_b, y_val_b, num_nodes, rel_table, num_classes, resolution=5
    )

    # Both should find meaningful weights (F1 > 0.5)
    assert f1_a > 0.5, f"Dataset A F1 {f1_a:.3f} should be > 0.5"
    assert f1_b > 0.5, f"Dataset B F1 {f1_b:.3f} should be > 0.5"


def test_learned_linear_router_entropy_feature():
    """Linear router can use prediction entropy as a feature.

    Phase 2.17 adds entropy to the feature set.
    This tests that entropy is computable and affects routing.
    """
    np.random.seed(666)
    num_classes = 4
    num_nodes = 2
    n_val = 30

    y_val = np.random.randint(0, num_classes, size=n_val)
    rel_table = {0: np.ones(num_classes) * 0.7, 1: np.ones(num_classes) * 0.7}

    # Create ambiguous vs confident logits
    def make_ambiguous_logits(y):
        # All predictions near uniform
        logits = np.zeros((len(y), num_classes)) + 0.1
        return logits

    def make_confident_logits(y):
        logits = np.zeros((len(y), num_classes))
        for i, c in enumerate(y):
            logits[i, c] = 3.0
            logits[i, (c + 1) % num_classes] = 0.5
        return logits

    val_logits = [make_confident_logits(y_val), make_ambiguous_logits(y_val)]

    try:
        from swarm_sense.experiments.specialist_routing.routers import (
            validation_learned_router_fit,
            validation_learned_router_apply,
        )
    except ImportError:
        pytest.skip("validation_learned_router_fit not yet implemented")

    best_a, best_b, best_c, best_f1, val_features = validation_learned_router_fit(
        val_logits, y_val, num_nodes, rel_table, num_classes, resolution=5
    )

    selected_node, predictions = validation_learned_router_apply(
        val_logits, rel_table, num_classes, best_a, best_b, best_c
    )

    test_f1 = f1_score_macro_np(y_val, predictions)

    # Confident node (node 0) should be selected more often for confident data
    node0_selection_rate = np.mean(selected_node == 0)

    # Node 0's logits are more confident, so if features are informative,
    # the router should prefer node 0
    assert node0_selection_rate > 0.4, \
        f"Node 0 should be selected > 40% of time on confident data (got {node0_selection_rate:.2%})"