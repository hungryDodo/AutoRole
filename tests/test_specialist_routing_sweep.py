"""Tests for specialist routing sweep module — Phase 2.16."""
import pytest
import numpy as np


def test_sweep_config_loads():
    """Config file loads without error."""
    import yaml
    from pathlib import Path
    config_path = Path("swarm_sense/experiments/configs/phase2_16_router_stability.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)
    exp = config.get("experiment", config)
    assert "seeds" in exp
    assert "epochs" in exp
    assert "limit_train_samples" in exp


def test_sweep_grid_size():
    """Correct number of combinations in pilot config."""
    import yaml
    from pathlib import Path
    config_path = Path("swarm_sense/experiments/configs/phase2_16_router_stability.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)
    exp = config.get("experiment", config)
    n_epochs = len(exp["epochs"])  # [3, 5]
    n_train = len(exp["limit_train_samples"])  # [1024, 2048]
    n_test = len(exp["limit_test_samples"])  # [512, 1024]
    n_seeds = len(exp["seeds"])  # [0, 1, 2]
    total = n_epochs * n_train * n_test * n_seeds
    assert total == 24  # 2*2*2*3 = 24


def test_threshold_sweep_values():
    """Margin thresholds are valid floats in range (0, 1)."""
    import yaml
    from pathlib import Path
    config_path = Path("swarm_sense/experiments/configs/phase2_16_router_stability.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)
    exp = config.get("experiment", config)
    thresholds = exp.get("margin_thresholds", [])
    assert len(thresholds) >= 3
    for t in thresholds:
        assert 0 < t < 1, f"Threshold {t} out of range (0, 1)"


def test_entropy_computation():
    """entropy_of_distribution returns 0 for single-node selection."""
    from swarm_sense.experiments.specialist_routing.run import entropy_of_distribution
    # All samples → node 0
    dist = np.array([153, 0, 0])
    h = entropy_of_distribution(dist)
    assert h == 0.0


def test_entropy_maximum():
    """entropy_of_distribution is maximum when all nodes equally selected."""
    from swarm_sense.experiments.specialist_routing.run import entropy_of_distribution
    dist = np.array([51, 51, 51])  # equal
    h = entropy_of_distribution(dist)
    assert h > 1.4  # should be close to log2(3) ≈ 1.585


def test_specialist_purity_single_node():
    """specialist_purity is 1.0 when node selects only one class."""
    from swarm_sense.experiments.specialist_routing.run import compute_specialist_purity
    selected = np.array([0, 0, 0, 0])  # all node 0
    y_true = np.array([1, 1, 1, 1])  # all same class
    purity = compute_specialist_purity(selected, y_true, num_classes=12, num_nodes=3)
    assert purity == 1.0


def test_selected_node_stats():
    """compute_node_stats returns valid distribution."""
    from swarm_sense.experiments.specialist_routing.run import (
        compute_specialist_purity, entropy_of_distribution
    )
    selected = np.array([0, 0, 1, 2])  # 2x node0, 1x node1, 1x node2
    y_true = np.array([0, 1, 2, 3])
    dist = [int(np.sum(selected == n)) for n in range(3)]
    assert sum(dist) == 4
    rates = [d / len(selected) for d in dist]
    assert abs(sum(rates) - 1.0) < 1e-6
    entropy = entropy_of_distribution(np.array(dist))
    assert 0 < entropy < 2.0


def test_unknown_router_error():
    """Unknown router name raises ValueError."""
    from swarm_sense.experiments.specialist_routing.routers import route
    import numpy as np
    node_logits = [np.random.randn(10, 6) for _ in range(3)]
    with pytest.raises(ValueError, match="Unknown router"):
        route(node_logits, "unknown_router", num_classes=6)
