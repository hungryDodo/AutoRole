"""Phase 4.12 LOSO runner tests."""
import os, sys
sys.path.insert(0, '/home/appuser/projects/AutoRole')


def test_loso_runner_imports():
    from swarm_sense.training.loso_runner import run_loso
    print("LOSO runner imports OK")


def test_loso_config_exists():
    assert os.path.exists("/home/appuser/projects/AutoRole/swarm_sense/experiments/configs/phase4_12_pamap2_loso_pilot.yaml")


def test_loso_config_has_folds():
    import yaml
    with open("/home/appuser/projects/AutoRole/swarm_sense/experiments/configs/phase4_12_pamap2_loso_pilot.yaml") as f:
        config = yaml.safe_load(f)
    folds = config.get('loso_folds', [])
    assert len(folds) >= 2, f"Expected >= 2 folds, got {len(folds)}"
    print(f"LOSO config has {len(folds)} folds")


def test_data_loading_single_fold():
    """Verify data loading works for a single LOSO fold."""
    import yaml
    from pathlib import Path
    from swarm_sense.training.train_pamap2 import load_pamap2_real

    config_path = "/home/appuser/projects/AutoRole/swarm_sense/experiments/configs/phase4_12_pamap2_loso_pilot.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    fold = config['loso_folds'][0]
    data_root = Path(config.get("data_dir"))

    X_train, y_train, X_val, y_val, X_test, y_test = load_pamap2_real(
        data_root=data_root,
        window_size=config.get("window_size", 100),
        stride=config.get("stride", 50),
        train_subjects=fold['train_subjects'],
        test_subjects=[108],
        val_subjects=[fold['val_subject']],
        use_optional=True,
    )
    assert len(X_train) > 0, "Training set is empty"
    assert len(X_val) > 0, "Validation set is empty"
    assert len(X_test) > 0, "Test set is empty"
    print(f"Data loading OK: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")


if __name__ == "__main__":
    test_loso_runner_imports()
    test_loso_config_exists()
    test_loso_config_has_folds()
    test_data_loading_single_fold()
    print("All LOSO tests passed")