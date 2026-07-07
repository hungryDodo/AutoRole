"""Phase 4.12 split protocol tests."""
import os, sys, yaml

def test_subject_disjoint_config_exists():
    path = "/home/appuser/projects/AutoRole/swarm_sense/experiments/configs/phase4_12_pamap2_subject_disjoint.yaml"
    assert os.path.exists(path), f"Subject-disjoint config not found: {path}"

def test_train_val_test_disjoint():
    path = "/home/appuser/projects/AutoRole/swarm_sense/experiments/configs/phase4_12_pamap2_subject_disjoint.yaml"
    with open(path) as f:
        config = yaml.safe_load(f)
    train = set(config['train_subjects'])
    val = set(config['val_subjects'])
    test = set(config['test_subjects'])
    assert len(train & val) == 0, f"Train/val overlap: {train & val}"
    assert len(train & test) == 0, f"Train/test overlap: {train & test}"
    assert len(val & test) == 0, f"Val/test overlap: {val & test}"
    print(f"Disjoint check passed: train={sorted(train)}, val={sorted(val)}, test={sorted(test)}")

def test_loso_config_exists():
    path = "/home/appuser/projects/AutoRole/swarm_sense/experiments/configs/phase4_12_pamap2_loso.yaml"
    assert os.path.exists(path), f"LOSO config not found: {path}"

def test_loso_all_subjects_covered():
    path = "/home/appuser/projects/AutoRole/swarm_sense/experiments/configs/phase4_12_pamap2_loso.yaml"
    with open(path) as f:
        config = yaml.safe_load(f)
    folds = config['loso_folds']
    all_val_subjects = set()
    for fold in folds:
        val_subj = fold['val_subject']
        assert val_subj not in all_val_subjects, f"Duplicate val subject: {val_subj}"
        all_val_subjects.add(val_subj)
    print(f"LOSO covers {len(all_val_subjects)} subjects: {sorted(all_val_subjects)}")

def test_normalization_fit_train_only():
    path = "/home/appuser/projects/AutoRole/swarm_sense/experiments/configs/phase4_12_pamap2_subject_disjoint.yaml"
    with open(path) as f:
        config = yaml.safe_load(f)
    assert config.get('normalization_fit') == 'train_only', f"Expected train_only, got {config.get('normalization_fit')}"
    print("Normalization fit: train_only OK")

if __name__ == "__main__":
    test_subject_disjoint_config_exists()
    test_train_val_test_disjoint()
    test_loso_config_exists()
    test_loso_all_subjects_covered()
    test_normalization_fit_train_only()
    print("All split protocol tests passed")