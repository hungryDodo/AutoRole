#!/usr/bin/env python
"""Run LOSO pilot (2 folds) to verify pipeline before full run."""
import sys, os, csv, time
sys.path.insert(0, '/home/appuser/projects/AutoRole')

import yaml
import torch
import numpy as np
from pathlib import Path
from swarm_sense.training.train_pamap2 import load_pamap2_real, train_model

# Config
CONFIG_PATH = '/home/appuser/projects/AutoRole/swarm_sense/experiments/configs/phase4_12_pamap2_loso_pilot.yaml'
OUT_CSV = '/home/appuser/projects/AutoRole/docs/planning/phase4_12_workstreams/loso/phase4_12_loso_pilot.csv'
MODELS = ['CNN1D_SMALL', 'dscnn_memsafe_tiny_stride4']
EPOCHS = 10
SEEDS = [1]

with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

data_root = Path(config.get("data_dir", "/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset"))
window_size = config.get("window_size", 100)
stride = config.get("stride", 50)
folds = config.get('loso_folds', [])
test_subjects = [108]  # Fixed test subject

print(f"[LOSO PILOT] data_root={data_root}, folds={len(folds)}, models={MODELS}, epochs={EPOCHS}")

results = []
for fold_idx, fold in enumerate(folds):
    val_subject = fold['val_subject']
    train_subjects = fold['train_subjects']
    print(f"\n=== LOSO Fold {fold_idx+1}/{len(folds)}: val=subject{val_subject}, train={len(train_subjects)} subjects ===")

    t0 = time.time()
    X_train, y_train, X_val, y_val, X_test, y_test = load_pamap2_real(
        data_root=data_root, window_size=window_size, stride=stride,
        train_subjects=train_subjects, test_subjects=test_subjects, val_subjects=[val_subject],
        use_optional=True,
    )
    print(f"  Data loaded in {time.time()-t0:.1f}s: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    for model_name in MODELS:
        for seed in SEEDS:
            print(f"  Training {model_name} seed={seed}...")
            t0 = time.time()
            try:
                result = train_model(
                    model_name=model_name,
                    X_train=X_train, y_train=y_train,
                    X_val=X_val, y_val=y_val,
                    X_test=X_test, y_test=y_test,
                    epochs=EPOCHS, device="cpu", seed=seed,
                )
                elapsed = time.time() - t0
                row = {
                    'model': model_name,
                    'seed': seed,
                    'fold': fold_idx,
                    'val_subject': val_subject,
                    'train_subjects': str(train_subjects),
                    'val_f1': result.get('best_val_macro_f1', 0.0),
                    'test_f1': result.get('best_test_macro_f1', 0.0),
                    'num_params': result.get('num_params', 0),
                    'train_time_sec': round(elapsed, 1),
                }
                results.append(row)
                print(f"    {model_name} s{seed} fold{fold_idx}: val_f1={row['val_f1']:.4f} test_f1={row['test_f1']:.4f} ({elapsed:.1f}s)")
            except Exception as e:
                print(f"    FAILED: {e}")
                results.append({
                    'model': model_name, 'seed': seed, 'fold': fold_idx,
                    'val_subject': val_subject, 'train_subjects': str(train_subjects),
                    'val_f1': 0.0, 'test_f1': 0.0, 'error': str(e)
                })

# Write CSV
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
fieldnames = ['model','seed','fold','val_subject','train_subjects','val_f1','test_f1','num_params','train_time_sec']
with open(OUT_CSV, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(results)

# Print summary
print("\n=== LOSO Pilot Summary ===")
for model in MODELS:
    model_results = [r for r in results if r['model'] == model]
    val_f1s = [r['val_f1'] for r in model_results if r['val_f1'] > 0]
    test_f1s = [r['test_f1'] for r in model_results if r['test_f1'] > 0]
    if val_f1s:
        print(f"{model}: mean_val_f1={np.mean(val_f1s):.4f} +/- {np.std(val_f1s):.4f} (n={len(val_f1s)})")
        print(f"         mean_test_f1={np.mean(test_f1s):.4f} +/- {np.std(test_f1s):.4f}")
    else:
        print(f"{model}: no valid results")

print(f"\nResults written to {OUT_CSV}")