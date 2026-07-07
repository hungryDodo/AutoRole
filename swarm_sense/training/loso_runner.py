"""LOSO (Leave-One-Subject-Out) evaluation runner."""
import os, sys, argparse, csv, numpy as np
from pathlib import Path
from datetime import datetime

sys.path.insert(0, '/home/appuser/projects/AutoRole')


def run_loso(dataset_config_path, models, epochs, seeds, out_csv, test_subject=108, use_optional=True):
    """Run LOSO evaluation for specified models.

    Args:
        dataset_config_path: Path to YAML config with data_dir, window_size, stride, etc.
        models: List of model names to evaluate
        epochs: Number of training epochs
        seeds: List of random seeds
        out_csv: Output CSV path for results
        test_subject: Subject ID to hold out as test set (default 108)
        use_optional: Whether to use Optional PAMAP2 data (default True)
    """
    import yaml
    import torch
    from swarm_sense.training.train_pamap2 import load_pamap2_real, train_model

    with open(dataset_config_path) as f:
        config = yaml.safe_load(f)

    # Build LOSO folds: leave one subject out as val, rest as train, fixed test_subject
    all_subjects = list(range(101, 110))  # 101-109
    test_subjects = [test_subject]
    loso_folds = []
    for val_subject in all_subjects:
        if val_subject == test_subject:
            continue  # Can't use test subject as val
        train_subjects = [s for s in all_subjects if s != val_subject and s != test_subject]
        loso_folds.append({
            'val_subject': val_subject,
            'train_subjects': train_subjects,
        })

    print(f"[LOSO] {len(loso_folds)} folds (test_subject={test_subject})")

    data_root = Path(config.get("data_dir", "/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset"))
    window_size = config.get("window_size", 100)
    stride = config.get("stride", 50)

    results = []
    for fold_idx, fold in enumerate(loso_folds):
        val_subject = fold['val_subject']
        train_subjects = fold['train_subjects']
        print(f"\n=== LOSO Fold {fold_idx+1}/{len(loso_folds)}: val=subject{val_subject}, train={len(train_subjects)} subjects ===")

        # Load data for this fold
        try:
            X_train, y_train, X_val, y_val, X_test, y_test = load_pamap2_real(
                data_root=data_root,
                window_size=window_size,
                stride=stride,
                train_subjects=train_subjects,
                test_subjects=test_subjects,
                val_subjects=[val_subject],
                use_optional=use_optional,
            )
            print(f"  Data loaded: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
        except Exception as e:
            print(f"  Data loading FAILED: {e}")
            for model_name in models:
                for seed in seeds:
                    results.append({
                        'model': model_name, 'seed': seed, 'fold': fold_idx,
                        'val_subject': val_subject, 'train_subjects': str(train_subjects),
                        'val_f1': 0.0, 'test_f1': 0.0, 'error': f'data_loading: {e}'
                    })
            continue

        for model_name in models:
            for seed in seeds:
                key = f"{model_name}_s{seed}_fold{fold_idx}"
                print(f"  Training {model_name} seed={seed}...")
                try:
                    result = train_model(
                        model_name=model_name,
                        X_train=X_train,
                        y_train=y_train,
                        X_val=X_val,
                        y_val=y_val,
                        X_test=X_test,
                        y_test=y_test,
                        epochs=epochs,
                        device="cpu",
                        seed=seed,
                    )
                    row = {
                        'model': model_name,
                        'seed': seed,
                        'fold': fold_idx,
                        'val_subject': val_subject,
                        'train_subjects': str(train_subjects),
                        'val_f1': result.get('best_val_macro_f1', 0.0),
                        'test_f1': result.get('best_test_macro_f1', 0.0),
                        'num_params': result.get('num_params', 0),
                    }
                    results.append(row)
                    print(f"    {model_name} s{seed} fold{fold_idx}: val_f1={row['val_f1']:.4f} test_f1={row['test_f1']:.4f}")
                except Exception as e:
                    print(f"    FAILED: {e}")
                    results.append({
                        'model': model_name, 'seed': seed, 'fold': fold_idx,
                        'val_subject': val_subject, 'train_subjects': str(train_subjects),
                        'val_f1': 0.0, 'test_f1': 0.0, 'error': str(e)
                    })

    # Compute aggregate stats
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['model','seed','fold','val_subject','train_subjects','val_f1','test_f1','num_params','error' if any('error' in r for r in results) else None])
        writer.writeheader()
        writer.writerows(results)

    # Print summary
    print("\n=== LOSO Summary ===")
    for model in models:
        model_results = [r for r in results if r['model'] == model]
        val_f1s = [r['val_f1'] for r in model_results if r['val_f1'] > 0]
        test_f1s = [r['test_f1'] for r in model_results if r['test_f1'] > 0]
        if val_f1s:
            print(f"{model}: mean_val_f1={np.mean(val_f1s):.4f} +/- {np.std(val_f1s):.4f} (n={len(val_f1s)})")
            print(f"         mean_test_f1={np.mean(test_f1s):.4f} +/- {np.std(test_f1s):.4f}")
        else:
            print(f"{model}: no valid results")

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="LOSO (Leave-One-Subject-Out) evaluation")
    parser.add_argument('--dataset-config', required=True,
                        help='YAML config for data paths')
    parser.add_argument('--models', default='CNN1D_SMALL,dscnn_memsafe_tiny_stride4',
                        help='Comma-separated model names')
    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of training epochs')
    parser.add_argument('--seeds', default='1',
                        help='Comma-separated random seeds')
    parser.add_argument('--out', required=True,
                        help='Output CSV path')
    parser.add_argument('--test-subject', type=int, default=108,
                        help='Subject ID to hold out as test set (default 108)')
    args = parser.parse_args()

    models = args.models.split(',')
    seeds = [int(s) for s in args.seeds.split(',')]

    run_loso(
        dataset_config_path=args.dataset_config,
        models=models,
        epochs=args.epochs,
        seeds=seeds,
        out_csv=args.out,
        test_subject=args.test_subject,
    )