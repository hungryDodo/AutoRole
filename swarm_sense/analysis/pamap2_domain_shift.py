"""PAMAP2 domain shift analysis."""
import os
import sys
import argparse
import numpy as np
from collections import Counter

# Add project to path
sys.path.insert(0, '/home/appuser/projects/AutoRole')

def load_pamap2_windows(data_root, config_path=None):
    """Load PAMAP2 windows from Protocol directory."""
    protocol_dir = os.path.join(data_root, 'PAMAP2', 'PAMAP2_Dataset', 'Protocol')
    subjects = sorted([f for f in os.listdir(protocol_dir)
                      if f.startswith('subject') and f.endswith('.dat')])
    subjects = [s.replace('subject', '').replace('.dat', '') for s in subjects]
    return subjects

def compute_label_distribution(data_root, subject_ids):
    """Compute per-subject label distribution."""
    protocol_dir = os.path.join(data_root, 'PAMAP2', 'PAMAP2_Dataset', 'Protocol')
    distributions = {}
    for sid in subject_ids:
        path = os.path.join(protocol_dir, f'subject{sid}.dat')
        if not os.path.exists(path):
            continue
        labels = []
        with open(path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 3:
                    continue
                try:
                    label = int(float(parts[1]))
                    if label > 0:  # 0 = no activity
                        labels.append(label)
                except:
                    continue
        if labels:
            counter = Counter(labels)
            total = sum(counter.values())
            distributions[sid] = {k: v/total for k, v in counter.items()}
    return distributions

def compute_feature_stats(data_root, subject_ids, max_samples=10000):
    """Compute per-subject feature mean/std."""
    protocol_dir = os.path.join(data_root, 'PAMAP2', 'PAMAP2_Dataset', 'Protocol')
    stats = {}
    for sid in subject_ids:
        path = os.path.join(protocol_dir, f'subject{sid}.dat')
        if not os.path.exists(path):
            continue
        features = []
        with open(path) as f:
            for i, line in enumerate(f):
                if i >= max_samples:
                    break
                parts = line.strip().split()
                if len(parts) < 27:
                    continue
                try:
                    feat = [float(x) for x in parts[3:30]]
                    features.append(feat)
                except:
                    continue
        if features:
            arr = np.array(features)
            stats[sid] = {'mean': arr.mean(axis=0), 'std': arr.std(axis=0)}
    return stats

def compute_class_coverage(distributions, all_classes):
    """Check which subjects have which classes."""
    coverage = {}
    for sid, dist in distributions.items():
        present = set(dist.keys())
        missing = set(all_classes) - present
        coverage[sid] = {'present': sorted(present), 'missing': sorted(missing)}
    return coverage

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', default='/home/appuser/projects/datasets')
    parser.add_argument('--config', default=None)
    parser.add_argument('--out-dir', default='docs/planning/phase4_11_workstreams/domain_shift/')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    subjects = load_pamap2_windows(args.data_root, args.config)
    print(f"Found subjects: {subjects}")

    all_classes = list(range(1, 13))  # Activities 1-12

    # Compute label distributions
    dist = compute_label_distribution(args.data_root, subjects)

    # Compute class coverage
    coverage = compute_class_coverage(dist, all_classes)

    print("\n=== Per-Subject Class Coverage ===")
    for sid in sorted(coverage.keys()):
        c = coverage[sid]
        print(f"Subject {sid}: present={c['present']}, missing={c['missing']}")

    # Compute feature stats
    stats = compute_feature_stats(args.data_root, subjects)

    # Save reports
    with open(os.path.join(args.out_dir, 'class_coverage.csv'), 'w') as f:
        f.write("subject,present_classes,missing_classes\n")
        for sid in sorted(coverage.keys()):
            c = coverage[sid]
            f.write(f"{sid},{c['present']},{c['missing']}\n")

    with open(os.path.join(args.out_dir, 'feature_stats_summary.txt'), 'w') as f:
        for sid in sorted(stats.keys()):
            s = stats[sid]
            f.write(f"Subject {sid}: mean_range=[{s['mean'].min():.3f}, {s['mean'].max():.3f}], std_range=[{s['std'].min():.3f}, {s['std'].max():.3f}]\n")

    print(f"\nOutputs written to {args.out_dir}")

if __name__ == '__main__':
    main()