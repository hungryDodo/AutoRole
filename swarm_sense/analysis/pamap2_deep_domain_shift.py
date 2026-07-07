"""PAMAP2 deep domain shift analysis for Phase 4.12."""
import os
import sys
import argparse
import numpy as np
from collections import Counter
from scipy.stats import entropy
import json

# Add project to path
sys.path.insert(0, '/home/appuser/projects/AutoRole')

# PAMAP2 activity labels (1-24, excluding 0=no activity)
PAMAP2_LABELS = {
    1: 'lying', 2: 'sitting', 3: 'standing', 4: 'walking',
    5: 'running', 6: 'cycling', 7: 'Nordic_walk', 8: 'ascend_stairs',
    9: 'descend_stairs', 10: 'rope_skipping', 11: 'crouching', 12: 'ironing',
    13: 'vacuuming', 14: 'jump_rope', 15: 'playing_drums', 16: 'standing_mp',
    17: 'car_ride', 18: 'watching_TV', 19: 'computer_work', 20: 'plate_walking',
    21: 'tea_cup_walking', 22: 'looking_out_windows', 23: 'shouting', 24: 'descending'
}

def jensen_shannon_divergence(p, q, epsilon=1e-10):
    """Compute Jensen-Shannon divergence between two distributions."""
    p = np.array(p, dtype=np.float64)
    q = np.array(q, dtype=np.float64)
    # Ensure proper probability distributions
    p = p + epsilon
    q = q + epsilon
    p = p / p.sum()
    q = q / q.sum()
    # JS divergence
    m = 0.5 * (p + q)
    js = 0.5 * entropy(p, m) + 0.5 * entropy(q, m)
    return np.sqrt(js)  # Return sqrt(JS) for 0-1 range

def load_subject_data(data_root, subject_id):
    """Load raw data for a subject, returning (labels, features, nan_mask)."""
    protocol_dir = os.path.join(data_root, 'PAMAP2', 'PAMAP2_Dataset', 'Protocol')
    path = os.path.join(protocol_dir, f'subject{subject_id}.dat')

    labels = []
    features = []
    nan_counts = []

    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 54:  # Expected: timestamp, activity, heartrate + 52 sensor vals
                continue
            try:
                label = int(float(parts[2]))  # Activity ID at index 2
                if label == 0:  # Skip no-activity
                    continue
                labels.append(label)

                # Sensor columns: 3:55 (52 values)
                # IMU data: acceleration, gyro, etc.
                feat = []
                nan_count = 0
                for p in parts[3:55]:
                    try:
                        v = float(p)
                        if v != v:  # NaN check
                            nan_count += 1
                            feat.append(0.0)  # Placeholder
                        else:
                            feat.append(v)
                    except:
                        feat.append(0.0)
                        nan_count += 1

                features.append(feat)
                nan_counts.append(nan_count)
            except:
                continue

    return labels, np.array(features), np.array(nan_counts)

def compute_label_distribution(labels):
    """Compute normalized label distribution."""
    counter = Counter(labels)
    total = sum(counter.values())
    return {k: v/total for k, v in counter.items()}

def compute_nan_stats(nan_counts, total_features):
    """Compute NaN statistics."""
    if len(nan_counts) == 0:
        return 0.0, 0.0, 0.0
    nan_rate_per_sample = nan_counts / total_features
    return {
        'mean_nan_rate': float(np.mean(nan_rate_per_sample)),
        'std_nan_rate': float(np.std(nan_rate_per_sample)),
        'max_nan_rate': float(np.max(nan_rate_per_sample))
    }

def compute_feature_stats(features):
    """Compute per-subject feature statistics."""
    if len(features) == 0:
        return None
    # Exclude columns that are all zeros (placeholder for NaN)
    valid_cols = []
    for i in range(features.shape[1]):
        col = features[:, i]
        if np.std(col) > 1e-8:  # Non-constant column
            valid_cols.append(i)

    if len(valid_cols) == 0:
        return None

    valid_features = features[:, valid_cols]

    return {
        'overall_mean': float(np.mean(valid_features)),
        'overall_std': float(np.std(valid_features)),
        'mean_mean': float(np.mean(np.mean(valid_features, axis=0))),
        'mean_std': float(np.mean(np.std(valid_features, axis=0))),
        'global_min': float(np.min(valid_features)),
        'global_max': float(np.max(valid_features)),
        'num_valid_features': len(valid_cols)
    }

def aggregate_distribution(distributions, subject_ids):
    """Aggregate distributions from multiple subjects."""
    all_labels = set()
    for sid in subject_ids:
        if sid in distributions:
            all_labels.update(distributions[sid].keys())

    agg = Counter()
    total = 0
    for sid in subject_ids:
        if sid in distributions:
            for k, v in distributions[sid].items():
                agg[k] += v
            total += 1

    if total == 0:
        return {}
    return {k: v/total for k, v in agg.items()}

def main():
    parser = argparse.ArgumentParser(description='PAMAP2 Deep Domain Shift Analysis')
    parser.add_argument('--data-root', default='/home/appuser/projects/datasets')
    parser.add_argument('--out-dir', default='/home/appuser/projects/AutoRole/docs/planning/phase4_12_workstreams/domain_shift/')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Find all subjects
    protocol_dir = os.path.join(args.data_root, 'PAMAP2', 'PAMAP2_Dataset', 'Protocol')
    subject_files = [f for f in os.listdir(protocol_dir) if f.startswith('subject') and f.endswith('.dat')]
    subject_ids = sorted([int(f.replace('subject', '').replace('.dat', '')) for f in subject_files])

    print(f"Found {len(subject_ids)} subjects: {subject_ids}")

    # Data splits used in Phase 4.10
    train_subjects = [s for s in subject_ids if s <= 107]
    val_subjects = []  # Val was random split from train
    test_subject = 108

    all_classes = sorted(set(PAMAP2_LABELS.keys()) - {0})  # All non-zero activity IDs

    # Load all subject data
    print("\n=== Loading Subject Data ===")
    subject_data = {}
    for sid in subject_ids:
        labels, features, nan_counts = load_subject_data(args.data_root, sid)
        if labels:
            subject_data[sid] = {
                'labels': labels,
                'features': features,
                'nan_counts': nan_counts,
                'distribution': compute_label_distribution(labels),
                'nan_stats': compute_nan_stats(nan_counts, features.shape[1] if len(features) > 0 else 0),
                'feature_stats': compute_feature_stats(features)
            }
            print(f"Subject {sid}: {len(labels)} samples, shape={features.shape}, NaN rate={subject_data[sid]['nan_stats']['mean_nan_rate']:.4f}")

    # Section 1: Per-subject label distribution
    print("\n=== Per-Subject Label Distributions ===")
    label_distributions = {}
    for sid in subject_ids:
        if sid in subject_data:
            label_distributions[sid] = subject_data[sid]['distribution']

    for sid in subject_ids:
        dist = label_distributions.get(sid, {})
        print(f"Subject {sid}: {dict(sorted(dist.items()))}")

    # Section 2: Per-subject NaN rates
    print("\n=== Per-Subject NaN Statistics ===")
    nan_results = []
    for sid in subject_ids:
        if sid in subject_data:
            stats = subject_data[sid]['nan_stats']
            nan_results.append({
                'subject_id': sid,
                'nan_mean': stats['mean_nan_rate'],
                'nan_std': stats['std_nan_rate'],
                'nan_max': stats['max_nan_rate']
            })
            print(f"Subject {sid}: mean={stats['mean_nan_rate']:.4f}, std={stats['std_nan_rate']:.4f}, max={stats['max_nan_rate']:.4f}")

    # Section 3: Feature statistics per subject
    print("\n=== Per-Subject Feature Statistics ===")
    feature_results = []
    for sid in subject_ids:
        if sid in subject_data:
            stats = subject_data[sid]['feature_stats']
            if stats:
                feature_results.append({
                    'subject_id': sid,
                    'mean': stats['overall_mean'],
                    'std': stats['overall_std'],
                    'valid_features': stats['num_valid_features']
                })
                print(f"Subject {sid}: mean={stats['overall_mean']:.4f}, std={stats['overall_std']:.4f}, valid_feats={stats['num_valid_features']}")
            else:
                feature_results.append({
                    'subject_id': sid,
                    'mean': np.nan,
                    'std': np.nan,
                    'valid_features': 0
                })
                print(f"Subject {sid}: no valid features")

    # Section 4: Train vs Val vs Test JS divergence
    print("\n=== Train vs Val vs Test Jensen-Shannon Divergence ===")

    # Aggregate train distribution
    train_dist = aggregate_distribution(label_distributions, train_subjects)

    # For val, use a representative subset (simulated from training subjects)
    # Since val was random 12.5% from train, we approximate with train distribution
    val_dist = train_dist  # Approximation

    # Test distribution
    test_dist = label_distributions.get(test_subject, {})

    # Compute JS divergences
    train_vec = [train_dist.get(c, 0.0) for c in all_classes]
    val_vec = [val_dist.get(c, 0.0) for c in all_classes]
    test_vec = [test_dist.get(c, 0.0) for c in all_classes]

    js_train_val = jensen_shannon_divergence(train_vec, val_vec)
    js_train_test = jensen_shannon_divergence(train_vec, test_vec)
    js_val_test = jensen_shannon_divergence(val_vec, test_vec)

    print(f"Train vs Val JS divergence: {js_train_val:.6f}")
    print(f"Train vs Test (subject 108) JS divergence: {js_train_test:.6f}")
    print(f"Val vs Test JS divergence: {js_val_test:.6f}")

    # Section 5: Per-class coverage
    print("\n=== Per-Class Coverage ===")
    class_coverage = []
    for cls in all_classes:
        subjects_with = [sid for sid in subject_ids if cls in label_distributions.get(sid, {})]
        subjects_without = [sid for sid in subject_ids if cls not in label_distributions.get(sid, {})]
        class_coverage.append({
            'class_id': cls,
            'activity': PAMAP2_LABELS.get(cls, 'unknown'),
            'num_subjects': len(subjects_with),
            'subjects': subjects_with
        })
        if cls <= 13:  # Only print first few
            print(f"Class {cls} ({PAMAP2_LABELS.get(cls,'?')}): present in {len(subjects_with)} subjects: {subjects_with}")

    # Section 6: Subject 108 detailed analysis
    print("\n=== Subject 108 Detailed Analysis ===")
    s108_dist = label_distributions.get(test_subject, {})
    s108_data = subject_data.get(test_subject, {})

    # Compare subject 108 to others
    print(f"Subject 108 has {len(s108_data.get('labels', []))} samples")
    print(f"Subject 108 distribution: {dict(sorted(s108_dist.items()))}")

    # Find which classes have largest proportion differences from train
    train_pct = {c: train_dist.get(c, 0.0) * 100 for c in all_classes}
    s108_pct = {c: s108_dist.get(c, 0.0) * 100 for c in all_classes}

    print("\nClass proportion comparison (Train vs Subject 108):")
    biggest_gaps = []
    for cls in sorted(all_classes):
        gap = s108_pct[cls] - train_pct[cls]
        biggest_gaps.append((abs(gap), cls, train_pct[cls], s108_pct[cls], gap))
        if cls <= 17:
            print(f"  Class {cls} ({PAMAP2_LABELS.get(cls,'?')}): train={train_pct[cls]:.2f}%, s108={s108_pct[cls]:.2f}%, gap={gap:+.2f}%")

    biggest_gaps.sort(reverse=True)
    print("\nClasses with largest distribution shifts in subject 108:")
    for abs_gap, cls, train_p, s108_p, gap in biggest_gaps[:5]:
        print(f"  Class {cls} ({PAMAP2_LABELS.get(cls,'?')}): train={train_p:.2f}%, s108={s108_p:.2f}%, gap={gap:+.2f}%")

    # Section 7: Normalization strategy comparison
    print("\n=== Normalization Strategy Implications ===")
    # Compare per-subject z-scores vs global
    subject_means = []
    subject_stds = []
    for sid in train_subjects:
        if sid in subject_data and subject_data[sid]['feature_stats']:
            subject_means.append(subject_data[sid]['feature_stats']['overall_mean'])
            subject_stds.append(subject_data[sid]['feature_stats']['overall_std'])

    if subject_means:
        mean_of_means = np.mean(subject_means)
        std_of_means = np.std(subject_means)
        mean_of_stds = np.mean(subject_stds)
        std_of_stds = np.std(subject_stds)

        print(f"Train subjects mean of per-subject means: {mean_of_means:.4f} +/- {std_of_means:.4f}")
        print(f"Train subjects mean of per-subject stds: {mean_of_stds:.4f} +/- {std_of_stds:.4f}")

        if test_subject in subject_data and subject_data[test_subject]['feature_stats']:
            s108_mean = subject_data[test_subject]['feature_stats']['overall_mean']
            s108_std = subject_data[test_subject]['feature_stats']['overall_std']
            print(f"Subject 108 mean: {s108_mean:.4f} (deviation from train mean: {s108_mean - mean_of_means:+.4f})")
            print(f"Subject 108 std: {s108_std:.4f} (deviation from train mean: {s108_std - mean_of_stds:+.4f})")

            # Check if subject 108 is outlier
            mean_z = abs(s108_mean - mean_of_means) / (std_of_means + 1e-8)
            std_z = abs(s108_std - mean_of_stds) / (std_of_stds + 1e-8)
            print(f"Subject 108 mean Z-score vs train: {mean_z:.2f}")
            print(f"Subject 108 std Z-score vs train: {std_z:.2f}")

    # Generate outputs
    # CSV: Per-subject statistics
    csv_path = os.path.join(args.out_dir, 'phase4_12_subject_stats.csv')
    with open(csv_path, 'w') as f:
        f.write("subject_id,num_samples,class_count,nan_rate,mean_feature_value,std_feature_value\n")
        for sid in subject_ids:
            if sid in subject_data:
                sd = subject_data[sid]
                nan_rate = sd['nan_stats']['mean_nan_rate']
                feat_stats = sd['feature_stats']
                mean_val = feat_stats['overall_mean'] if feat_stats else np.nan
                std_val = feat_stats['overall_std'] if feat_stats else np.nan
                f.write(f"{sid},{len(sd['labels'])},{len(sd['distribution'])},{nan_rate:.6f},{mean_val:.6f},{std_val:.6f}\n")
            else:
                f.write(f"{sid},0,0,nan,nan,nan\n")
    print(f"\nCSV written to: {csv_path}")

    # JSON: Detailed analysis results
    results = {
        'subject_ids': subject_ids,
        'train_subjects': train_subjects,
        'test_subject': test_subject,
        'js_divergence': {
            'train_val': float(js_train_val),
            'train_test': float(js_train_test),
            'val_test': float(js_val_test)
        },
        'train_distribution': train_dist,
        'test_distribution': test_dist,
        'subject_108_gaps': [(cls, train_pct[cls], s108_pct[cls], s108_pct[cls] - train_pct[cls]) for cls in all_classes],
        'class_coverage': [(cls, PAMAP2_LABELS.get(cls,'?'), len([s for s in subject_ids if cls in label_distributions.get(s, {})])) for cls in all_classes]
    }

    json_path = os.path.join(args.out_dir, 'phase4_12_analysis_data.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"JSON written to: {json_path}")

    return results

if __name__ == '__main__':
    main()