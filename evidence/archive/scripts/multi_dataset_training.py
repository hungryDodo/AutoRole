#!/usr/bin/env python3
"""Multi-dataset step-by-step training with different task combinations.

Tests:
1. Single-dataset training (baseline)
2. Cross-dataset transfer (train on A, test on B)
3. Multi-dataset curriculum (train on A+B, test on C)
"""
import sys; sys.path.insert(0, '.')
import json, numpy as np, torch
from datetime import datetime, timezone
from pathlib import Path


def load_dataset(path):
    d = np.load(path, allow_pickle=True)
    x = d['x'].astype(np.float32)
    mask = d['mask'].astype(np.float32) if 'mask' in d else np.ones_like(x)
    # normalize
    mean = x.reshape(-1, x.shape[-1]).mean(axis=0)
    std = x.reshape(-1, x.shape[-1]).std(axis=0) + 1e-8
    return (x - mean) / std, mask


def train_model(x, mask, n_epochs=200, hidden_dim=32, seed=42):
    torch.manual_seed(seed)
    device = 'cpu'
    T, N, C = x.shape
    
    model_cfg = {
        'model': {'sensor_dim': C, 'hidden_dim': hidden_dim, 'message_dim': 8,
                  'task_dim': 2, 'task_output_scale_log2': 7,
                  'role_latent_dim': 5, 'role_count': 5},
        'roles': {'mode': 'continuous'},
        'graph': {'neighbor_strategy': 'knn', 'max_neighbors': min(4, N-1), 'radius_m': 10.0},
        'hardware': {'max_mailbox_neighbors': min(4, N-1)},
        'seed': seed,
    }
    
    from autorole.models.ctde import DecentralizedActor
    actor = DecentralizedActor(model_cfg).to(device)
    optimizer = torch.optim.Adam(actor.parameters(), lr=5e-4)
    
    x_t = torch.FloatTensor(x).to(device)
    m_t = torch.FloatTensor(mask).to(device)
    horizon = 32
    mb_msg = torch.zeros(1, N, min(4, N-1), 8, device=device)
    mb_meta = torch.ones(1, N, min(4, N-1), 4, device=device) * 0.5
    
    train_end = int(T * 0.7)
    losses = []
    
    for epoch in range(n_epochs):
        start = np.random.randint(0, max(1, train_end - horizon))
        hidden = torch.zeros(1, N, hidden_dim, device=device)
        optimizer.zero_grad()
        total_loss = torch.tensor(0.0, device=device)
        
        for t in range(start, min(start + horizon, train_end)):
            h_new, role_logits, out_msg, task_logits = actor(
                x_t[t:t+1], m_t[t:t+1], hidden, mb_msg, mb_meta)
            task_probs = torch.softmax(task_logits, dim=-1)
            recon = task_probs[:, :, 1]
            target = m_t[t:t+1, :, 0] if m_t.shape[-1] > 0 else torch.ones_like(recon)
            loss = torch.mean((recon - target) ** 2)
            total_loss = total_loss + loss
            hidden = h_new
        
        (total_loss / horizon).backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        optimizer.step()
        losses.append(float((total_loss / horizon).item()))
    
    return actor, losses


def evaluate_model(actor, x, mask, hidden_dim=32):
    device = 'cpu'
    T, N, C = x.shape
    x_t = torch.FloatTensor(x).to(device)
    m_t = torch.FloatTensor(mask).to(device)
    mb_msg = torch.zeros(1, N, min(4, N-1), 8, device=device)
    mb_meta = torch.ones(1, N, min(4, N-1), 4, device=device) * 0.5
    
    val_start = int(T * 0.7)
    actor.eval()
    with torch.no_grad():
        hidden = torch.zeros(1, N, hidden_dim, device=device)
        val_losses = []
        for t in range(val_start, min(val_start + 200, T)):
            h_new, role_logits, out_msg, task_logits = actor(
                x_t[t:t+1], m_t[t:t+1], hidden, mb_msg, mb_meta)
            task_probs = torch.softmax(task_logits, dim=-1)
            recon = task_probs[:, :, 1]
            target = m_t[t:t+1, :, 0] if m_t.shape[-1] > 0 else torch.ones_like(recon)
            val_losses.append(torch.mean((recon - target) ** 2).item())
            hidden = h_new
    
    return float(np.mean(val_losses))


def main():
    ts = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    outdir = Path(f'runs/multi_dataset/{ts}')
    outdir.mkdir(parents=True, exist_ok=True)
    
    datasets = {
        'indoor_fire': 'data/processed/official/indoor_fire_fold_0/data.npz',
        'industrial_fire': 'data/processed/official/industrial_fire_external/data.npz',
        'kaist': 'data/processed/official/kaist_point1_virtual16/data.npz',
        'uci_hydraulic': 'data/processed/official/uci_hydraulic_ps1_virtual16/data.npz',
    }
    
    # Load all datasets
    loaded = {}
    for name, path in datasets.items():
        x, mask = load_dataset(path)
        loaded[name] = (x, mask)
        print(f'Loaded {name}: T={x.shape[0]} N={x.shape[1]} C={x.shape[2]}')
    
    all_results = {}
    
    # 1. Single-dataset training and evaluation
    print('\n=== Single-dataset training ===')
    for name, (x, mask) in loaded.items():
        print(f'Training on {name}...')
        actor, losses = train_model(x, mask, n_epochs=200, seed=42)
        val_loss = evaluate_model(actor, x, mask)
        all_results[f'single_{name}'] = {
            'train_dataset': name, 'test_dataset': name,
            'val_loss': val_loss, 'final_train_loss': float(np.mean(losses[-10:])),
        }
        print(f'  Val loss: {val_loss:.6f}')
    
    # 2. Cross-dataset transfer
    print('\n=== Cross-dataset transfer ===')
    for train_name, (x_train, mask_train) in loaded.items():
        for test_name, (x_test, mask_test) in loaded.items():
            if train_name == test_name: continue
            # Check compatible dimensions
            if x_train.shape[2] != x_test.shape[2]:
                print(f'  Skip {train_name}→{test_name}: incompatible channels')
                continue
            print(f'Train on {train_name}, test on {test_name}...')
            actor, _ = train_model(x_train, mask_train, n_epochs=200, seed=42)
            val_loss = evaluate_model(actor, x_test, mask_test)
            all_results[f'transfer_{train_name}_to_{test_name}'] = {
                'train_dataset': train_name, 'test_dataset': test_name,
                'val_loss': val_loss,
            }
            print(f'  Val loss: {val_loss:.6f}')
    
    # 3. Multi-dataset curriculum
    print('\n=== Multi-dataset curriculum ===')
    # Train on pairs, test on third
    dataset_names = list(loaded.keys())
    for i in range(len(dataset_names)):
        for j in range(i+1, len(dataset_names)):
            name_a, name_b = dataset_names[i], dataset_names[j]
            x_a, mask_a = loaded[name_a]
            x_b, mask_b = loaded[name_b]
            if x_a.shape[2] != x_b.shape[2]:
                continue
            # Concatenate for curriculum
            x_concat = np.concatenate([x_a, x_b], axis=0)
            mask_concat = np.concatenate([mask_a, mask_b], axis=0)
            print(f'Curriculum: {name_a}+{name_b}')
            actor, _ = train_model(x_concat, mask_concat, n_epochs=200, seed=42)
            # Test on each
            for test_name in [name_a, name_b]:
                val_loss = evaluate_model(actor, loaded[test_name][0], loaded[test_name][1])
                all_results[f'curriculum_{name_a}+{name_b}_test_{test_name}'] = {
                    'train_dataset': f'{name_a}+{name_b}',
                    'test_dataset': test_name,
                    'val_loss': val_loss,
                }
                print(f'  Test on {test_name}: {val_loss:.6f}')
    
    (outdir / 'results.json').write_text(json.dumps(all_results, indent=2))
    
    # Summary
    print('\n' + '=' * 70)
    print('Summary:')
    for key, r in sorted(all_results.items()):
        print(f'  {key}: val_loss={r["val_loss"]:.6f}')

if __name__ == '__main__':
    main()
