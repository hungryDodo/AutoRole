"""Cost model for Phase 4.14: latency/memory/accuracy/robustness prediction."""

import os, csv, numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple

class CostModel:
    def __init__(self):
        self.training_data = []
        self.board_data = [
            # known board measurements: (family, blocks, channels, kernel, stride, latency_us, arena_kb)
            ('CNN1D', 2, 16, 5, 1, 38615, 64),
            ('CNN1D', 1, 16, 5, 1, 38619, 64),
            ('DSCNN', 2, 8, 3, 4, 85904, 64),
            ('DSCNN', 2, 8, 3, 2, 98919, 64),
            ('DSCNN', 3, 16, 3, 2, 340380, 128),
        ]

    def add_training_result(self, candidate_id: str, family: str, blocks: int,
                           channels: int, kernel: int, stride: int,
                           arena_kb: float, val_f1: float, test_f1: float,
                           loso_mean_f1: Optional[float] = None,
                           loso_std_f1: Optional[float] = None):
        self.training_data.append({
            'candidate_id': candidate_id, 'family': family, 'blocks': blocks,
            'channels': channels, 'kernel': kernel, 'stride': stride,
            'arena_kb': arena_kb, 'val_f1': val_f1, 'test_f1': test_f1,
            'loso_mean_f1': loso_mean_f1 or val_f1, 'loso_std_f1': loso_std_f1 or 0.0,
        })

    def predict_latency_us(self, family: str, blocks: int, channels: int,
                           kernel: int, stride: int) -> float:
        # Simple heuristic model
        base = {'CNN1D': 20000, 'DSCNN': 40000, 'TCN_LITE': 35000,
                'POOLED_MLP': 15000, 'SHARED_BACKBONE': 25000}.get(family, 25000)
        return base + blocks * 5000 + channels * 100 + kernel * 500

    def predict_arena_kb(self, params: int, int8: bool = True) -> float:
        bytes_per_param = 0.25 if int8 else 4.0
        return params * bytes_per_param / 1024

    def compute_pareto_score(self, latency_us: float, arena_kb: float,
                            loso_mean_f1: float, loso_std_f1: float) -> float:
        # Higher is better: maximize F1, minimize latency, minimize memory, minimize variance
        latency_score = 1.0 / (1.0 + latency_us / 100000)
        memory_score = 1.0 - (arena_kb / 128.0)
        robustness_score = loso_mean_f1 - 0.5 * loso_std_f1
        return 0.4 * robustness_score + 0.3 * latency_score + 0.3 * memory_score

    def load_from_proxy_csv(self, path: str):
        with open(path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get('status') == 'success':
                    self.add_training_result(
                        candidate_id=row['candidate_id'],
                        family=row.get('family', 'CNN1D'),
                        blocks=int(row.get('blocks', 2)),
                        channels=int(row.get('channels', 16)),
                        kernel=int(row.get('kernel', 5)),
                        stride=int(row.get('stride', 1)),
                        arena_kb=float(row.get('arena_kb_est', 64)),
                        val_f1=float(row.get('val_f1', 0)),
                        test_f1=float(row.get('test_f1', 0)),
                    )

    def load_from_loso_csv(self, path: str):
        # LOSO CSV has model, fold, val_subject, val_f1, test_f1
        loso_by_model = {}
        with open(path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                model = row['model']
                if model not in loso_by_model:
                    loso_by_model[model] = []
                loso_by_model[model].append(float(row['val_f1']))

        for model, val_f1s in loso_by_model.items():
            mean_f1 = np.mean(val_f1s)
            std_f1 = np.std(val_f1s)
            # Update existing or add new
            found = False
            for td in self.training_data:
                if td['candidate_id'] == model:
                    td['loso_mean_f1'] = mean_f1
                    td['loso_std_f1'] = std_f1
                    found = True
                    break
            if not found:
                self.training_data.append({
                    'candidate_id': model, 'family': 'CNN1D', 'blocks': 2,
                    'channels': 16, 'kernel': 5, 'stride': 1,
                    'arena_kb': 64, 'val_f1': mean_f1, 'test_f1': mean_f1,
                    'loso_mean_f1': mean_f1, 'loso_std_f1': std_f1,
                })

    def get_pareto_frontier(self) -> List[Dict]:
        scored = []
        for td in self.training_data:
            latency = self.predict_latency_us(
                td['family'], td['blocks'], td['channels'], td['kernel'], td['stride']
            )
            score = self.compute_pareto_score(
                latency, td['arena_kb'], td.get('loso_mean_f1', td['val_f1']), td.get('loso_std_f1', 0)
            )
            scored.append({**td, 'latency_us_est': latency, 'pareto_score': score})

        scored.sort(key=lambda x: x['pareto_score'], reverse=True)

        # Extract Pareto front (not dominated)
        pareto = []
        for candidate in scored:
            dominated = False
            for other in pareto:
                if (other['loso_mean_f1'] >= candidate['loso_mean_f1'] and
                    other['latency_us_est'] <= candidate['latency_us_est'] and
                    other['arena_kb'] <= candidate['arena_kb'] and
                    (other['loso_mean_f1'] > candidate['loso_mean_f1'] or
                     other['latency_us_est'] < candidate['latency_us_est'] or
                     other['arena_kb'] < candidate['arena_kb'])):
                    dominated = True
                    break
            if not dominated:
                pareto.append(candidate)

        return pareto

    def save_predictions_csv(self, path: str):
        frontier = self.get_pareto_frontier()
        with open(path, 'w', newline='') as f:
            fieldnames = ['candidate_id','family','blocks','channels','kernel','stride',
                          'arena_kb','val_f1','test_f1','loso_mean_f1','loso_std_f1','latency_us_est','pareto_score']
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(frontier)

    def save_pareto_csv(self, path: str):
        frontier = self.get_pareto_frontier()
        with open(path, 'w', newline='') as f:
            fieldnames = ['candidate_id','family','loso_mean_f1','loso_std_f1','latency_us_est','arena_kb','pareto_score']
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(frontier)