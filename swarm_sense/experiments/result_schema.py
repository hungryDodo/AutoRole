"""Result schema for Phase 4.14 experiment results."""
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, List
import json


@dataclass
class ExperimentResult:
    experiment_id: str
    candidate_id: str
    family: str
    dataset: str = "pamap2"
    split_protocol: str = "subject_disjoint"
    fold: int = 0
    seed: int = 1
    epochs: int = 5
    input_timesteps: int = 100
    input_channels: int = 27
    params: int = 0
    macs_est: float = 0.0
    peak_bytes_est: float = 0.0
    arena_kb_est: float = 0.0
    latency_us_known: Optional[float] = None
    latency_us_est: Optional[float] = None
    train_f1: Optional[float] = None
    val_f1: Optional[float] = None
    test_f1: Optional[float] = None
    macro_f1: Optional[float] = None
    accuracy: Optional[float] = None
    per_class_f1_json: str = "{}"
    status: str = "pending"
    error: Optional[str] = None
    runtime_sec: float = 0.0

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["per_class_f1_json"] = self.per_class_f1_json
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "ExperimentResult":
        d = d.copy()
        return cls(**d)

    def to_csv_row(self) -> Dict:
        return self.to_dict()

    @staticmethod
    def csv_fieldnames() -> List[str]:
        return [
            "experiment_id", "candidate_id", "family", "dataset", "split_protocol", "fold", "seed",
            "epochs", "input_timesteps", "input_channels", "params", "macs_est", "peak_bytes_est",
            "arena_kb_est", "latency_us_known", "latency_us_est", "train_f1", "val_f1", "test_f1",
            "macro_f1", "accuracy", "per_class_f1_json", "status", "error", "runtime_sec",
        ]