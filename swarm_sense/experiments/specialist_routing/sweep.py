"""Specialist Routing Sweep — Phase 2.16.

Wrapper that runs the specialist routing experiment across multiple
seed / epoch / train-sample-size / margin-threshold combinations and
aggregates results into stability summary tables.

Output:
  sweep_results.csv         — all individual run rows
  router_stability_summary.csv — mean/std F1 per router across seeds
  threshold_sweep.csv       — margin threshold vs F1 (aggregated across seeds)
  seed_variance_summary.csv — per-router variance across seeds
  role_interpretability_report.md — specialist role analysis
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.specialist_routing.run import run_specialist_routing


def run_sweep(
    data_path: Path,
    model_name: str,
    num_nodes: int,
    epochs_list: List[int],
    limit_train_list: List[int],
    limit_test_list: List[int],
    seeds: List[int],
    routers: List[str],
    margin_thresholds: List[float],
    normalize: str,
    split_mode: str,
    class_weight: str,
    representation: str,
    out_dir: Path,
) -> Dict:
    """Run full sweep and aggregate results."""

    all_rows = []
    all_summary_jsons = []

    # Grid: epochs × train_size × test_size × seed
    for epochs in epochs_list:
        for limit_train in limit_train_list:
            for limit_test in limit_test_list:
                for seed in seeds:
                    print(f"\n=== Running: epochs={epochs}, train={limit_train}, test={limit_test}, seed={seed} ===")
                    sub_out = out_dir / f"epochs{epochs}_train{limit_train}_test{limit_test}_seed{seed}"
                    sub_out.mkdir(parents=True, exist_ok=True)

                    summary = run_specialist_routing(
                        data_path=data_path,
                        model_name=model_name,
                        num_nodes=num_nodes,
                        epochs=epochs,
                        representation=representation,
                        out_dir=sub_out,
                        seed=seed,
                        normalize=normalize,
                        split_mode=split_mode,
                        class_weight=class_weight,
                        routers=routers,
                        limit_train_samples=limit_train,
                        limit_test_samples=limit_test,
                        margin_thresholds=margin_thresholds,
                    )
                    all_summary_jsons.append(summary)

                    # Extract rows and add meta fields
                    for row in summary["rows"]:
                        row["epochs"] = epochs
                        row["limit_train_samples"] = limit_train
                        row["limit_test_samples"] = limit_test
                        all_rows.append(row)

    # Write sweep_results.csv
    if all_rows:
        sweep_csv = out_dir / "sweep_results.csv"
        fieldnames = list(all_rows[0].keys())
        with sweep_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nSweep results written to {sweep_csv} ({len(all_rows)} rows)")

    # Compute stability summaries
    stability_out = compute_stability_summaries(all_rows, out_dir)

    return {
        "total_runs": len(all_summary_jsons),
        "total_rows": len(all_rows),
        "stability_out": str(stability_out),
    }


def compute_stability_summaries(rows: List[Dict], out_dir: Path) -> Path:
    """Compute router stability summaries across seeds."""

    # Group by (router, threshold) — aggregate across seeds
    from collections import defaultdict

    # Filter to routers that have multiple seed runs
    # Build router -> threshold -> list of F1s
    router_thresh_groups: Dict[str, Dict[str, List]] = defaultdict(lambda: defaultdict(list))

    for row in rows:
        router = row.get("router", "")
        thresh = row.get("threshold", "")
        f1 = row.get("macro_f1", None)
        if f1 is not None:
            key = f"{router}__thresh={thresh}"
            router_thresh_groups[router][key].append(f1)

    # Router stability summary: mean/std across all seed runs per router
    # (ignoring threshold for the main summary)
    router_f1s: Dict[str, List] = defaultdict(list)
    for row in rows:
        router = row.get("router", "")
        f1 = row.get("macro_f1", None)
        if f1 is not None:
            router_f1s[router].append(f1)

    stability_rows = []
    for router, f1s in router_f1s.items():
        if len(f1s) >= 2:
            stability_rows.append({
                "router": router,
                "mean_f1": round(np.mean(f1s), 6),
                "std_f1": round(np.std(f1s), 6),
                "min_f1": round(np.min(f1s), 6),
                "max_f1": round(np.max(f1s), 6),
                "n_runs": len(f1s),
            })

    stability_csv = out_dir / "router_stability_summary.csv"
    if stability_rows:
        with stability_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=stability_rows[0].keys(), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(stability_rows)
        print(f"Router stability summary written to {stability_csv}")

    # Threshold sweep: margin threshold vs mean F1 (across seeds)
    thresh_f1s: Dict[str, List] = defaultdict(list)
    for row in rows:
        router = row.get("router", "")
        if "margin_router_v2" in router:
            thresh = row.get("threshold", "")
            f1 = row.get("macro_f1", None)
            if f1 is not None and thresh != "":
                thresh_f1s[f"margin_t{thresh}"].append(f1)

    thresh_rows = []
    for label, f1s in sorted(thresh_f1s.items()):
        if len(f1s) >= 1:
            thresh_rows.append({
                "router_threshold": label,
                "mean_f1": round(np.mean(f1s), 6),
                "std_f1": round(np.std(f1s), 6) if len(f1s) > 1 else 0.0,
                "n_runs": len(f1s),
            })

    thresh_csv = out_dir / "threshold_sweep.csv"
    if thresh_rows:
        with thresh_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=thresh_rows[0].keys(), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(thresh_rows)
        print(f"Threshold sweep written to {thresh_csv}")

    # Seed variance summary
    # Group by (router, epochs, limit_train) to see seed variance
    seed_group: Dict[str, List] = defaultdict(list)
    for row in rows:
        router = row.get("router", "")
        epochs = row.get("epochs", "")
        limit_train = row.get("limit_train_samples", "")
        seed = row.get("seed", "")
        f1 = row.get("macro_f1", None)
        if f1 is not None:
            key = f"{router}__e{epochs}_t{limit_train}"
            seed_group[key].append((seed, f1))

    seed_variance_rows = []
    for key, runs in sorted(seed_group.items()):
        if len(runs) >= 2:
            f1s = [r[1] for r in runs]
            seed_variance_rows.append({
                "group": key,
                "mean_f1": round(np.mean(f1s), 6),
                "std_f1": round(np.std(f1s), 6),
                "n_seeds": len(runs),
                "seeds": str([r[0] for r in runs]),
            })

    seed_var_csv = out_dir / "seed_variance_summary.csv"
    if seed_variance_rows:
        with seed_var_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=seed_variance_rows[0].keys(), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(seed_variance_rows)
        print(f"Seed variance summary written to {seed_var_csv}")

    return out_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Phase 2.16 Specialist Routing Sweep — router stability across seeds/thresholds",
    )
    p.add_argument("--config", type=Path, required=True,
                   help="YAML config file")
    p.add_argument("--out", type=Path, required=True,
                   help="Output directory for sweep results")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--execute", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()

    import yaml
    with open(args.config) as f:
        config = yaml.safe_load(f)
    exp = config.get("experiment", config)

    data_path = Path(exp["data_path"])
    model = exp.get("model", "dscnn")
    num_nodes = int(exp.get("num_nodes", 3))
    epochs_list = exp.get("epochs", [3, 5])
    limit_train_list = exp.get("limit_train_samples", [2048])
    limit_test_list = exp.get("limit_test_samples", [1024])
    seeds = exp.get("seeds", [0, 1, 2])
    routers = exp.get("routers", ["no_comm", "always_fuse", "margin_router_v2",
                                   "per_class_reliability_router", "oracle_best_node"])
    margin_thresholds = exp.get("margin_thresholds", [0.2, 0.3, 0.4])
    confidence_thresholds = exp.get("confidence_thresholds", [0.5, 0.7, 0.9])
    normalize = exp.get("normalize", "zscore")
    split_mode = exp.get("split_mode", "window_random")
    class_weight = exp.get("class_weight", "balanced")
    representation = exp.get("representation", "full_logits")

    config_summary = {
        "data_path": str(data_path),
        "model": model,
        "num_nodes": num_nodes,
        "epochs_list": epochs_list,
        "limit_train_list": limit_train_list,
        "limit_test_list": limit_test_list,
        "seeds": seeds,
        "routers": routers,
        "margin_thresholds": margin_thresholds,
        "confidence_thresholds": confidence_thresholds,
        "normalize": normalize,
        "split_mode": split_mode,
        "class_weight": class_weight,
        "representation": representation,
    }

    if args.dry_run:
        print(json.dumps(config_summary, indent=2))
        print(f"\nTotal combinations: {len(epochs_list)} × {len(limit_train_list)} × {len(limit_test_list)} × {len(seeds)} = {len(epochs_list)*len(limit_train_list)*len(limit_test_list)*len(seeds)} runs")
        return

    if not args.execute:
        print("ERROR: --execute required (or --dry-run to preview)")
        sys.exit(1)

    result = run_sweep(
        data_path=data_path,
        model_name=model,
        num_nodes=num_nodes,
        epochs_list=epochs_list,
        limit_train_list=limit_train_list,
        limit_test_list=limit_test_list,
        seeds=seeds,
        routers=routers,
        margin_thresholds=margin_thresholds,
        normalize=normalize,
        split_mode=split_mode,
        class_weight=class_weight,
        representation=representation,
        out_dir=args.out,
    )
    print(f"\nSweep complete: {result}")


if __name__ == "__main__":
    main()