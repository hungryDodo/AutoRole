"""Pareto analysis CLI for Phase 2.5.

Reads Phase 2.4 batch summary results and Phase 2.45 multi-node RD results,
computes Pareto frontiers, and outputs analysis artifacts.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Auto-detection helpers
# ---------------------------------------------------------------------------

def detect_phase24(path: Path) -> bool:
    """Return True if file is a Phase 2.4 batch summary (has model, representation, status, out_dir)."""
    try:
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            first = next(reader, None)
            if first is None:
                return False
            return all(k in first for k in ("model", "representation", "status", "out_dir"))
    except Exception:
        return False


def detect_phase245(path: Path) -> bool:
    """Return True if file is Phase 2.45 multinode results (has representation, num_nodes, fusion_f1, fusion_method)."""
    try:
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            first = next(reader, None)
            if first is None:
                return False
            return all(k in first for k in ("representation", "num_nodes", "fusion_f1", "fusion_method"))
    except Exception:
        return False


def load_run_results(out_dir: Path) -> Optional[Dict]:
    """Load results.csv or metrics.json from a run output dir. Returns dict or None."""
    results_csv = out_dir / "results.csv"
    metrics_json = out_dir / "metrics.json"
    if results_csv.exists():
        with results_csv.open(newline="") as f:
            rows = list(csv.DictReader(f))
            if rows:
                return {"type": "single_node_rd", "rows": rows}
    if metrics_json.exists():
        try:
            data = json.loads(metrics_json.read_text())
            return {"type": "model_family", "data": data}
        except Exception:
            pass
    return None


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def normalize_phase24(summary_path: Path) -> List[Dict]:
    """Load Phase 2.4 batch summary and expand run results into unified rows."""
    rows = []
    with summary_path.open(newline="") as f:
        for record in csv.DictReader(f):
            if record.get("status") != "success":
                continue
            out_dir = Path(record["out_dir"])
            run = load_run_results(out_dir)
            if run is None:
                continue

            if run["type"] == "single_node_rd":
                for r in run["rows"]:
                    rows.append({
                        "source_type": "single_node_batch",
                        "model": record["model"],
                        "representation": r["representation"],
                        "estimated_bits_per_window": float(r["estimated_bits_per_window"]),
                        "macro_f1": float(r["macro_f1"]),
                        "num_params": None,
                    })
            elif run["type"] == "model_family":
                d = run["data"]
                rows.append({
                    "source_type": "single_node_batch",
                    "model": d.get("model", record["model"]),
                    "representation": record["representation"],
                    "estimated_bits_per_window": None,
                    "macro_f1": float(d["test_macro_f1"]),
                    "num_params": int(d["num_params"]),
                })
    return rows


def normalize_phase245(multinode_path: Path) -> List[Dict]:
    """Load Phase 2.45 multinode results and normalize to unified schema."""
    rows = []
    with multinode_path.open(newline="") as f:
        for record in csv.DictReader(f):
            rows.append({
                "source_type": "multinode_rd",
                "model": None,
                "representation": record["representation"],
                "estimated_bits_per_window": float(record["estimated_bits_per_window"]),
                "macro_f1": float(record["fusion_f1"]),
                "num_params": None,
            })
    return rows


def normalize_all(phase24_path: Optional[Path], phase245_path: Optional[Path]) -> List[Dict]:
    """Normalize all inputs to unified rows."""
    all_rows = []
    if phase24_path:
        all_rows.extend(normalize_phase24(phase24_path))
    if phase245_path:
        all_rows.extend(normalize_phase245(phase245_path))
    return all_rows


# ---------------------------------------------------------------------------
# Best by (source_type, model, representation)
# ---------------------------------------------------------------------------

def best_by_key(rows: List[Dict], key: Tuple[str, str, str]) -> Optional[Dict]:
    """Select the row with the highest macro_f1 for a given (source_type, model, representation) key."""
    best = None
    for r in rows:
        if (r["source_type"], r["model"], r["representation"]) == key:
            if best is None or r["macro_f1"] > best["macro_f1"]:
                best = r
    return best


def compute_best_rows(rows: List[Dict]) -> List[Dict]:
    """Deduplicate to one best row per (source_type, model, representation)."""
    seen = {}
    for r in rows:
        key = (r["source_type"], r["model"], r["representation"])
        if key not in seen or r["macro_f1"] > seen[key]["macro_f1"]:
            seen[key] = r
    return list(seen.values())


# ---------------------------------------------------------------------------
# Pareto frontier (pure numpy)
# ---------------------------------------------------------------------------

def is_dominated(row: Dict, candidate: Dict) -> bool:
    """Return True if row is dominated by candidate (i.e., candidate >= row in F1 and candidate <= row in bits, with at least one strict).

    Rows with None bits/f1 cannot dominate or be dominated.
    """
    row_bits = row.get("estimated_bits_per_window")
    cand_bits = candidate.get("estimated_bits_per_window")
    row_f1 = row.get("macro_f1")
    cand_f1 = candidate.get("macro_f1")

    # None values cannot participate in dominance
    if None in (row_bits, cand_bits, row_f1, cand_f1):
        return False

    f1_cmp = cand_f1 >= row_f1
    bits_cmp = cand_bits <= row_bits
    strict_f1 = cand_f1 > row_f1
    strict_bits = cand_bits < row_bits
    return f1_cmp and bits_cmp and (strict_f1 or strict_bits)


def compute_pareto_frontier(rows: List[Dict]) -> List[Dict]:
    """Return Pareto-optimal rows (no other row dominates them)."""
    if not rows:
        return []
    # Only rows with both estimated_bits_per_window and macro_f1 can be on the frontier
    candidates = [r for r in rows
                  if r.get("estimated_bits_per_window") is not None
                  and r.get("macro_f1") is not None]
    if not candidates:
        return []

    pareto = []
    for i, candidate in enumerate(candidates):
        dominated = False
        for j, other in enumerate(candidates):
            if i == j:
                continue
            if is_dominated(candidate, other):
                dominated = True
                break
        if not dominated:
            pareto.append(candidate)
    return pareto


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def write_report(out_dir: Path, rows: List[Dict], pareto_rows: List[Dict],
                 best_rows: List[Dict], normalized_path: Path,
                 best_path: Path, pareto_path: Path) -> None:
    report_path = out_dir / "analysis_report.md"
    source_types = sorted(set(r["source_type"] for r in rows))
    representations = sorted(set(r["representation"] for r in rows if r["representation"]))
    models = sorted(set(r["model"] for r in rows if r["model"]))

    with report_path.open("w") as f:
        f.write("# Phase 2.5 Pareto Analysis Report\n\n")
        f.write(f"**Normalized results:** {normalized_path.name}  \n")
        f.write(f"**Best rows:** {best_path.name}  \n")
        f.write(f"**Pareto frontier:** {pareto_path.name}  \n\n")

        f.write("## Summary Statistics\n\n")
        f.write(f"- Total normalized rows: {len(rows)}\n")
        f.write(f"- Pareto-optimal points: {len(pareto_rows)}\n")
        f.write(f"- Source types: {', '.join(source_types)}\n")
        f.write(f"- Representations: {', '.join(representations)}\n")
        f.write(f"- Models: {', '.join(m for m in models if m)}\n\n")

        f.write("## Best Macro-F1 per Configuration\n\n")
        f.write("| source_type | model | representation | macro_f1 | estimated_bits_per_window | num_params |\n")
        f.write("|---|---|---|---|---|---|\n")
        for r in sorted(best_rows, key=lambda x: (-x["macro_f1"])):
            bits = f"{r['estimated_bits_per_window']:.2f}" if r['estimated_bits_per_window'] is not None else "N/A"
            params = str(r['num_params']) if r['num_params'] is not None else "N/A"
            model = r['model'] or "N/A"
            f.write(f"| {r['source_type']} | {model} | {r['representation']} | {r['macro_f1']:.4f} | {bits} | {params} |\n")
        f.write("\n")

        f.write("## Pareto Frontier\n\n")
        if pareto_rows:
            f.write("| source_type | model | representation | macro_f1 | estimated_bits_per_window | num_params |\n")
            f.write("|---|---|---|---|---|---|\n")
            for r in sorted(pareto_rows, key=lambda x: (-x["macro_f1"])):
                bits = f"{r['estimated_bits_per_window']:.2f}" if r['estimated_bits_per_window'] is not None else "N/A"
                params = str(r['num_params']) if r['num_params'] is not None else "N/A"
                model = r['model'] or "N/A"
                f.write(f"| {r['source_type']} | {model} | {r['representation']} | {r['macro_f1']:.4f} | {bits} | {params} |\n")
        else:
            f.write("No Pareto frontier could be computed (no rows with both bits and f1).\n")
        f.write("\n")


# ---------------------------------------------------------------------------
# Plotting (optional matplotlib)
# ---------------------------------------------------------------------------

def make_plots(out_dir: Path, rows: List[Dict], pareto_rows: List[Dict],
               best_rows: List[Dict]) -> None:
    try:
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors
    except Exception:
        return  # matplotlib unavailable — skip plots

    # Build color/shape maps
    models = sorted(set(r["model"] for r in rows if r["model"]))
    representations = sorted(set(r["representation"] for r in rows if r["representation"]))
    source_types = sorted(set(r["source_type"] for r in rows))

    model_color = {m: f"C{i}" for i, m in enumerate(models)}
    source_shape = {"single_node_batch": "o", "multinode_rd": "^"}

    # Helper to filter rows with bits and f1
    def has_bits_f1(r):
        return r["estimated_bits_per_window"] is not None and r["macro_f1"] is not None

    plotted = [r for r in rows if has_bits_f1(r)]
    pareto_plotted = [r for r in pareto_rows if has_bits_f1(r)]

    # 1. f1_vs_bits.png
    fig, ax = plt.subplots(figsize=(8, 5))
    x_vals, y_vals, colors, markers = [], [], [], []
    for r in plotted:
        x_vals.append(r["estimated_bits_per_window"])
        y_vals.append(r["macro_f1"])
        colors.append(model_color.get(r["model"], "gray"))
        markers.append(source_shape.get(r["source_type"], "o"))

    for marker, m in set(zip(markers, colors)):
        pass  # scatter handles this

    ax.scatter(x_vals, y_vals, c=colors, marker="o", alpha=0.7, s=40)
    if pareto_plotted:
        px = [r["estimated_bits_per_window"] for r in pareto_plotted]
        py = [r["macro_f1"] for r in pareto_plotted]
        ax.plot(px, py, "k--", linewidth=1.5, label="Pareto frontier", zorder=5)
        ax.scatter(px, py, c="none", edgecolors="black", s=80, zorder=6)
    ax.set_xlabel("Estimated bits per window")
    ax.set_ylabel("Macro F1")
    ax.set_title("F1 vs Bits")
    ax.set_xscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(str(out_dir / "f1_vs_bits.png"), dpi=150)
    plt.close(fig)

    # 2. f1_vs_params.png
    with_params = [r for r in rows if r["num_params"] is not None and r["macro_f1"] is not None]
    if with_params:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(
            [r["num_params"] for r in with_params],
            [r["macro_f1"] for r in with_params],
            c=[model_color.get(r["model"], "gray") for r in with_params],
            alpha=0.7,
            s=40,
        )
        ax.set_xlabel("Number of parameters")
        ax.set_ylabel("Macro F1")
        ax.set_title("F1 vs Model Size")
        ax.set_xscale("log")
        fig.tight_layout()
        fig.savefig(str(out_dir / "f1_vs_params.png"), dpi=150)
        plt.close(fig)

    # 3. representation_comparison.png
    rep_f1 = {}
    for r in rows:
        rep = r["representation"]
        if rep not in rep_f1:
            rep_f1[rep] = []
        rep_f1[rep].append(r["macro_f1"])

    if rep_f1:
        rep_names = sorted(rep_f1.keys())
        means = [np.mean(rep_f1[r]) for r in rep_names]
        stds = [np.std(rep_f1[r]) for r in rep_names]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(rep_names, means, yerr=stds, capsize=4, color="steelblue", alpha=0.8)
        ax.set_xlabel("Representation")
        ax.set_ylabel("Macro F1")
        ax.set_title("Fusion F1 by Representation")
        fig.tight_layout()
        fig.savefig(str(out_dir / "representation_comparison.png"), dpi=150)
        plt.close(fig)

    # 4. pareto_frontier.png
    if plotted and pareto_plotted:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(
            [r["estimated_bits_per_window"] for r in plotted],
            [r["macro_f1"] for r in plotted],
            c="lightgray", marker="o", alpha=0.5, s=30, label="All points"
        )
        px = [r["estimated_bits_per_window"] for r in pareto_plotted]
        py = [r["macro_f1"] for r in pareto_plotted]
        ax.plot(px, py, "b-", linewidth=2, label="Pareto frontier")
        ax.scatter(px, py, c="red", edgecolors="black", s=80, zorder=5, label="Pareto-optimal")
        ax.set_xlabel("Estimated bits per window")
        ax.set_ylabel("Macro F1")
        ax.set_title("Pareto Frontier")
        ax.set_xscale("log")
        ax.legend()
        fig.tight_layout()
        fig.savefig(str(out_dir / "pareto_frontier.png"), dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
# CSV writers
# ---------------------------------------------------------------------------

NORMALIZED_FIELDS = ["source_type", "model", "representation",
                     "estimated_bits_per_window", "macro_f1", "num_params"]
BEST_FIELDS = NORMALIZED_FIELDS
PARETO_FIELDS = NORMALIZED_FIELDS


def write_csv(path: Path, rows: List[Dict], fields: List[str]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fields})


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Phase 2.5 Pareto analysis CLI — reads Phase 2.4 and Phase 2.45 results, "
                    "computes Pareto frontier, outputs normalized CSVs, plots, and a markdown report."
    )
    p.add_argument(
        "--phase24",
        type=Path,
        default=None,
        help="Path to Phase 2.4 batch_summary.csv (auto-detected from file contents)",
    )
    p.add_argument(
        "--phase245",
        type=Path,
        default=None,
        help="Path to Phase 2.45 multinode_results.csv (auto-detected from file contents)",
    )
    p.add_argument(
        "--inputs",
        type=str,
        default=None,
        help="Comma-separated list of input files (auto-detects type for each)",
    )
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for analysis artifacts",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect input paths
    input_paths: List[Path] = []
    if args.inputs:
        for p in args.inputs.split(","):
            input_paths.append(Path(p.strip()))
    if args.phase24:
        input_paths.append(args.phase24)
    if args.phase245:
        input_paths.append(args.phase245)

    if not input_paths:
        sys.stderr.write("Error: no input files specified.\n")
        sys.exit(1)

    # Classify each input
    phase24_paths: List[Path] = []
    phase245_paths: List[Path] = []
    for p in input_paths:
        if detect_phase24(p):
            phase24_paths.append(p)
        elif detect_phase245(p):
            phase245_paths.append(p)
        else:
            sys.stderr.write(f"Warning: could not auto-detect file type for {p}, skipping.\n")

    # Normalize
    all_rows = normalize_all(
        phase24_path=phase24_paths[0] if phase24_paths else None,
        phase245_path=phase245_paths[0] if phase245_paths else None,
    )

    if not all_rows:
        sys.stderr.write("Warning: no rows produced from input files.\n")

    # Compute artifacts
    best_rows = compute_best_rows(all_rows)
    pareto_rows = compute_pareto_frontier(all_rows)

    # Write CSVs
    normalized_path = out_dir / "normalized_results.csv"
    best_path = out_dir / "best_by_macro_f1.csv"
    pareto_path = out_dir / "pareto_frontier.csv"

    write_csv(normalized_path, all_rows, NORMALIZED_FIELDS)
    write_csv(best_path, best_rows, BEST_FIELDS)
    write_csv(pareto_path, pareto_rows, PARETO_FIELDS)

    # Write markdown report
    write_report(out_dir, all_rows, pareto_rows, best_rows,
                 normalized_path, best_path, pareto_path)

    # Generate plots (optional matplotlib)
    make_plots(out_dir, all_rows, pareto_rows, best_rows)

    print(f"Phase 2.5 analysis complete. Output in: {out_dir}")
    print(f"  normalized_results.csv  — {len(all_rows)} rows")
    print(f"  best_by_macro_f1.csv   — {len(best_rows)} rows")
    print(f"  pareto_frontier.csv     — {len(pareto_rows)} rows")
    print(f"  analysis_report.md")


if __name__ == "__main__":
    main()