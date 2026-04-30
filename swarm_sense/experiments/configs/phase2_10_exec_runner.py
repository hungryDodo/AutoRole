"""Phase 2.10 execution runner — executes the sweep matrix."""
import subprocess, sys, json, yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NPZ = "/tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz"

def run_mlconfig(cfg: dict, out_dir: Path) -> dict:
    """Execute a single multinode config, return results."""
    cmd = [
        sys.executable, "-m",
        "swarm_sense.experiments.representation_rate_distortion.multinode",
        "--data", NPZ,
        "--model", cfg["model"],
        "--num-nodes", str(cfg.get("num_nodes", 3)),
        "--epochs", str(cfg["epochs"]),
        "--representations", cfg["representation"],
        "--bits", str(cfg.get("bits", 4)),
        "--top-k", str(cfg["top_k"]),
        "--out", str(out_dir),
        "--num-classes", str(cfg.get("num_classes", 12)),
        "--normalize", cfg.get("normalize", "zscore"),
        "--split-mode", cfg.get("split_mode", "window_random"),
        "--class-weight", cfg.get("class_weight", "none"),
        "--seed", str(cfg.get("seed", 0)),
        "--execute",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr[:500]}

def main():
    config_path = Path(__file__).parent / "phase2_10_pamap2_stable_rd.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    all_results = []

    # Stage 1: MLP
    stage1_dir = Path("/tmp/phase2_10_pamap2_stable_rd_exec")
    stage1_dir.mkdir(parents=True, exist_ok=True)

    for i, run in enumerate(config["stage1"]["runs"]):
        cfg = {**config["stage1"], **run}
        out_dir = stage1_dir / f"run_{i:02d}_{cfg['representation']}_k{cfg['top_k']}_e{cfg['epochs']}_b{cfg['bits']}"
        out_dir.mkdir(parents=True, exist_ok=True)
        r = run_mlconfig(cfg, out_dir)
        all_results.append({"stage": "stage1", "run": i, "config": cfg, "result": r})
        print(f"Stage1 run {i:02d}: {'OK' if r['returncode']==0 else 'FAIL'}")

    # Stage 2: DS-CNN
    stage2_dir = Path("/tmp/phase2_10_dscnn_stable_rd_exec")
    stage2_dir.mkdir(parents=True, exist_ok=True)

    for i, run in enumerate(config["stage2"]["runs"]):
        cfg = {**config["stage2"], **run}
        out_dir = stage2_dir / f"run_{i:02d}_{cfg['representation']}_k{cfg['top_k']}_e{cfg['epochs']}_b{cfg['bits']}"
        out_dir.mkdir(parents=True, exist_ok=True)
        r = run_mlconfig(cfg, out_dir)
        all_results.append({"stage": "stage2", "run": i, "config": cfg, "result": r})
        print(f"Stage2 run {i:02d}: {'OK' if r['returncode']==0 else 'FAIL'}")

    # Stage 3: subject_disjoint probe
    stage3_dir = Path("/tmp/phase2_10_subject_disjoint_probe")
    stage3_dir.mkdir(parents=True, exist_ok=True)

    for i, run in enumerate(config["stage3"]["runs"]):
        cfg = {**config["stage3"], **run}
        out_dir = stage3_dir / f"run_{i:02d}_{cfg['representation']}_k{cfg['top_k']}_e{cfg['epochs']}_b{cfg['bits']}"
        out_dir.mkdir(parents=True, exist_ok=True)
        r = run_mlconfig(cfg, out_dir)
        all_results.append({"stage": "stage3", "run": i, "config": cfg, "result": r})
        print(f"Stage3 run {i:02d}: {'OK' if r['returncode']==0 else 'FAIL'}")

    # Aggregate results into CSV
    import csv, json
    rows = []
    for res in all_results:
        if res["result"]["returncode"] == 0:
            csv_path = Path(res["result"]["stdout"].split()[-1].strip())
            if csv_path.exists():
                with csv_path.open() as f:
                    for row in csv.DictReader(f):
                        row["stage"] = res["stage"]
                        row["epochs"] = res["config"]["epochs"]
                        rows.append(row)

    # Write combined CSV
    out_csv = stage1_dir.parent / "phase2_10_all_results.csv"
    if rows:
        with out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    print(f"\nTotal runs: {len(all_results)}")
    print(f"Successful: {sum(1 for r in all_results if r['result']['returncode']==0)}")
    print(f"Results: {out_csv}")

if __name__ == "__main__":
    main()