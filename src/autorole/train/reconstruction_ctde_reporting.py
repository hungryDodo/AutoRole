"""Strict aggregation for the frozen reconstruction-CTDE feasibility matrix."""

from __future__ import annotations

import math
import statistics
from typing import Mapping, Sequence


def _metric(evaluations: Mapping, name: str) -> tuple[float, float]:
    row = evaluations.get(name)
    if not isinstance(row, Mapping):
        raise ValueError(f"reconstruction CTDE report lacks {name}")
    rmse = float(row.get("rmse", float("nan")))
    energy = float(row.get("normalized_realized_energy", float("nan")))
    if not math.isfinite(rmse) or rmse < 0 or not math.isfinite(energy) or energy < 0:
        raise ValueError("reconstruction CTDE metrics must be finite and non-negative")
    if row.get("split") != "val" or row.get("held_out_test_consulted") is not False:
        raise ValueError("reconstruction CTDE aggregation is validation-only")
    return rmse, energy


def _stats(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": float(statistics.mean(values)),
        "sample_sd": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
    }


def summarize_reconstruction_ctde(
    reports: Sequence[tuple[str, str, Mapping]],
    *,
    contract_sha256: str,
    expected_seeds: Sequence[int],
    expected_coefficients: Sequence[float],
    rmse_noninferiority_margin: float,
    minimum_seed_wins: int,
) -> dict:
    expected = {
        (int(seed), float(coefficient))
        for seed in expected_seeds
        for coefficient in expected_coefficients
    }
    if len(reports) != len(expected):
        raise ValueError("reconstruction CTDE summary requires the complete frozen matrix")
    if not 0 <= rmse_noninferiority_margin < 1:
        raise ValueError("RMSE noninferiority margin must be in [0, 1)")
    if not 1 <= minimum_seed_wins <= len(expected_seeds):
        raise ValueError("minimum_seed_wins is outside the seed budget")
    seen = set()
    processed = set()
    rows = []
    sources = []
    for path, sha256, payload in reports:
        if payload.get("contract_sha256") != contract_sha256:
            raise ValueError("reconstruction CTDE report uses a different contract")
        if payload.get("held_out_test_consulted") is not False:
            raise ValueError("reconstruction CTDE report consulted test")
        seed = int(payload["seed"])
        coefficient = float(payload["resource_coefficient"])
        identity = (seed, coefficient)
        if identity not in expected or identity in seen:
            raise ValueError("reconstruction CTDE report has an unexpected/duplicate arm")
        seen.add(identity)
        processed.add(str(payload.get("processed_fingerprint")))
        result = payload.get("result")
        if not isinstance(result, Mapping) or result.get("held_out_test_consulted") is not False:
            raise ValueError("reconstruction CTDE result contract is missing")
        evaluations = result.get("evaluations")
        if not isinstance(evaluations, Mapping):
            raise ValueError("reconstruction CTDE evaluations are missing")
        required = (
            "initial_policy",
            "final_policy",
            "all_on",
            "fixed_half",
            "forced_local_only",
        )
        schedule_hashes = {
            str(evaluations[name].get("schedule_sha256")) for name in required
        }
        if len(schedule_hashes) != 1 or next(iter(schedule_hashes)) in {"", "None"}:
            raise ValueError("reconstruction CTDE baselines are not schedule-paired")
        initial_rmse, initial_energy = _metric(evaluations, "initial_policy")
        final_rmse, final_energy = _metric(evaluations, "final_policy")
        all_on_rmse, all_on_energy = _metric(evaluations, "all_on")
        fixed_rmse, fixed_energy = _metric(evaluations, "fixed_half")
        local_rmse, local_energy = _metric(evaluations, "forced_local_only")
        noninferior = final_rmse <= all_on_rmse * (1.0 + rmse_noninferiority_margin)
        energy_win = final_energy < all_on_energy
        final_dominates_initial = (
            final_rmse <= initial_rmse
            and final_energy <= initial_energy
            and (final_rmse < initial_rmse or final_energy < initial_energy)
        )
        initial_dominates_final = (
            initial_rmse <= final_rmse
            and initial_energy <= final_energy
            and (initial_rmse < final_rmse or initial_energy < final_energy)
        )
        rows.append(
            {
                "seed": seed,
                "resource_coefficient": coefficient,
                "schedule_sha256": next(iter(schedule_hashes)),
                "initial": {"rmse": initial_rmse, "energy": initial_energy},
                "final": {"rmse": final_rmse, "energy": final_energy},
                "all_on": {"rmse": all_on_rmse, "energy": all_on_energy},
                "fixed_half": {"rmse": fixed_rmse, "energy": fixed_energy},
                "forced_local_only": {"rmse": local_rmse, "energy": local_energy},
                "final_vs_all_on_noninferior": noninferior,
                "final_vs_all_on_energy_win": energy_win,
                "deployment_gate_win": noninferior and energy_win,
                "final_dominates_initial": final_dominates_initial,
                "initial_dominates_final": initial_dominates_final,
            }
        )
        sources.append({"path": path, "sha256": sha256, "seed": seed, "coefficient": coefficient})
    if seen != expected or len(processed) != 1:
        raise ValueError("reconstruction CTDE matrix/data provenance is incomplete")

    coefficient_summaries = []
    for coefficient in expected_coefficients:
        group = sorted(
            (row for row in rows if row["resource_coefficient"] == float(coefficient)),
            key=lambda row: row["seed"],
        )
        wins = sum(row["deployment_gate_win"] for row in group)
        coefficient_summaries.append(
            {
                "resource_coefficient": float(coefficient),
                "seed_count": len(group),
                "deployment_gate_wins": wins,
                "deployment_gate_passes": wins >= minimum_seed_wins,
                "final_rmse": _stats([row["final"]["rmse"] for row in group]),
                "final_energy": _stats([row["final"]["energy"] for row in group]),
                "initial_to_final_rmse_delta": _stats(
                    [row["final"]["rmse"] - row["initial"]["rmse"] for row in group]
                ),
                "initial_to_final_energy_delta": _stats(
                    [row["final"]["energy"] - row["initial"]["energy"] for row in group]
                ),
                "final_dominates_initial_count": sum(
                    row["final_dominates_initial"] for row in group
                ),
                "initial_dominates_final_count": sum(
                    row["initial_dominates_final"] for row in group
                ),
            }
        )
    by_identity = {(row["seed"], row["resource_coefficient"]): row for row in rows}
    low, high = sorted(float(value) for value in expected_coefficients)
    paired = []
    for seed in expected_seeds:
        baseline, penalized = by_identity[(int(seed), low)], by_identity[(int(seed), high)]
        paired.append(
            {
                "seed": int(seed),
                "rmse_delta_high_minus_low": penalized["final"]["rmse"]
                - baseline["final"]["rmse"],
                "energy_delta_high_minus_low": penalized["final"]["energy"]
                - baseline["final"]["energy"],
            }
        )
    deployment_pass = all(row["deployment_gate_passes"] for row in coefficient_summaries)
    learned_improvement = any(
        row["final_dominates_initial_count"] >= minimum_seed_wins
        for row in coefficient_summaries
    )
    return {
        "schema": "autorole.reconstruction-ctde-summary",
        "schema_version": 1,
        "paper_eligible": False,
        "contract_sha256": contract_sha256,
        "processed_fingerprint": next(iter(processed)),
        "rmse_noninferiority_margin": rmse_noninferiority_margin,
        "minimum_seed_wins": minimum_seed_wins,
        "sources": sorted(sources, key=lambda row: (row["seed"], row["coefficient"])),
        "runs": sorted(rows, key=lambda row: (row["seed"], row["resource_coefficient"])),
        "coefficients": coefficient_summaries,
        "paired_penalty_effect": paired,
        "decision": {
            "deployment_gate_passes": deployment_pass,
            "ppo_learning_mechanism_passes": learned_improvement,
            "disposition": (
                "retain_warm_start_gate_baseline_redesign_ppo_credit"
                if deployment_pass and not learned_improvement
                else "continue_predeclared_route"
                if deployment_pass
                else "reject_reconstruction_ctde_reconnect"
            ),
        },
    }


__all__ = ["summarize_reconstruction_ctde"]
