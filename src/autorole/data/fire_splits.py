from __future__ import annotations

import numpy as np
import pandas as pd

from autorole.data.types import SplitInfo


def time_group_map(
    df: pd.DataFrame,
    group_column: str | None,
    group_aliases: tuple[tuple[str, str], ...],
) -> dict[str, str]:
    if group_column is not None:
        values = df[group_column].astype("string").replace(dict(group_aliases))
        inactive = values.isna() | values.str.lower().isin({"background", "nan"})
        active = values.mask(inactive)
        grouped = active.groupby(df["_time_key"], sort=True)
        base_by_time = grouped.first()
        conflicts = grouped.nunique(dropna=True)
        for time_key in conflicts[conflicts > 1].index:
            unique = sorted(active[df["_time_key"] == time_key].dropna().unique())
            base_by_time.loc[time_key] = "|".join(unique)
        base_by_time = base_by_time.fillna("background").astype(str)
        base_by_time = base_by_time.where(
            base_by_time == "background", "event:" + base_by_time
        )
        ordered = base_by_time.rename("_base").reset_index()
        base = ordered["_base"]
    else:
        ordered = df.sort_values("_time_key").drop_duplicates("_time_key")
        label_column = next(
            (column for column in ("scenario_label", "progress_label") if column in df.columns),
            None,
        )
        base = (
            ordered[label_column].astype("string").fillna("background").astype(str)
            if label_column is not None
            else pd.Series("unsegmented", index=ordered.index)
        )
    segment = base.ne(base.shift()).cumsum().astype(str)
    groups = base + ":segment_" + segment
    return dict(zip(ordered["_time_key"].astype(str), groups.astype(str)))


def _partition_groups(groups: list[str]) -> dict[str, list[str]]:
    train_end = min(max(1, int(len(groups) * 0.7)), len(groups) - 2)
    val_end = min(max(train_end + 1, int(len(groups) * 0.85)), len(groups) - 1)
    return {
        "train": groups[:train_end],
        "val": groups[train_end:val_end],
        "test": groups[val_end:],
    }


def binary_group_split(
    time_groups: list[str], time_positive: np.ndarray
) -> tuple[SplitInfo, dict[str, list[str]], str]:
    groups = list(dict.fromkeys(time_groups))
    if len(groups) < 3:
        raise ValueError("grouped fire-series split requires at least three complete groups")
    group_positive = {
        group: bool(np.asarray(time_positive)[np.asarray(time_groups) == group].any())
        for group in groups
    }
    positives = [group for group in groups if group_positive[group]]
    negatives = [group for group in groups if not group_positive[group]]
    if len(positives) >= 3 and len(negatives) >= 3:
        positive_sets = _partition_groups(positives)
        negative_sets = _partition_groups(negatives)
        group_sets = {
            name: [
                group
                for group in groups
                if group in set(positive_sets[name] + negative_sets[name])
            ]
            for name in ("train", "val", "test")
        }
        strategy = "binary_stratified_complete_groups"
    else:
        group_sets = _partition_groups(groups)
        strategy = "contiguous_complete_groups_debug_fallback"
    arrays = {
        name: np.asarray(
            [index for index, group in enumerate(time_groups) if group in selected],
            dtype=np.int64,
        )
        for name, selected in group_sets.items()
    }
    return SplitInfo(**arrays), group_sets, strategy


def scenario_run_split(
    time_groups: list[str],
    group_scenarios: dict[str, str],
    time_positive: np.ndarray,
    fold: int,
) -> tuple[SplitInfo, dict[str, list[str]], str]:
    if fold not in {0, 1, 2}:
        raise ValueError("scenario-run split fold must be 0, 1, or 2")
    groups = list(dict.fromkeys(time_groups))
    positive_by_group = {
        group: bool(np.asarray(time_positive)[np.asarray(time_groups) == group].any())
        for group in groups
    }
    event_groups: dict[str, list[str]] = {}
    for group in groups:
        scenario = group_scenarios.get(group, "Background")
        if scenario.lower() != "background":
            event_groups.setdefault(scenario, []).append(group)
    assignments: dict[str, str] = {}
    for runs in event_groups.values():
        if len(runs) == 1:
            assignments[runs[0]] = "test"
            continue
        if len(runs) == 2:
            assignments[runs[fold % 2]] = "test"
            assignments[runs[(fold + 1) % 2]] = "val"
            continue
        for occurrence, group in enumerate(runs):
            bucket = occurrence % 3
            if bucket == fold:
                assignments[group] = "test"
            elif bucket == (fold + 1) % 3:
                assignments[group] = "val"
            else:
                assignments[group] = "train"
    previous_event_split = "train"
    for index, group in enumerate(groups):
        if group in assignments:
            previous_event_split = assignments[group]
            continue
        following = next(
            (
                assignments[candidate]
                for candidate in groups[index + 1 :]
                if candidate in assignments
            ),
            previous_event_split,
        )
        assignments[group] = following
    group_sets = {
        name: [group for group in groups if assignments[group] == name]
        for name in ("train", "val", "test")
    }
    arrays = {
        name: np.asarray(
            [index for index, group in enumerate(time_groups) if group in selected],
            dtype=np.int64,
        )
        for name, selected in group_sets.items()
    }
    for name, indices in arrays.items():
        selected_labels = np.asarray(time_positive)[indices]
        if not selected_labels.any() or selected_labels.all():
            raise ValueError(
                f"scenario-run split {name} must contain positive and negative time steps"
            )
    positive_scenarios = {
        group_scenarios[group]
        for group in groups
        if positive_by_group[group]
    }
    for name in ("val", "test"):
        covered = {
            group_scenarios[group]
            for group in group_sets[name]
            if positive_by_group[group]
        }
        if covered != positive_scenarios:
            raise ValueError(
                f"scenario-run split {name} lacks fire scenarios: "
                f"{sorted(positive_scenarios - covered)}"
            )
    return SplitInfo(**arrays), group_sets, f"scenario_run_grouped_fold_{fold}"


__all__ = ["binary_group_split", "scenario_run_split", "time_group_map"]
