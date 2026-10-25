"""Prospective recording-cohort selection from authorized clock metadata only."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, localcontext
from typing import Any

METADATA_KEYS = {"station_id", "year", "month", "day", "hour", "minute", "second", "epoch_seconds", "source_line"}
BINS_PER_DAY = 144


class SearchBudgetExceeded(RuntimeError):
    """No maximum-cardinality claim is valid after this exception."""


def clock_coverage(rows_by_station: dict[int, list[dict]]) -> dict[str, Any]:
    """Use fixed 600 s source-calendar windows, without sorting or deduplication.

    Calendar/epoch offsets are diagnostics, not an asserted timezone. Reversals,
    conflicting repeated labels, or changing within-day offsets make the affected
    station-day ineligible. Identical repeated metadata remains in the diagnostics;
    repetition cannot create additional occupied bins.
    """
    masks, ambiguous, diagnostics = {}, {}, {}
    for station, rows in sorted(rows_by_station.items()):
        days: dict[str, int] = {}
        bad: set[str] = set()
        offsets: dict[str, set[Decimal]] = {}
        labels: dict[tuple, Decimal] = {}
        prior = None
        repeats = reversals = conflicts = 0
        for row in rows:
            if set(row) != METADATA_KEYS or row["station_id"] != station:
                raise ValueError("coverage accepts only the eight-column clock layout")
            second, epoch = Decimal(row["second"]), Decimal(row["epoch_seconds"])
            if not second.is_finite() or not epoch.is_finite() or not 0 <= second < 60:
                raise ValueError("invalid clock metadata")
            instant = datetime(row["year"], row["month"], row["day"], row["hour"], row["minute"], tzinfo=timezone.utc)
            day = instant.date().isoformat()
            key = (row["year"], row["month"], row["day"], row["hour"], row["minute"], second)
            with localcontext() as context:
                context.prec = 128
                offset = epoch - (Decimal(int(instant.timestamp())) + second)
            offsets.setdefault(day, set()).add(offset)
            if key in labels:
                repeats += 1
                if labels[key] != epoch:
                    conflicts += 1
                    bad.add(day)
            labels[key] = epoch
            if prior is not None and (key < prior[0] or epoch < prior[1]):
                reversals += 1
                bad.update((prior[2], day))
            prior = key, epoch, day
            slot = row["hour"] * 6 + row["minute"] // 10
            days[day] = days.get(day, 0) | (1 << slot)
        bad.update(day for day, values in offsets.items() if len(values) > 1)
        masks[str(station)] = {day: hex(mask) for day, mask in sorted(days.items())}
        ambiguous[str(station)] = sorted(bad)
        diagnostics[str(station)] = {"rows": len(rows), "repeated_calendar_labels": repeats,
                                     "conflicting_calendar_labels": conflicts, "raw_order_reversals": reversals,
                                     "calendar_epoch_offsets_by_day": {day: sorted(map(str, values)) for day, values in sorted(offsets.items())}}
    return {"bin_seconds": 600, "bins_per_day": BINS_PER_DAY, "origin": "source_calendar_00:00",
            "station_date_masks": masks, "ambiguous_station_dates": ambiguous, "diagnostics": diagnostics,
            "weather_values_parsed": False, "physical_availability_verified": False}


def best_cohort_for_window(coverage: dict, start: str, *, days: int = 14,
                           minimum_nodes: int = 16, required_bins: int = 116,
                           maximum_search_nodes: int = 1_000_000) -> dict:
    """Exhaustive monotone branch-and-bound; never return a partial maximum.

    Coverage is joint on every predefined day. A member failing individually
    cannot belong to a qualifying cohort, and adding a member cannot improve
    joint coverage. These are the only scientific pruning assumptions.
    """
    bins = coverage["bins_per_day"]
    if not 1 <= required_bins <= bins or days < 1 or minimum_nodes < 1 or maximum_search_nodes < 1:
        raise ValueError("invalid cohort rule")
    first = date.fromisoformat(start)
    dates = [(first + timedelta(days=i)).isoformat() for i in range(days)]
    full = (1 << bins) - 1
    candidates = []
    for key, raw_days in sorted(coverage["station_date_masks"].items(), key=lambda item: int(item[0])):
        masks = tuple(int(raw_days.get(day, "0x0"), 16) for day in dates)
        if any(mask < 0 or mask & ~full for mask in masks):
            raise ValueError("mask outside predefined day")
        bad = set(coverage["ambiguous_station_dates"].get(key, []))
        if not bad.intersection(dates) and all(mask.bit_count() >= required_bins for mask in masks):
            candidates.append((int(key), masks))
    best: tuple[int, ...] = ()
    best_masks: tuple[int, ...] = ()
    visited = 0

    def visit(position: int, chosen: tuple[int, ...], joint: tuple[int, ...]) -> None:
        nonlocal best, best_masks, visited
        visited += 1
        if visited > maximum_search_nodes:
            raise SearchBudgetExceeded("cohort search incomplete; no source rejection or maximum claim")
        if len(chosen) + len(candidates) - position < max(minimum_nodes, len(best)):
            return
        if len(chosen) >= minimum_nodes and (len(chosen) > len(best) or (len(chosen) == len(best) and chosen < best)):
            best, best_masks = chosen, joint
        if position == len(candidates):
            return
        station, observed = candidates[position]
        combined = tuple(a & b for a, b in zip(joint, observed, strict=True))
        if all(mask.bit_count() >= required_bins for mask in combined):
            visit(position + 1, chosen + (station,), combined)
        visit(position + 1, chosen, joint)

    visit(0, (), (full,) * days)
    return {"complete": True, "start": start, "dates": dates, "cohort_ids": list(best),
            "qualifies": bool(best), "minimum_nodes": minimum_nodes, "required_joint_bins_per_day": required_bins,
            "daily_joint_bins": [mask.bit_count() for mask in best_masks], "search_nodes": visited,
            "maximum_cardinality_verified": True, "tie_break": "lexicographically_smallest_sorted_IDs"}


def choose_window(results: list[dict]) -> dict | None:
    """Caller must supply every prospective window's completed search result."""
    if any(not item.get("complete") or not item.get("maximum_cardinality_verified") for item in results):
        raise ValueError("all window searches must be complete")
    eligible = [item for item in results if item["qualifies"]]
    return min(eligible, key=lambda item: (-len(item["cohort_ids"]), item["start"], item["cohort_ids"])) if eligible else None
