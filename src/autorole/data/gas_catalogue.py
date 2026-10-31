"""Metadata-only selection for the frozen UCI251 pilot; no member I/O."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import PurePosixPath
import re


CLASSES = ("Acetaldehyde", "Acetone", "Ammonia", "Benzene", "Butanol",
           "CO", "Ethylene", "Methane", "Methanol", "Toluene")
COUNTS = {"FIT": 6, "DEVELOPMENT": 3, "CONFIRMATION": 3}
MAX_MEMBER_BYTES = 16 << 20
_RECORD = re.compile(
    r"WTD_upload/(?P<folder>[A-Za-z]+)_(?P<folder_ppm>[0-9]+(?:\.[0-9]+)?)/"
    r"L(?P<line>[1-6])/(?P<stamp>[0-9]{12})_board_setPoint_"
    r"(?P<heater>400|450|500|550|600)V_fan_setPoint_(?P<fan>000|060|100)_"
    r"mfc_setPoint_(?P<gas>[A-Za-z]+)_(?P<ppm>[0-9]+(?:\.[0-9]+)?)ppm_p(?P<point>[0-9]+)"
)


def day_assignment(day: str) -> str:
    if not isinstance(day, str) or not re.fullmatch(r"[0-9]{8}", day):
        raise ValueError("day must be the recorded ASCII YYYYMMDD")
    datetime.strptime(day, "%Y%m%d")
    bucket = int(hashlib.sha256(day.encode("ascii")).hexdigest()[:8], 16) % 10
    return "FIT" if bucket <= 5 else "DEVELOPMENT" if bucket <= 7 else "CONFIRMATION"


def parse_trial(entry: dict) -> dict | None:
    """Parse documented filename fields only; do not infer clocks or geometry.

    Non-measurement names are retained as exclusions by ``select_trials``.
    A name containing the measurement marker must satisfy the whole contract.
    """
    name = entry.get("name")
    if (not isinstance(name, str) or not name or name.startswith("/")
            or ".." in PurePosixPath(name).parts or "\\" in name or "\x00" in name):
        raise ValueError("unsafe catalogue member name")
    if "_board_setPoint_" not in name:
        return None
    match = _RECORD.fullmatch(name)
    if match is None:
        raise ValueError(f"measurement filename does not match frozen metadata contract: {name}")
    fields = match.groupdict()
    if fields["gas"] not in CLASSES or fields["folder"] != fields["gas"]:
        raise ValueError("filename and folder gas labels disagree or are unknown")
    # Compare decimal strings without float concentration rounding.
    from decimal import Decimal
    if Decimal(fields["ppm"]) != Decimal(fields["folder_ppm"]):
        raise ValueError("filename and folder concentration disagree")
    datetime.strptime(fields["stamp"], "%Y%m%d%H%M")
    for key in ("compressed_size", "uncompressed_size", "crc32"):
        value = entry.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"invalid catalogue {key}")
    if entry["crc32"] > 0xffffffff or entry["uncompressed_size"] == 0:
        raise ValueError("invalid CRC or empty measurement member")
    return {"name": name, "gas": fields["gas"], "class_id": CLASSES.index(fields["gas"]),
            "recorded_day": fields["stamp"][:8], "recorded_stamp": fields["stamp"],
            "split": day_assignment(fields["stamp"][:8]), "line": int(fields["line"]),
            "heater_code": int(fields["heater"]), "fan_code": fields["fan"],
            "point_code": fields["point"], "nominal_ppm": fields["ppm"],
            **{key: entry[key] for key in ("compressed_size", "uncompressed_size", "crc32")}}


def _round_robin(trials: list[dict], count: int) -> list[dict]:
    days = defaultdict(list)
    for trial in trials:
        days[trial["recorded_day"]].append(trial)
    for rows in days.values():
        rows.sort(key=lambda row: row["name"])
    result = []
    while len(result) < count:
        advanced = False
        for day in sorted(days):
            if days[day] and len(result) < count:
                result.append(days[day].pop(0))
                advanced = True
        if not advanced:
            raise ValueError("insufficient complete metadata trials for frozen count")
    return result


def select_trials(entries: list[dict]) -> dict:
    """Freeze all120 member identities before FIT/development values exist."""
    names, trials, excluded = set(), [], []
    for entry in entries:
        name = entry.get("name")
        if name in names:
            raise ValueError("duplicate catalogue name")
        names.add(name)
        trial = parse_trial(entry)
        if trial is None:
            excluded.append({"name": name, "reason": "not_measurement_naming_pattern"})
        else:
            trials.append(trial)
    selected = {split: [] for split in COUNTS}
    for split, count in COUNTS.items():
        for gas in CLASSES:
            rows = _round_robin([r for r in trials if r["split"] == split and r["gas"] == gas], count)
            if len({r["recorded_day"] for r in rows}) < 2:
                raise ValueError("selected trials have fewer than two independent recorded days")
            if any(r["uncompressed_size"] > MAX_MEMBER_BYTES for r in rows):
                raise ValueError("selected member exceeds the frozen size cap; no replacement")
            selected[split].extend(rows)
    day_sets = {split: {r["recorded_day"] for r in rows} for split, rows in selected.items()}
    if any(day_sets[a] & day_sets[b] for a in day_sets for b in day_sets if a != b):
        raise AssertionError("calendar day crosses split boundary")
    digest = hashlib.sha256(json.dumps(selected, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"schema": "autorole.gas-metadata-selection.v1", "complete": True,
            "selected": selected, "selection_sha256": digest,
            "available_measurement_trials": len(trials),
            "excluded_nonmeasurement": sorted(excluded, key=lambda row: row["name"]),
            "member_bodies_opened": 0, "confirmation_value_access": False}


def require_value_access(selection: dict, name: str) -> dict:
    """Permit only preselected FIT/development identities, never confirmation."""
    selected = selection.get("selected", {})
    digest = hashlib.sha256(json.dumps(selected, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if (selection.get("schema") != "autorole.gas-metadata-selection.v1"
            or selection.get("complete") is not True or digest != selection.get("selection_sha256")):
        raise ValueError("metadata selection identity changed; confirmation remains sealed")
    for split in ("FIT", "DEVELOPMENT"):
        for row in selected.get(split, []):
            if row["name"] == name:
                parsed = parse_trial(row)
                if parsed is None or parsed["split"] != split or row["split"] != split:
                    raise ValueError("member split disagrees with filename day; confirmation remains sealed")
                return dict(row)
    raise ValueError("member is not selected FIT/development; confirmation remains sealed")
