from datetime import date, timedelta
from random import Random

import pytest

from autorole.data.gas_catalogue import (
    CLASSES, day_assignment, parse_trial, require_value_access, select_trials,
)


def _entry(gas, day, minute=0):
    name = (f"WTD_upload/{gas}_100/L4/{day}12{minute:02d}_board_setPoint_500V_"
            f"fan_setPoint_060_mfc_setPoint_{gas}_100ppm_p7")
    return {"name": name, "compressed_size": 123, "uncompressed_size": 456, "crc32": 19}


def _days():
    found = {key: [] for key in ("FIT", "DEVELOPMENT", "CONFIRMATION")}
    day = date(2020, 1, 1)
    while min(map(len, found.values())) < 2:
        text = day.strftime("%Y%m%d")
        split = day_assignment(text)
        if len(found[split]) < 2:
            found[split].append(text)
        day += timedelta(days=1)
    return found


def _catalogue():
    return [_entry(gas, day, minute) for gas in CLASSES for days in _days().values()
            for day in days for minute in range(6)]


def test_fixed_dayhash_known_values_and_bad_calendar_days():
    # Independently recorded SHA256 prefix residues for these generated dates.
    import hashlib
    for day in ("20200101", "20200229", "20110606"):
        residue = int(hashlib.sha256(day.encode("ascii")).hexdigest()[:8], 16) % 10
        assert day_assignment(day) == ("FIT" if residue < 6 else "DEVELOPMENT" if residue < 8 else "CONFIRMATION")
    for day in ("20200230", "2020011", "２０２００１０１"):
        with pytest.raises(ValueError):
            day_assignment(day)


def test_roundrobin_selected_days_and_order_are_permutation_invariant():
    entries = _catalogue()
    first = select_trials(entries)
    Random(720).shuffle(entries)
    assert select_trials(entries) == first
    assert {split: len(rows) for split, rows in first["selected"].items()} == {
        "FIT": 60, "DEVELOPMENT": 30, "CONFIRMATION": 30}
    for split, rows in first["selected"].items():
        gas_rows = [r for r in rows if r["gas"] == CLASSES[0]]
        expected = _days()[split]
        assert [r["recorded_day"] for r in gas_rows[:2]] == expected
    all_days = {s: {r["recorded_day"] for r in rows} for s, rows in first["selected"].items()}
    assert not (all_days["FIT"] & all_days["DEVELOPMENT"] | all_days["FIT"] & all_days["CONFIRMATION"])


def test_confirmation_and_unselected_members_cannot_pass_value_guard():
    selected = select_trials(_catalogue())
    assert require_value_access(selected, selected["selected"]["FIT"][0]["name"])["split"] == "FIT"
    for name in (selected["selected"]["CONFIRMATION"][0]["name"], "not_selected"):
        with pytest.raises(ValueError, match="sealed"):
            require_value_access(selected, name)
    from copy import deepcopy
    tampered = deepcopy(selected)
    row = tampered["selected"]["CONFIRMATION"][0]
    tampered["selected"]["FIT"].append(row)
    with pytest.raises(ValueError, match="sealed"):
        require_value_access(tampered, row["name"])


def test_selected_day_failure_and_no_oversize_replacement():
    days = _days()
    entries = [entry for entry in _catalogue() if not (parse_trial(entry)["gas"] == CLASSES[0]
               and parse_trial(entry)["recorded_day"] == days["FIT"][1])]
    with pytest.raises(ValueError, match="two independent"):
        select_trials(entries)
    entries = _catalogue()
    first = select_trials(entries)["selected"]["FIT"][0]["name"]
    next(e for e in entries if e["name"] == first)["uncompressed_size"] = (16 << 20) + 1
    with pytest.raises(ValueError, match="no replacement"):
        select_trials(entries)


def test_bad_measurement_names_not_silently_excluded_and_duplicates_rejected():
    entry = _entry("CO", "20200101")
    entry["name"] = entry["name"].replace("CO_100ppm", "Methane_100ppm")
    with pytest.raises(ValueError):
        parse_trial(entry)
    entry = _entry("CO", "20200101")
    with pytest.raises(ValueError, match="duplicate"):
        select_trials([entry, entry])
    assert parse_trial({"name": "WTD_upload/README.txt"}) is None
