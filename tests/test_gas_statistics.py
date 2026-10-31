from copy import deepcopy

import numpy as np
import pytest

from autorole.models.gas_statistics import paired_day_bootstrap, summarize_trials


def _rows(shared_days=True):
    rows = []
    for arm in ("FULL", "CANDIDATE"):
        for seed in range(3):
            for label in range(10):
                for repeat in range(2):
                    confusion = np.zeros((10, 10), dtype=np.int64)
                    confusion[label, label] = 60
                    rows.append({"arm": arm, "seed": seed, "trial_id": f"{label}:{repeat}",
                                 "label": label, "day": f"2020{1 if shared_days else label+1:02d}{repeat+1:02d}",
                                 "nll_nats": 1 + label / 10 - (.25 if arm == "CANDIDATE" else 0),
                                 "accuracy": 1., "confusion": confusion.tolist(),
                                 "conditions": {"fan": repeat + 1}})
    return rows


def test_constant_paired_effect_shared_days_and_frozen_exact_draws():
    result = paired_day_bootstrap(_rows(), "CANDIDATE")
    assert result["draws"] == 2000 and result["seed"] == 20261031
    assert result["unavailable_draws"] == 0 and result["complete_class_draws"] == 2000
    assert all(len(row) == 2 for row in result["draw_day_indices"])
    assert {tuple(row) for row in result["draw_day_indices"]} == {(0, 0), (0, 1), (1, 0), (1, 1)}
    effect = result["metrics"]["delta_nll_nats"]
    assert effect["point"] == pytest.approx(-.25)
    assert effect["draw_values"] == pytest.approx([-.25] * 2000)
    assert effect["fixed_target_exploratory_interval"] == pytest.approx([-.25, -.25])
    assert result["population_confirmation"] is False and not result["DEVELOPMENT_selection_uncertainty_accounted"]


def test_missing_class_draws_are_retained_without_redraw_or_silent_renormalization():
    result = paired_day_bootstrap(_rows(shared_days=False), "CANDIDATE")
    assert result["unavailable_draws"] > 0 and result["complete_class_draws"] > 0
    assert result["unavailable_draws"] + result["complete_class_draws"] == 2000
    for mask, value in zip(result["class_presence_masks"], result["metrics"]["delta_nll_nats"]["draw_values"]):
        assert (value is None) == (not all(mask))
    assert result["metrics"]["delta_nll_nats"]["fixed_target_exploratory_interval"] is None
    assert result["metrics"]["delta_nll_nats"]["quantile_scope"] == "conditional_on_all10classes_descriptive_only"


def test_trial_class_seed_weighting_macroF1_and_complete_breakdowns():
    rows = _rows()
    for row in rows:
        if row["arm"] == "CANDIDATE" and row["seed"] == 0 and row["label"] == 0:
            row["confusion"][0][0] = 0; row["confusion"][0][1] = 60; row["accuracy"] = 0
    for row in list(rows):
        if row["label"] == 0:
            extra = deepcopy(row); extra["trial_id"] += "extra"; rows.append(extra)
    result = summarize_trials(rows)["arms"]["CANDIDATE"]
    assert result["overall"]["accuracy"] == pytest.approx((.9 + 1 + 1) / 3)
    assert result["overall"]["macro_f1"] == pytest.approx(((8 + 2/3) / 10 + 2) / 3)
    assert result["overall"]["nll_nats"] == pytest.approx(1.2)
    assert len(result["by_seed"]) == 3 and len(result["by_gas"]) == 10 and len(result["by_day"]) == 2
    assert len(result["by_condition"]["fan"]) == 2
    assert result["by_gas"][0]["class_scope"] == "present_true_classes_subset"


def test_scalar_day_multiplicity_reference_not_trial_or_tick_bootstrap():
    rows = _rows()
    # All day2 effects differ from day1, making duplicate day draws observable.
    for row in rows:
        if row["arm"] == "CANDIDATE" and row["day"] == "20200102": row["nll_nats"] += .2
    result = paired_day_bootstrap(list(reversed(rows)), "CANDIDATE")
    grouped = {(arm, seed, label, day): [r for r in rows if (r["arm"],r["seed"],r["label"],r["day"]) == (arm,seed,label,day)]
               for arm in ("FULL","CANDIDATE") for seed in range(3) for label in range(10) for day in result["days"]}
    generator = np.random.Generator(np.random.PCG64(20261031))
    draws = generator.integers(0,2,size=(2000,2)).tolist()
    assert result["draw_day_indices"] == draws
    expected = []
    for draw in draws:
        seed_effects = []
        for seed in range(3):
            gas_effects = []
            for label in range(10):
                values = {arm: [r["nll_nats"] for day in draw for r in grouped[(arm,seed,label,result["days"][day])]] for arm in ("FULL","CANDIDATE")}
                gas_effects.append(sum(values["CANDIDATE"])/len(values["CANDIDATE"])-sum(values["FULL"])/len(values["FULL"]))
            seed_effects.append(sum(gas_effects)/10)
        expected.append(sum(seed_effects)/3)
    actual = result["metrics"]["delta_nll_nats"]["draw_values"]
    assert actual == pytest.approx(expected,abs=1e-12)
    assert result["metrics"]["delta_nll_nats"]["fixed_target_exploratory_interval"] == pytest.approx(np.quantile(expected,[.025,.975],method="linear"))


def test_invalid_confusion_pairing_and_selected_days_reject():
    rows = _rows()
    for mutation, message in [(lambda r:r.update(seed=0.),"seed"),
                              (lambda r:r.update(accuracy=.5),"accuracy"),
                              (lambda r:r.update(conditions={"fan":99}),"condition"),
                              (lambda r:r.update(conditions={"fan":1.0}),"condition"),
                              (lambda r:r["confusion"][0].__setitem__(0,True),"confusion")]:
        invalid = deepcopy(rows); mutation(invalid[20])
        with pytest.raises(ValueError,match=message): summarize_trials(invalid)
    invalid = deepcopy(rows)
    for row in invalid:
        if row["label"] == 0: row["day"] = "20200101"
    with pytest.raises(ValueError,match="selected calendar days"): paired_day_bootstrap(invalid,"CANDIDATE")
