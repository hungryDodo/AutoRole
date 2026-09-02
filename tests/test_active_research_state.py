from pathlib import Path

import yaml


def test_active_research_state_is_compact_and_machine_readable():
    path = Path("ACTIVE_RESEARCH_STATE.yaml")
    text = path.read_text(encoding="utf-8")
    state = yaml.safe_load(text)

    assert len(text.splitlines()) < 500
    assert state["status"] in {"ACTIVE", "PIVOTED", "EVIDENCE_COMPLETE", "HARD_BLOCKED"}
    assert 1 <= len(state["ranked_hypotheses"]) <= 3
    assert state["current_experiment"]["id"]
    assert state["next_action"]
