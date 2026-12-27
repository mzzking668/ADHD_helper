import json
from threading import Barrier
from types import SimpleNamespace

import pytest

from app.map_analysis import ActivityCOMB, NewEventsABC, analyze_activity


def guitar():
    timeline = [
        {"event_id": "e1", "note_id": "n1", "evidence": "开始学吉他", "kind": "start"},
        {"event_id": "e2", "note_id": "n2", "evidence": "手指痛，先停一停", "kind": "pause"},
        {"event_id": "e3", "note_id": "n2", "evidence": "又想学，但还没弹", "kind": "desire"},
    ]
    return {"name": "吉他学习", "timeline": timeline, "comb": "过期分析"}


class Recorder:
    settings = SimpleNamespace(llm_enabled=True, model_name="test-only")

    def __init__(self, citation="e2", abc_ids=("e2", "e3")):
        self.citation = citation
        self.abc_ids = abc_ids
        self.seen = {}
        self.wait = Barrier(2, timeout=5)

    def run(self, schema, instructions, prompt):
        self.seen[schema] = json.loads(prompt)
        self.wait.wait()
        if schema is ActivityCOMB:
            return schema(
                capability=[{"text": "手指疼痛可能影响练习", "kind": "hypothesis",
                             "evidence_event_ids": [self.citation]}],
                opportunity=[], motivation=[{"text": "想再练习", "kind": "fact",
                                             "evidence_event_ids": ["e3"]}],
                uncertainty=["疼痛是否缓解未知"],
            )
        assert schema is NewEventsABC
        if self.abc_ids is None:
            return None
        return schema(events=[
            {"event_id": key, "activating_event": "", "automatic_thoughts": [], "emotions": [],
             "behavior": "", "consequence": "", "uncertainty": ["未报告情绪"]}
            for key in self.abc_ids
        ])


def test_independent_agents_use_distinct_inputs_and_cite_events():
    activity, llm = guitar(), Recorder()
    new = activity["timeline"][1:]
    data = analyze_activity(llm, activity, new, {"data_quality": "low"})
    assert llm.seen[ActivityCOMB] == {
        "name": activity["name"], "timeline": activity["timeline"], "wearable": {"data_quality": "low"}
    }
    assert llm.seen[NewEventsABC] == {"events": new}
    assert data["comb"]["capability"][0]["evidence_note_ids"] == ["n2"]
    assert data["comb"]["evidence_note_ids"] == ["n2"]
    assert data["comb"]["evidence_event_ids"] == ["e2", "e3"]
    assert set(data["cbt_abc"]) == {"e2", "e3"}
    assert data["cbt_abc"]["e3"]["evidence_event_ids"] == ["e3"]
    assert data["cbt_abc"]["e3"]["evidence_note_ids"] == ["n2"]
    assert activity == guitar()


@pytest.mark.parametrize("settings", [
    {"citation": "elsewhere"}, {"abc_ids": ("e2", "e2")}, {"abc_ids": ("e2",)},
    {"abc_ids": ("e1", "e2")}, {"abc_ids": None},
])
def test_missing_model_and_bad_citations_cannot_turn_into_demo_results(settings):
    activity = guitar()
    with pytest.raises(RuntimeError):
        analyze_activity(Recorder(**settings), activity, activity["timeline"][1:])


def test_demo_does_not_invent_motivation_or_treat_intention_as_behavior():
    llm = SimpleNamespace(settings=SimpleNamespace(llm_enabled=False))
    activity = guitar()
    result = analyze_activity(llm, activity, activity["timeline"][-1:])
    assert result["comb"]["inference_mode"] == "demo_fallback"
    assert result["comb"]["motivation"] == []
    assert result["cbt_abc"]["e3"]["behavior"] == ""
    assert result["cbt_abc"]["e3"]["uncertainty"]
    with pytest.raises(ValueError):
        analyze_activity(llm, activity, [{"event_id": "e3", "note_id": "elsewhere"}])
