"""事件提取只读取本篇文字和时间。"""
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.events import EventExtraction, extract_events


DEMO = SimpleNamespace(settings=SimpleNamespace(llm_enabled=False))
NOTE = {"id": "n1", "occurred_at": "2026-12-05T22:00:00+08:00"}


@pytest.mark.parametrize("text", [
    "第一天开始学吉他，第二天放弃了，第三天又想学了，但还没拿琴。",
    "我学吉他，第一天开始学，第二天放弃，第三天又想学了。",
])
def test_demo_tracks_guitar_locally_distinguishing_wishes(text):
    note = {**NOTE, "content": text}
    events = extract_events(DEMO, note)
    assert events == extract_events(DEMO, note)
    assert [e["kind"] for e in events] == ["start", "stop", "desire"]
    assert len({e["event_id"] for e in events}) == 3
    assert all(e["note_id"] == "n1" and e["activity"] == "吉他" and
               e["inference_mode"] == "demo_fallback" and e["evidence"] in text for e in events)


def test_demo_times_and_distinct_activities():
    text = "昨天下午3:15练了吉他。18:42开始攀岩，之后拍照。计划明天10:30练琴。"
    events = extract_events(DEMO, {**NOTE, "content": text})
    assert [e["activity"] for e in events] == ["吉他", "攀岩", "拍照", "练琴"]
    assert [e["time_source"] for e in events] == ["explicit", "explicit", "note", "note"]
    assert [e["occurred_at"] for e in events] == [
        "2026-12-04T15:15:00+08:00", "2026-12-05T18:42:00+08:00",
        NOTE["occurred_at"], NOTE["occurred_at"],
    ]


@pytest.mark.parametrize(("text", "kind"), [
    ("我在第一步明确时能自己动手。", "unknown"),
    ("我想重新开始摄影，但最近很累，晚上忘了计划。", "desire"),
    ("我又弹了十分钟吉他。", "resume"),
    ("我今天没练吉他。", "unknown"),
    ("门禁坏了，没法拿水杯。", "blocked"),
])
def test_demo_single_event(text, kind):
    event, = extract_events(DEMO, {**NOTE, "content": text})
    assert event["kind"] == kind


def test_model_extracts_all_events_once_without_profile_or_history():
    calls = []

    def run(schema, instructions, prompt):
        calls.append(json.loads(prompt))
        return schema(events=[
            dict(activity="吉他", description="想恢复", kind="desire", evidence="又想练吉他了"),
            dict(activity="报告", description="完成报告", kind="complete", evidence="报告写完了"),
        ])

    llm = SimpleNamespace(settings=SimpleNamespace(llm_enabled=True), run=run)
    note = dict(NOTE, content="又想练吉他了，报告写完了。", history=["昨天"], profile={"a": 1})
    events = extract_events(llm, note)
    assert calls == [dict(content=note["content"], occurred_at=note["occurred_at"])]
    assert [e["kind"] for e in events] == ["desire", "complete"]
    assert all(e["inference_mode"] == "llm" for e in events)


def test_unknown_source_or_model_failure_does_not_fall_back():
    fake = dict(activity="吉他", description="学吉他", kind="start", evidence="学吉他")
    with pytest.raises(ValidationError):
        EventExtraction(events=[dict(fake, event_id="invented")])
    for response in [EventExtraction(events=[fake]), None]:
        llm = SimpleNamespace(settings=SimpleNamespace(llm_enabled=True), run=lambda *_: response)
        with pytest.raises(RuntimeError):
            extract_events(llm, {**NOTE, "content": "我又去爬山了。"})
