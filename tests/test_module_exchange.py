"""单向数据流。事件 → 分类与时间线 → COM-B / ABC → 画像起草和复核。"""
from datetime import datetime, timedelta, timezone
import json

from fastapi.testclient import TestClient
import pytest

from app.agents import AgentSuite
from app.config import Settings
from app.interest_map import recent_interests
from app.llm import StructuredLLM
from app.profile import PORTRAIT_TYPES, Proposal, Statement
from app.profile_evidence import Quote
from app.schemas import Note
from app.storage import Storage
from app.workflow import AnalysisWorkflow
from scripts.samples import load_notes


class Recorder(AgentSuite):
    def __init__(self):
        super().__init__(StructuredLLM(Settings(llm_enabled=False)))
        self.calls = []

    def propose_task(self, *args, **kwargs):
        raise AssertionError("正式链路不应调用旧任务解析器")

    def propose_profile(self, section, note, history, profile, task_context=None, *,
                        peer_context=None, previous_draft=None):
        assert not task_context
        self.calls.append((section, note, history, peer_context, previous_draft))
        return super().propose_profile(section, note, history, profile, task_context,
                                       peer_context=peer_context, previous_draft=previous_draft)


def make_note(key, text, day=0, user="student"):
    return Note(id=key, user_id=user, content=text,
                occurred_at=datetime(2026, 9, 1, 20, tzinfo=timezone(timedelta(hours=8))) + timedelta(days=day))


@pytest.fixture
def flow(tmp_path):
    return AnalysisWorkflow(Recorder(), Storage(tmp_path / "map.db"))


def test_full_30_day_sample_updates_only_the_map_and_reviews_the_profile(flow):
    samples = load_notes()
    assert len(samples) == 30
    assert samples[-1].occurred_at.date() - samples[0].occurred_at.date() == timedelta(days=29)
    ids = []
    for note in samples:
        flow.storage.save_note(note)
        flow.agents.calls.clear()
        result = flow.run(note)
        transfer = result.module_exchange
        assert transfer["direction"] == "interest_map_to_profile"
        assert "event_received_from" not in transfer
        assert set(result.event) == {"events"}
        ids.extend(e["event_id"] for e in result.event["events"])
        if result.interest["activities"]:
            assert transfer["profile_reviewed"] and len(flow.agents.calls) == 6
            for i, (section, current, history, recent, draft) in enumerate(flow.agents.calls):
                assert current["id"] == note.id and section in PORTRAIT_TYPES
                assert recent["module"] == "interest_map" and bool(draft) == (i >= 3)
                assert all(("comb" in a and "cbt_abc" in a) == bool(draft)
                           for a in recent["activities"])
        else:
            assert not flow.agents.calls
        assert flow.storage.get_run(result.run_id)["event"] == result.event
    version, saved = flow.interests.read(samples[0].user_id)
    assert version == len(saved["by_note"]) == 30
    stored = [e["event_id"] for a in saved["activities"].values() for e in a["timeline"]]
    stored.extend(p["event"]["event_id"] for p in saved["pending"])
    assert len(set(ids)) == len(ids) and sorted(stored) == sorted(ids)
    assert flow.storage.get_task_catalog(samples[0].user_id, demo=True) == (0, None)


def test_guitar_intention_does_not_overwrite_stop_or_course_progress(flow):
    first = flow.run(make_note("a", "我开始学吉他。交了吉他课作业。"))
    hobby, course = first.interest["activities"]
    assert (hobby["life_domain"], hobby["activity_type"]) == ("兴趣", "音乐")
    assert (course["life_domain"], course["activity_type"]) == ("工作", "其他")
    assert hobby["interest_id"] != course["interest_id"]
    flow.run(make_note("b", "放弃学吉他了。", 1))
    note = make_note("c", "我又想学吉他了，但还没拿琴。", 2)
    result = flow.run(note)
    activity, = result.interest["activities"]
    assert activity["interest_id"] == hobby["interest_id"]
    assert [e["kind"] for e in activity["timeline"]] == ["start", "stop", "desire"]
    assert activity["last_observed_kind"] == "stop" and activity["latest_kind"] == "desire"
    assert set(activity["cbt_abc"]) == {"a:e1", "b:e1", "c:e1"}
    assert flow.run(make_note("d", "我又练了吉他。", 9)).interest["activities"][0]["last_observed_kind"] == "resume"
    saved = flow.interests.read("student")
    replay = AnalysisWorkflow(Recorder(), Storage(flow.storage.path))
    assert replay.update_profile(note).status == "duplicate" and not replay.agents.calls
    assert replay.interests.read("student") == saved
    assert saved[1]["activities"][course["interest_id"]] == course
    assert replay.interests.read("other")[0] == 0
    assert flow.storage.get_interest_map("student", demo=False)[0] == 0


def test_many_events_one_new_activity_and_unresolved_events_are_separate(flow):
    result = flow.run(make_note("a", "我学吉他，第一天开始学，第二天放弃，第三天又想学了。"))
    item, = result.interest["activities"]
    assert [e["kind"] for e in item["timeline"]] == ["start", "stop", "desire"]
    assert all(c["interest_id"] == item["interest_id"] for c in result.interest["classifications"])
    flow.agents.calls.clear()
    pending = flow.run(make_note("b", "刚才练琴了。", 1))
    assert len(pending.interest["pending"]) == 1
    assert not pending.interest["activities"] and not flow.agents.calls
    assert not pending.module_exchange["profile_reviewed"]
    result = flow.run(make_note("c", "下午开始攀岩。刚才练琴了。", 2))
    assert len(result.interest["activities"]) == len(result.interest["pending"]) == 1
    assert "刚才练琴" not in json.dumps(flow.agents.calls, ensure_ascii=False)


def test_window_uses_elapsed_time_not_note_count_and_keeps_full_history(flow):
    flow.update_profile(make_note("old", "昨天在攀岩。", -1))
    flow.update_profile(make_note("initial", "我开始学吉他。", 0))
    for i in range(32):
        flow.interests.update(make_note(str(i), "我又练了吉他。", 1))
    now = make_note("current", "今天去跑步。", 30)
    flow.update_profile(now)
    _, _, history, recent, _ = flow.agents.calls[-1]
    assert len(history) == 33 and {n["id"] for n in history} == {"initial", *(str(i) for i in range(32))}
    assert {a["name"] for a in recent["activities"]} == {"吉他学习", "跑步"}
    _, data = flow.interests.read("student")
    assert len(data["activities"]) == 3
    past = recent_interests(data, make_note("as-of", "x", 0).occurred_at)
    assert "current" not in json.dumps(past) and len(past["activities"]) == 2
    guitar = next(a for a in past["activities"] if a["name"] == "吉他学习")
    assert guitar["total_events"] == 1 and guitar["comb"] is None
    flow.update_profile(make_note("late", "又练了吉他。", 65))
    latest, = flow.agents.calls[-1][3]["activities"]
    assert latest["total_events"] == 34 and len(latest["timeline"]) == 1


def test_stale_writes_are_rejected_and_classification_failure_is_retryable(flow, monkeypatch):
    from app import interest_map
    note = make_note("n", "开始学吉他。")
    def fail(*args):
        raise RuntimeError("unavailable")
    with monkeypatch.context() as patch:
        patch.setattr(interest_map, "classify_events", fail)
        with pytest.raises(RuntimeError):
            flow.update_profile(note)
    assert flow.interests.read("student")[0] == 0 and not flow.agents.calls
    assert flow.update_profile(note).reviewed
    version, saved = flow.interests.read("student")
    assert not flow.storage.save_interest_map("student", version - 1, saved, demo=True)
    assert not flow.storage.commit_profile("student", 0, flow.storage.get_profile("student", demo=True),
                                           "missing", demo=True, expected_map_version=version + 1)


def test_only_own_draft_is_reviewed_and_direct_quote_gets_the_right_event_id(flow, monkeypatch):
    def propose(section, note, history, profile, task_context, *, peer_context, previous_draft):
        desc = []
        if section == "executive_function":
            quoted = [Quote(note_id="n1", activity="攀岩", link="direct")]
            desc.append(Statement(dimension="startup", scope="攀岩", mechanism="看到路线",
                                  description="我看到路线就能开始。" if previous_draft else "我能开始。",
                                  evidence=quoted))
            if previous_draft:
                assert previous_draft["descriptions"][0]["description"] == "我能开始。"
                desc.append(Statement(dimension="working_memory", scope="吉他", mechanism="提示线索",
                                      description="我能记住和弦。", evidence=[Quote(
                                          note_id="n1", activity="吉他", episode_id="invented", link="direct")]))
        elif previous_draft:
            assert previous_draft == {"descriptions": []}
        return Proposal(inference_mode="llm", model_version="test", descriptions=desc)
    monkeypatch.setattr(flow.agents, "propose_profile", propose)
    update = flow.update_profile(make_note("n1", "我开始学吉他。看到路线后我开始攀岩。"))
    entry, = update.profile.executive_function.dimensions["startup"]
    assert entry.description == "我看到路线就能开始。"
    assert entry.evidence[0].event_id == "n1:e2" and update.skipped
    act = flow.interests.read("student")[1]["activities"][entry.evidence[0].interest_id]
    assert act["name"] == "攀岩"


def test_api_reads_saved_map_and_shares_one_update_path(flow, monkeypatch):
    import app.main as server
    monkeypatch.setattr(server, "storage", flow.storage)
    monkeypatch.setattr(server, "workflow", flow)
    client = TestClient(server.app)
    saved = client.post("/notes", json={"user_id": "u", "content": "开始学吉他。又练琴了。"}).json()
    body = {"note_id": saved["id"]}
    assert client.post("/profiles/u/update", json=body).is_success
    first = client.get("/interests/u").json()
    assert first["taxonomy"] == {"兴趣": ["音乐", "体育", "文学", "其他"],
                                 "工作": ["考试", "科研", "竞赛", "其他"]}
    assert first["version"] == 1 and len(first["activities"]) == len(first["pending"]) == 1
    result = client.post("/analyze", json={**body, "user_id": "u"}).json()
    assert result["profile_update"]["status"] == "duplicate"
    assert client.get("/interests/u").json() == first
    assert client.get("/interests/v").json()["activities"] == []


def test_backfill_has_one_sorted_timeline_and_no_later_quotes(flow):
    first = flow.run(make_note("newer", "今天又练了吉他。", 6))
    result = flow.run(make_note("older", "我开始学吉他。", 2))
    past, = result.interest["activities"]
    assert past["interest_id"] == first.interest["activities"][0]["interest_id"]
    assert past["comb"] is None and len(past["timeline"]) == 1
    activity, = flow.interests.read("student")[1]["activities"].values()
    assert [e["note_id"] for e in activity["timeline"]] == ["older", "newer"]
    assert activity["latest_kind"] == "resume"
    assert "newer" not in json.dumps(flow.agents.calls[-1][3])


def test_profile_failure_reuses_saved_timeline_on_retry(flow, monkeypatch):
    note = make_note("note", "昨天放弃学吉他了。今天我又想学吉他了。", 2)
    def fail(*args, **kwargs):
        return Proposal(inference_mode="unavailable", model_version="test", descriptions=[])
    with monkeypatch.context() as patch:
        patch.setattr(flow.agents, "propose_profile", fail)
        result = flow.run(note)
        assert result.status == "partial"
        assert not flow.storage.profile_processed(note.user_id, note.id, demo=True)
    assert flow.update_profile(note).reviewed
    version, data = flow.interests.read(note.user_id)
    assert version == 1
    activity, = data["activities"].values()
    assert [e["kind"] for e in activity["timeline"]] == ["stop", "desire"]
    assert activity["timeline"][0]["time_source"] == "relative_day"
    assert activity["timeline"][0]["occurred_at"].startswith("2026-09-02")

def test_desire_is_not_evidence_of_resumption(flow, monkeypatch):
    def propose(section, note, *args, **kwargs):
        statements = []
        if section == "executive_function":
            statements = [Statement(
                dimension="interruption_recovery", scope="吉他", mechanism="重新练习",
                description="我能主动恢复吉他练习。",
                evidence=[Quote(note_id=note["id"], activity="又想学吉他", link="direct")],
            )]
        return Proposal(inference_mode="llm", model_version="test", descriptions=statements)
    monkeypatch.setattr(flow.agents, "propose_profile", propose)
    result = flow.update_profile(make_note("wish", "又想学吉他，但没拿琴。"))
    assert result.status == "unchanged" and "不能据此确认已经行动" in result.skipped[0]
    assert result.profile.candidates["executive_function"] == []

def test_two_other_branches_never_share_timeline(flow):
    result = flow.run(make_note("same", "我练了摄影。提交了摄影课作业。"))
    hobby, course = result.interest["activities"]
    assert (hobby["life_domain"], course["life_domain"]) == ("兴趣", "工作")
    assert hobby["activity_type"] == course["activity_type"] == "其他"
    assert hobby["name"] == course["name"] == "摄影"
    assert hobby["interest_id"] != course["interest_id"]
    latest = flow.run(make_note("next", "今天又练了摄影。", 1))
    activity, = latest.interest["activities"]
    assert activity["interest_id"] == hobby["interest_id"] and len(activity["timeline"]) == 2
    pending = flow.run(make_note("daily", "今天忘了带水杯。", 2))
    assert len(pending.interest["pending"]) == 1 and not pending.interest["activities"]
