import json
from datetime import timedelta
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.agents import AgentSuite
from app.config import Settings
from app.llm import StructuredLLM
from app.profile import (
    BigFivePortrait, ExecutiveFunctionPortrait, ProfileChanged, Review, SDTPortrait,
)
from app.profile_workflow import ProfileWorkflow
from app.prompts import PROMPT_SPECS, render_prompt
from app.schemas import Note
from app.storage import Storage
from app.task_models import TaskDecision
from app.workflow import AnalysisWorkflow


@pytest.fixture
def db(tmp_path):
    return Storage(tmp_path / "profiles.db")


def note(db, day, content, user_id="student", **options):
    return db.save_note(Note(user_id=user_id, id=f"{user_id}-{day}", content=content,
                             occurred_at=f"2026-10-{day:02d}T08:00:00+08:00", **options))


def offline(db):
    return ProfileWorkflow(AgentSuite(StructuredLLM(Settings(llm_enabled=False))), db)


def proposal(note_id, description="我在起点明确时能独立开工。", *, excerpt=None, feeling="", **options):
    text = excerpt or description
    evidence = dict(note_id=note_id, episode="课业", activity=text[:40],
                    feeling=feeling, link="direct")
    return dict({"dimension": "startup", "description": description, "scope": "启动方式",
                 "mechanism": "借助清晰起点开始任务",
                 "evidence": [evidence]}, **options)


class RecordingModel:
    settings = SimpleNamespace(llm_enabled=True, model_name="test-double")

    def __init__(self):
        self.calls = []
        self.task_calls = []
        self.responses = {}

    def run(self, output_type, instructions, prompt):
        data = json.loads(prompt.split("\n", 1)[1])
        if output_type is TaskDecision:
            self.task_calls.append(data)
            return TaskDecision(relation="new", passage_ids=list(range(len(data["note"]["passages"]))))
        self.calls.append((output_type, data))
        descriptions = self.responses.get(output_type, [])
        return None if descriptions is None else output_type(descriptions=descriptions)


def test_portrait_evolves_and_ignores_unrelated_note(db):
    samples = [
        "摄影社这周在学夜景。我喜欢尝试新的创作方式。我在第一步明确时能自己动手。整理照片一多，我常常卡在起点。",
        "我自己选了吉他课，除了弹曲子还会试着编曲。我喜欢尝试不同的表达方式。"
        "我更喜欢自己决定练习节奏。我看到一小段从弹不顺到弹顺时很有成就感。",
        "这学期写报告和做社团海报都试过了。我在第一步明确时能自己动手，"
        "熟悉的任务即使没有提示也能直接开工。我在中断后能看着自己留下的进度接着做。",
        "刚下课，今天下雨，食堂二楼没开。",
    ]
    flow = offline(db)
    rounds = [flow.update(note(db, day, text)) for day, text in enumerate(samples, 1)]
    assert [r.profile.version for r in rounds] == [1, 2, 3, 3]
    first, second, third, last = rounds
    assert not first.profile.portrait["big_five"]
    assert second.profile.candidates["big_five"]
    assert not any(second.profile.portrait.values())
    assert third.profile.portrait == last.profile.portrait
    assert last.agent_text == {"big_five": "", "executive_function": "", "self_determination": ""}
    startup = third.profile.executive_function.dimensions["startup"][0]
    assert startup.description != second.profile.executive_function.dimensions["startup"][0].description
    assert "熟悉的任务" in startup.description
    assert startup.evidence_note_ids == ["student-3"]  # 新句的依据不借用旧笔记
    assert all(text.startswith("我") for section in last.profile.portrait.values() for text in section)


def test_statement_is_grounded_in_current_note():
    utterance = "我能沿着上次的标记接着做。"
    current = {"id": "n2", "occurred_at": "2026-10-06T12:00:00+08:00", "content": "看见了笔记。" + utterance}
    statement = ExecutiveFunctionPortrait(descriptions=[proposal("n2", utterance)]).descriptions[0]
    statement.resolve_evidence("n2", {"n2": current})
    with pytest.raises(ValueError):
        statement.resolve_evidence("n2", {"n2": dict(current, content="我打算做个标记。")})
    with pytest.raises(ValueError):
        statement.resolve_evidence("n3", {"n2": current})


@pytest.mark.parametrize("schema", [BigFivePortrait, ExecutiveFunctionPortrait, SDTPortrait])
def test_agents_return_descriptions_without_edit_commands(schema):
    assert set(schema.model_fields) == {"descriptions"}
    with pytest.raises(ValidationError):
        schema(descriptions=[], changes=[])
    with pytest.raises(ValidationError):
        schema(changes=[])
    dimension = {
        BigFivePortrait: "openness", ExecutiveFunctionPortrait: "startup", SDTPortrait: "autonomy",
    }[schema]
    item = proposal("n", dimension=dimension)
    assert schema(descriptions=[item]).descriptions[0].description == item["description"]
    with pytest.raises(ValidationError):
        schema(descriptions=[dict(item, action="set")])


def test_three_agent_texts_keep_each_role_and_hold_unverified_traits(db):
    model = RecordingModel()
    flow = ProfileWorkflow(AgentSuite(model), db)
    trait = "我喜欢尝试不同的创作手法。"
    ability = "我在起点明确时能独立开工。"
    autonomy = "我更喜欢自己决定练习节奏。"
    competence = "我看到一个小节能连贯弹完就很有成就感。"
    first = note(db, 1, trait + ability + autonomy + competence)
    model.responses[BigFivePortrait] = [proposal(first.id, trait, dimension="openness")]
    model.responses[ExecutiveFunctionPortrait] = [proposal(first.id, ability)]
    model.responses[SDTPortrait] = [
        proposal(first.id, autonomy, dimension="autonomy"),
        proposal(first.id, competence, dimension="competence", feeling="成就感"),
    ]
    report = flow.update(first)
    assert report.agent_text["big_five"] == trait
    assert not report.profile.portrait["big_five"]
    assert report.profile.candidates["big_five"] == [trait]
    assert report.agent_text["executive_function"] == ability
    assert "".join(report.agent_text["self_determination"].split()) == autonomy + competence
    assert report.profile.candidates["self_determination"] == [autonomy, competence]
    assert "changes" not in report.model_dump()


def test_same_snapshot_scoped_sources_no_leakage_or_replay(db):
    model = RecordingModel()
    flow = ProfileWorkflow(AgentSuite(model), db)
    note(db, 1, "不应传入", "someone-else")
    note(db, 3, "不应传入较晚的记录")
    first = note(db, 1, "起点明确时我会自己开工。", tags=["秘密标签"])
    model.responses[ExecutiveFunctionPortrait] = [proposal(first.id, excerpt=first.content)]
    one = flow.update(first)
    assert one.status == "updated" and one.profile.version == 1
    assert len(model.calls) == 3
    assert all(not data["history"] and "tags" not in data["note"] for _, data in model.calls)
    assert "不应传入" not in str(model.calls)
    assert flow.update(first).status == "duplicate"
    assert len(model.calls) == 3
    second = note(db, 2, "在另一门课上我也能独立开工。")
    model.responses[ExecutiveFunctionPortrait] = [proposal(second.id, excerpt=second.content)]
    two = ProfileWorkflow(AgentSuite(model), Storage(db.path)).update(second)
    calls = [data for _, data in model.calls[3:]]
    assert len(calls) == 3
    assert all(data["profile"] == calls[0]["profile"] and data["history"] == calls[0]["history"]
               for data in calls)
    assert [data["known_features"] for data in calls].count([]) == 2
    assert calls[0]["profile"]["version"] == 1
    assert [n["id"] for n in calls[0]["history"]] == [first.id]
    entry = two.profile.executive_function.dimensions["startup"][0]
    assert entry.evidence_note_ids == [first.id, second.id]
    assert entry.description == one.profile.executive_function.dimensions["startup"][0].description
    assert flow.get("someone-else").version == 0
    assert not db.commit_profile("student", 1, one.profile.model_dump(mode="json"), "stale")
    assert not db.profile_processed("student", "stale")


def test_same_sentence_cannot_be_stored_under_two_roles(db):
    model = RecordingModel()
    sentence = "我在同伴安静陪伴时更容易开始。"
    current = note(db, 1, sentence)
    model.responses[ExecutiveFunctionPortrait] = [proposal(current.id, sentence)]
    model.responses[SDTPortrait] = [proposal(current.id, sentence, dimension="relatedness")]
    result = ProfileWorkflow(AgentSuite(model), db).update(current)
    assert sum(group.count(sentence) for group in result.profile.candidates.values()) == 1
    assert "重复" in result.skipped[0]


def test_stress_pattern_needs_personal_confirmation_even_on_independent_days(db):
    model = RecordingModel()
    flow = ProfileWorkflow(AgentSuite(model), db)
    text = "我在向人提要求时会担心被拒绝。"
    for day, event in enumerate(("申请换课", "请求换座"), 1):
        n = note(db, day, f"我在{event}时有点担心被拒绝。")
        item = proposal(n.id, text, dimension="neuroticism", scope="提出请求",
                        excerpt=event, feeling="担心被拒绝")
        item["evidence"][0]["episode"] = event
        model.responses[BigFivePortrait] = [item]
        result = flow.update(n)
    assert result.profile.candidates["big_five"] == [text]
    assert not flow.get("student").portrait["big_five"]
    assert "reviewed" not in result.model_dump()
    entry = result.profile.big_five.dimensions["neuroticism"][0]
    assert entry.evidence_note_ids == ["student-1", "student-2"]
    assert {"confidence", "uncertainty"}.isdisjoint(entry.model_dump())
    confirmed = flow.review("student", Review(
        version=result.profile.version, section="big_five", dimension="neuroticism", action="confirm"
    ))
    assert confirmed.portrait["big_five"] == [text]


def test_unavailable_aborts_all_three_and_allows_retry(db):
    model = RecordingModel()
    flow = ProfileWorkflow(AgentSuite(model), db)
    first = note(db, 1, "我在起点明确时能独立开工。")
    model.responses[ExecutiveFunctionPortrait] = [proposal(first.id, excerpt=first.content)]
    model.responses[BigFivePortrait] = None
    assert flow.update(first).status == "unavailable"
    assert not db.profile_processed("student", first.id)
    assert db.get_profile("student") is None
    model.responses[BigFivePortrait] = []
    assert flow.update(first).profile.version == 1


def test_demo_cannot_replace_live_profile_or_block_same_note(db):
    first = note(db, 1, "我在第一步明确时能自己动手。")
    demo = offline(db)
    assert demo.update(first).profile.version == 1
    model = RecordingModel()
    live = ProfileWorkflow(AgentSuite(model), db)
    assert live.get("student").version == 0
    model.responses[ExecutiveFunctionPortrait] = [proposal(first.id, excerpt=first.content)]
    assert live.update(first).status == "updated"
    assert len(model.calls) == 3
    assert demo.get("student").executive_function.dimensions["startup"][0].inference_mode == "demo_fallback"
    assert live.get("student").executive_function.dimensions["startup"][0].inference_mode == "llm"
    assert live.update(first).status == demo.update(first).status == "duplicate"


def test_refinement_uses_only_evidence_for_revised_sentence(db):
    model = RecordingModel()
    flow = ProfileWorkflow(AgentSuite(model), db)
    first = note(db, 1, "我在起点明确时能独立开工。")
    model.responses[ExecutiveFunctionPortrait] = [proposal(first.id, excerpt=first.content)]
    flow.update(first)
    second = note(db, 2, "我在实验课上看到第一步的提示时能独立开工。")
    model.responses[ExecutiveFunctionPortrait] = [proposal(second.id, second.content)]
    updated = flow.update(second).profile.executive_function.dimensions["startup"][0]
    assert updated.description == second.content and updated.evidence_note_ids == [second.id]


def test_history_window_is_relative_to_the_selected_note(db):
    original = note(db, 1, "我喜欢尝试不同的创作方式。")
    selected = note(db, 2, "我喜欢尝试新的表达方式。")
    for i in range(32):
        db.save_note(Note(id=f"later-{i}", user_id="student", occurred_at="2026-12-01T18:00:00+08:00",
                          content="之后才写的记录"))
    model = RecordingModel()
    ProfileWorkflow(AgentSuite(model), db).update(selected)
    assert all([n["id"] for n in data["history"]] == [original.id] for _, data in model.calls)


def test_field_isolation_and_evidence_validation(db):
    with pytest.raises(ValidationError):
        BigFivePortrait(descriptions=[proposal("n")])
    with pytest.raises(ValidationError):
        ExecutiveFunctionPortrait(descriptions=[proposal("n", user_confirmed=True)])
    with pytest.raises(ValidationError):
        ExecutiveFunctionPortrait(descriptions=[proposal("n", description="我昨天去图书馆了。")])
    with pytest.raises(ValidationError):
        ExecutiveFunctionPortrait(descriptions=[proposal("n"), proposal("n")])
    model = RecordingModel()
    first = note(db, 1, "我喜欢尝试新事物。")
    model.responses[BigFivePortrait] = [proposal(first.id, first.content, dimension="openness", scope="创作")]
    model.responses[ExecutiveFunctionPortrait] = [proposal("unknown")]
    report = ProfileWorkflow(AgentSuite(model), db).update(first)
    assert report.status == "updated" and len(report.skipped) == 1
    assert not report.agent_text["executive_function"]
    assert report.profile.version == 1
    assert not any(report.profile.portrait.values())


def test_counterexample_cannot_silently_replace_unconfirmed_sentence(db):
    model = RecordingModel()
    flow = ProfileWorkflow(AgentSuite(model), db)
    first = note(db, 1, "我在起点明确时能独立开工。")
    model.responses[ExecutiveFunctionPortrait] = [proposal(first.id, excerpt=first.content)]
    flow.update(first)
    other = note(db, 2, "我即使清楚第一步也需要有人陪着开工。")
    model.responses[ExecutiveFunctionPortrait] = [
        proposal(other.id, other.content, contradicts_existing=True)
    ]
    report = flow.update(other)
    entry = report.profile.executive_function.dimensions["startup"][0]
    assert not entry.user_confirmed
    assert entry.description == first.content and entry.evidence_note_ids == [first.id]
    assert entry.pending_conflict.description == other.content
    assert entry.pending_conflict.evidence_note_ids == [other.id]
    assert not report.profile.portrait["executive_function"]
    confirmed = flow.review("student", Review(
        section="executive_function", dimension="startup", action="confirm", version=report.profile.version,
    ))
    assert confirmed.portrait["executive_function"] == [first.content]
    assert confirmed.executive_function.dimensions["startup"][0].pending_conflict is None


def test_confirmed_change_waits_for_user_and_stale_review_fails(db):
    model = RecordingModel()
    flow = ProfileWorkflow(AgentSuite(model), db)
    first = note(db, 1, "我能自己动手。")
    model.responses[ExecutiveFunctionPortrait] = [proposal(first.id, excerpt=first.content)]
    flow.update(first)
    key = dict(section="executive_function", dimension="startup")
    approved = flow.review("student", Review(**key, action="confirm", version=1))
    other = "我更容易在有同伴一起时开工。"
    second = note(db, 2, other)
    model.responses[ExecutiveFunctionPortrait] = [proposal(second.id, other)]
    report = flow.update(second)
    entry = report.profile.executive_function.dimensions["startup"][0]
    assert entry.user_confirmed and entry.description == approved.portrait["executive_function"][0]
    assert entry.pending_conflict.description == other
    assert entry.evidence_note_ids == [first.id]
    assert not report.profile.portrait["executive_function"]
    with pytest.raises(ProfileChanged):
        flow.review("student", Review(**key, action="accept_alternative", version=2))
    updated = flow.review("student", Review(**key, action="accept_alternative", version=3))
    assert updated.portrait["executive_function"] == [other]
    assert updated.executive_function.dimensions["startup"][0].user_confirmed
    assert updated.executive_function.dimensions["startup"][0].evidence_note_ids == [second.id]


def test_all_prompts_render():
    for key in PROMPT_SPECS:
        instructions, message = render_prompt(key, {"id": "sample", "content": "本条是测试输入"}, {})
        assert "本条是测试输入" in message and "本条是测试输入" not in instructions
        if PROMPT_SPECS[key]["module"] == "profile":
            assert "第一人称" in instructions and "descriptions" in instructions
            assert "changes" not in instructions and "changes" not in message
            assert "observed_facts" not in instructions


def test_task_prompt_requires_same_specific_object_not_shared_medium():
    instructions, prompt = render_prompt("task", {
        "id": "current", "occurred_at": "2026-11-23T19:54:00+08:00",
        "content": "饮水点照片导进电脑，准备补齐报告素材。",
    }, {"history": [], "known_tasks": [
        {"task_id": "task-1", "episode_id": "ep-1",
         "task_name": "摄影课校园照片组", "note_id": "previous"},
    ]})
    assert "照片、文档、乐器等媒介相同" in instructions
    assert "同一具体对象或交付目标" in instructions
    assert "项目连续性当作经历连续性" in instructions
    assert "摄影课校园照片组" in prompt


def test_profile_prompt_exposes_note_cadence_and_existing_feature_ids():
    earlier = {
        "id": "old", "occurred_at": "2026-11-20T20:00:00+08:00",
        "content": "表格顶部留着下一步。",
    }
    current = {"id": "new", "occurred_at": "2026-11-24T08:00:00+08:00",
               "content": "我照着上次的提示接着完成。"}
    instructions, message = render_prompt(
        "executive_function", current,
        {"history": [earlier], "profile": {
            "executive_function": {"dimensions": {"interruption_recovery": [{
                "entry_id": "feature-1", "scope": "表格", "contexts": ["表格", "实验报告"],
                "mechanism": "借助可见的下一步线索回到任务",
                "description": "我能借助可见的进度线索找回上次停下的位置并继续。",
                "evidence": [{"episode_id": "episode-1", "episode": "同一份报告",
                              "note_id": "old", "occurred_at": earlier["occurred_at"]}],
            }]}}
        }},
    )
    data = json.loads(message.split("\n", 1)[1])
    assert "feature-1" in message and "episode-1" not in message
    assert "同一件事" in instructions and "长时间没写只表示没有记录" in instructions
    assert data["temporal_context"]["hours_since_previous_note"] == 84.0
    assert data["temporal_context"]["earlier_notes_same_day"] == 0


def test_temporal_context_counts_same_day_notes_and_long_gaps():
    from app.prompts import temporal_context

    current = {"occurred_at": "2026-11-27T13:07:00+08:00"}
    history = [
        {"occurred_at": "2026-11-27T08:26:00+08:00"},
        {"occurred_at": "2026-11-23T19:54:00+08:00"},
    ]
    summary = temporal_context(current, history)
    assert summary == {
        "hours_since_previous_note": 4.7,
        "earlier_notes_same_day": 1,
        "earlier_notes_last_7_days": 2,
    }


def test_30_day_notes_include_gaps_and_multiple_notes_per_day():
    from collections import Counter
    from scripts.samples import load_notes

    notes = load_notes()
    assert len(notes) == len({n.id for n in notes}) == 30
    assert len({n.user_id for n in notes}) == 1
    assert all(n.source == "synthetic" and n.occurred_at.utcoffset() == timedelta(hours=8) for n in notes)
    assert all(a.occurred_at < b.occurred_at for a, b in zip(notes, notes[1:]))
    per_day = Counter(n.occurred_at.date() for n in notes)
    days = sorted(per_day)
    assert (days[-1] - days[0]).days == 29
    assert len(days) == 16
    assert sum(count > 1 for count in per_day.values()) == 10
    assert max(per_day.values()) == 3
    gaps = [(b - a).days - 1 for a, b in zip(days, days[1:]) if (b - a).days > 1]
    assert gaps == [3, 3, 3, 2, 3]


def test_api_shared_profile_and_manual_review(db, monkeypatch):
    import app.config
    monkeypatch.setattr(app.config, "settings", Settings(llm_enabled=False, database_path=str(db.path)))
    import app.main as server
    agents = AgentSuite(StructuredLLM(Settings(llm_enabled=False)))
    monkeypatch.setattr(server, "storage", db)
    monkeypatch.setattr(server, "workflow", AnalysisWorkflow(agents, db))
    client = TestClient(server.app)
    stored = client.post("/notes", json={"user_id": "student", "content": "我在第一步明确时能自己动手。"}).json()
    payload = {"note_id": stored["id"]}
    assert client.post("/profiles/other/update", json=payload).status_code == 404
    assert client.post("/analyze", json=dict(user_id="other", **payload)).status_code == 404
    response = client.post("/profiles/student/update", json=payload)
    assert response.status_code == 200 and response.json()["profile"]["version"] == 1
    assert {"changes", "proposals", "sources"}.isdisjoint(response.json())
    assert response.json()["agent_text"]["executive_function"] == stored["content"]
    analysis = client.post("/analyze", json=dict(user_id="student", **payload)).json()
    assert analysis["profile_update"]["status"] == "duplicate"
    assert "changes" not in analysis["profile_update"]
    assert analysis["profile"] == response.json()["profile"]
    edit = dict(section="executive_function", dimension="startup", version=1, action="edit",
                description="我能自己安排第一步。")
    revised = client.post("/profiles/student/review", json=edit)
    assert revised.json()["portrait"]["executive_function"] == [edit["description"]]
    assert client.post("/profiles/student/review", json=edit).status_code == 409
    assert client.get("/profiles/student").json() == revised.json()
    assert client.get("/profiles/other").json()["version"] == 0
    assert client.post("/profiles/student/review", json={
        "section": "executive_function", "dimension": "startup", "version": 2, "action": "remove",
    }).json()["portrait"]["executive_function"] == []


def test_same_dimension_can_hold_multiple_contexts_and_targeted_review(db):
    model = RecordingModel()
    flow = ProfileWorkflow(AgentSuite(model), db)
    learning = "我希望自己决定复习顺序。"
    sport = "我练习时更喜欢自己选路线。"
    n = note(db, 1, learning + sport)
    model.responses[SDTPortrait] = [
        proposal(n.id, learning, scope="学习顺序", dimension="autonomy"),
        proposal(n.id, sport, scope="运动路线", dimension="autonomy"),
    ]
    result = flow.update(n)
    entries = result.profile.self_determination.dimensions["autonomy"]
    assert [e.description for e in entries] == [learning, sport]
    key = dict(section="self_determination", dimension="autonomy")
    with pytest.raises(ValueError, match="entry_id"):
        flow.review("student", Review(**key, version=1, action="remove"))
    with pytest.raises(ValueError):
        flow.review("student", Review(**key, version=1, action="confirm", entry_id="unknown"))
    flow.review("student", Review(**key, version=1, action="confirm", entry_id=entries[1].entry_id))
    kept = flow.review("student", Review(**key, version=2, action="remove", entry_id=entries[0].entry_id))
    assert kept.portrait["self_determination"] == [sport]
    assert flow.get("student").self_determination.dimensions["autonomy"][0].entry_id == entries[1].entry_id


def test_legacy_profile_handles_noop_then_edit(db):
    old_entry = dict(description="我喜欢安静练习。", evidence_note_ids=["old-1"], confidence=0.5,
                     uncertainty="", inference_mode="llm", model_version="legacy", user_confirmed=True)
    saved = dict(user_id="student", version=1, self_determination={
        "theory": "Self-Determination Theory", "dimensions": {"autonomy": old_entry},
    })
    assert db.commit_profile("student", 0, saved)
    flow = ProfileWorkflow(AgentSuite(RecordingModel()), db)
    old_id = flow.get("student").self_determination.dimensions["autonomy"][0].entry_id
    assert flow.update(note(db, 1, "食堂下周开门。")).status == "unchanged"
    assert db.get_profile("student") == saved
    edited = flow.review("student", Review(section="self_determination", dimension="autonomy",
                         version=1, action="edit", entry_id=old_id, description="我希望自己决定练习时长。"))
    assert edited.version == 2
    assert edited.self_determination.dimensions["autonomy"][0].entry_id == old_id
    assert flow.get("student").portrait == edited.portrait


def test_overlapping_emotional_evidence_needs_only_three_calls(db):
    model = RecordingModel()
    flow = ProfileWorkflow(AgentSuite(model), db)
    n = note(db, 1, "我听到自己把吉他前奏接着弹完了，很高兴。")
    model.responses[ExecutiveFunctionPortrait] = [proposal(
        n.id, "我能接着弹完吉他前奏。", excerpt="把吉他前奏接着弹完了",
        dimension="interruption_recovery", scope="练琴",
    )]
    model.responses[SDTPortrait] = [proposal(
        n.id, "我听见自己弹完前奏时很高兴。", excerpt="吉他前奏", feeling="很高兴",
        dimension="competence", scope="练琴",
    )]
    report = flow.update(n)
    assert len(model.calls) == 3
    assert report.agent_text["executive_function"] and report.agent_text["self_determination"]
    assert all("drafts" not in data for _, data in model.calls)
    assert flow.update(n).status == "duplicate" and len(model.calls) == 3


def test_one_bad_reference_does_not_discard_other_valid_topics(db):
    model = RecordingModel()
    n = note(db, 1, "我能照着例题开始做。")
    model.responses[ExecutiveFunctionPortrait] = [
        proposal(n.id, n.content), proposal(n.id, "我能记住很多步骤。", dimension="working_memory")
    ]
    result = ProfileWorkflow(AgentSuite(model), db).update(n)
    assert result.status == "updated" and len(result.skipped) == 1
    assert result.agent_text["executive_function"] == n.content
    assert result.profile.candidates["executive_function"] == [n.content]
    assert not result.profile.portrait["executive_function"]


def test_recovery_uses_only_established_profile(db):
    class Spy(AgentSuite):
        def long_term(self, note, history, interest, portrait=None):
            self.seen = portrait
            return super().long_term(note, history, interest, portrait)

    agents = Spy(StructuredLLM(Settings(llm_enabled=False)))
    flow = AnalysisWorkflow(agents, db)
    n = note(db, 1, "我在第一步明确时能自己动手。")
    first = flow.run(n)
    assert first.profile["candidates"]["executive_function"] == [n.content]
    assert agents.seen == first.profile["portrait"] and not any(agents.seen.values())
    flow.profiles.review("student", Review(section="executive_function", dimension="startup",
                                           version=1, action="confirm"))
    flow.run(note(db, 2, "刚刚下课。"))
    assert agents.seen["executive_function"] == [n.content]
