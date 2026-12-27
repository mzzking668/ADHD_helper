"""任务解析结果作为人物画像经历身份的唯一来源。"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from app.agents import AgentSuite
from app.profile import PORTRAIT_TYPES, Proposal, Statement, UserProfile
from app.profile_evidence import Quote
from app.profile_memory import merge_profile
from app.profile_workflow import ProfileWorkflow
from app.prompts import render_prompt
from app.schemas import Note
from app.storage import Storage
from app.task_models import TaskContext, TaskDecision, TaskResolution


def resolution(note_id, task_id, episode_id, *, relation="new", passages=(0,),
               confirmed=False, provisional=False):
    return TaskResolution(
        note_id=note_id, task_id=task_id, episode_id=episode_id, relation=relation,
        task_name="实验报告核对", task_status="in_progress",
        current_step_status="in_progress", passage_ids=list(passages),
        needs_user_confirmation=confirmed, provisional=provisional,
    )


def context(current, *history):
    assignments = {item.note_id: item for item in (*history, current)}
    return TaskContext(current=current, assignments=assignments)


def proposals(*claims, section="executive_function"):
    return {key: Proposal(inference_mode="llm", model_version="test",
                          descriptions=list(claims) if key == section else [])
            for key in PORTRAIT_TYPES}


def statement(note_id, excerpt, *, episode_id=None, description="我能借助清晰的第一步开始任务。"):
    return Statement(
        dimension="startup", scope="课业启动", mechanism="把清晰的第一步放在眼前",
        description=description,
        evidence=[Quote(note_id=note_id, episode="模型生成名称", episode_id=episode_id,
                        activity=excerpt, feeling="", link="direct")],
    )


def note(note_id, content, occurred_at):
    return {"id": note_id, "content": content, "occurred_at": occurred_at}


def test_profile_cannot_invent_or_override_episode_id():
    current = note("n1", "我写下第一步后开始实验报告。", "2026-11-01T08:00:00+08:00")
    tasks = context(resolution("n1", "task-1", "task-1-episode-1"))
    wrong = statement("n1", "写下第一步后开始实验报告", episode_id="invented")
    result = merge_profile(UserProfile(user_id="u"), proposals(wrong), current, [], tasks)
    assert result.status == "unchanged"
    assert "经历 ID 与任务模块的原句归属不一致" in result.skipped[0]
    assert not result.profile.executive_function.dimensions


def test_secondary_activity_keeps_quote_but_not_primary_episode():
    current = note(
        "n1", "我写下报告第一步后开始核对。之后练吉他时弹顺了，很高兴。",
        "2026-11-01T08:00:00+08:00",
    )
    tasks = context(resolution("n1", "task-report", "task-report-episode-1", passages=(0,)))
    claim = Statement(
        dimension="startup", scope="多种活动", mechanism="先写清下一步",
        description="我能借助写下的第一步开始活动。",
        evidence=[
            Quote(note_id="n1", activity="写下报告第一步后开始核对", feeling="", link="direct"),
            Quote(note_id="n1", activity="练吉他时弹顺了", feeling="", link="direct"),
        ],
    )
    result = merge_profile(UserProfile(user_id="u"), proposals(claim), current, [], tasks)
    entry = result.profile.executive_function.dimensions["startup"][0]
    assert entry.episode_ids == ["task-report-episode-1"]
    assert entry.evidence[0].task_id == "task-report"
    assert entry.evidence[1].task_id is None and entry.evidence[1].episode_id is None


def test_uncertain_episode_does_not_establish_or_erase_confirmed_evidence():
    first = note("n1", "我在报告中借助清单开始核对。", "2026-11-01T08:00:00+08:00")
    second = note("n2", "我在另一项课程作业里也借助清单开始。", "2026-11-03T08:00:00+08:00")
    text = "我能借助清晰的第一步开始任务。"
    first_claim = statement("n1", "借助清单开始核对", description=text)
    second_claim = statement("n2", "借助清单开始", description=text)
    stable = merge_profile(
        UserProfile(user_id="u"), proposals(first_claim), first, [],
        context(resolution("n1", "task-a", "episode-a")),
    )
    established = merge_profile(
        stable.profile, proposals(second_claim), second, [first],
        context(resolution("n2", "task-b", "episode-b"),
                resolution("n1", "task-a", "episode-a")),
    )
    assert established.profile.portrait["executive_function"] == [text]

    third = note("n3", "我在实验课上照着另一张清单开始。", "2026-11-05T08:00:00+08:00")
    uncertain = resolution("n3", "pending-task-1", "pending-episode-1",
                           relation="uncertain", passages=(0,), confirmed=True, provisional=True)
    added = merge_profile(
        established.profile, proposals(statement("n3", "照着另一张清单开始", description=text)),
        third, [second, first],
        context(uncertain, resolution("n1", "task-a", "episode-a"),
                resolution("n2", "task-b", "episode-b")),
    )
    entry = added.profile.executive_function.dimensions["startup"][0]
    assert added.profile.portrait["executive_function"] == [text]
    assert len(entry.evidence) == 3
    assert entry.evidence[-1].task_needs_user_confirmation


def test_profile_prompt_only_exposes_task_assignments_and_feature_catalog():
    current = resolution("new", "task-2", "episode-2", passages=(1,))
    previous = resolution("old", "task-1", "episode-1")
    task_context = {"new": current.model_dump(mode="json"), "old": previous.model_dump(mode="json")}
    instructions, prompt = render_prompt(
        "executive_function",
        {"id": "new", "content": "无关句。实验报告核对。", "occurred_at": "2026-11-02T08:00:00+08:00"},
        {"history": [{"id": "old", "content": "写下清单。", "occurred_at": "2026-11-01T08:00:00+08:00"}],
         "profile": {"version": 3, "executive_function": {"dimensions": {"startup": []}}},
         "task_context": task_context},
    )
    data = json.loads(prompt.split("\n", 1)[1])
    assert data["profile"] == {"version": 3}
    assert "episode-2" in prompt and "episode-1" in prompt
    assert "task_context" in data and "known_features" in data
    assert "另一个任务" not in instructions


def test_recording_model_sees_same_resolver_snapshot_and_resolver_failure_blocks_commit(tmp_path):
    class Model:
        settings = SimpleNamespace(llm_enabled=True, model_name="task-test")

        def __init__(self, task_result=None):
            self.task_result = task_result
            self.calls = []

        def run(self, schema, instructions, prompt):
            data = json.loads(prompt.split("\n", 1)[1])
            self.calls.append((schema, data))
            if schema is TaskDecision:
                return self.task_result
            return schema(descriptions=[])

    storage = Storage(tmp_path / "profile-task.db")
    current = Note(user_id="u", id="n1", content="我先把报告的第一步写清楚。")
    storage.save_note(current)
    model = Model(TaskDecision(relation="new", passage_ids=[0], task_name="实验报告开工"))
    flow = ProfileWorkflow(AgentSuite(ModelAdapter(model)), storage)
    result = flow.update(current)
    assert result.status == "unchanged" and result.task_context["current"]["episode_id"] == "task-001-episode-01"
    assert len(model.calls) == 4
    prompt_task_ids = [data["task_context"]["n1"]["episode_id"] for schema, data in model.calls
                       if schema.__name__ != "TaskDecision"]
    assert len(prompt_task_ids) == 3 and set(prompt_task_ids) == {"task-001-episode-01"}

    failed_note = Note(user_id="u", id="n2", content="另一份作业。")
    storage.save_note(failed_note)
    failed_model = Model(None)
    failed = ProfileWorkflow(AgentSuite(ModelAdapter(failed_model)), storage).update(failed_note)
    assert failed.status == "unavailable"
    assert not storage.profile_processed("u", "n2")


class ModelAdapter:
    """测试桩只替换 LLM，复用 AgentSuite 的 task failure 语义。"""

    def __init__(self, model):
        self.model = model
        self.settings = model.settings

    def run(self, schema, instructions, prompt):
        return self.model.run(schema, instructions, prompt)



def test_three_note_end_to_end_preserves_episode_and_establishes_only_independent_work(tmp_path):
    class Journey:
        settings = SimpleNamespace(llm_enabled=True, model_name="journey-test")

        def run(self, schema, instructions, prompt):
            data = json.loads(prompt.split("\n", 1)[1])
            if schema is TaskDecision:
                note_id = data["note"]["id"]
                if note_id == "n1":
                    return TaskDecision(relation="new", task_name="报告清单", passage_ids=[0])
                if note_id == "n2":
                    return TaskDecision(
                        relation="continue", matching_task_id="task-001",
                        matching_episode_id="task-001-episode-01",
                        task_name="报告清单", passage_ids=[0],
                    )
                return TaskDecision(relation="new", task_name="另一份报告清单", passage_ids=[0])

            if schema.__name__ != "ExecutiveFunctionPortrait":
                return schema(descriptions=[])
            note_id = data["note"]["id"]
            sentence = data["note"]["passages"][0]
            features = data.get("known_features", [])
            feature_id = features[0]["feature_id"] if features else None
            item = Statement(
                dimension="startup", scope="报告启动", feature_id=feature_id,
                mechanism="把清晰的第一步写下来再开始",
                description="我能把清晰的第一步写下来再开始任务。",
                evidence=[Quote(note_id=note_id, activity=sentence, feeling="", link="direct")],
            )
            return schema(descriptions=[item.model_dump()])

    storage = Storage(tmp_path / "journey.db")
    flow = ProfileWorkflow(AgentSuite(Journey()), storage)
    contents = [
        "我把报告第一步写到清单后开始核对。",
        "我看昨天留下的清单后接着核对报告。",
        "另一份报告里我先列出第一步再开始。",
    ]
    updates = []
    for index, content in enumerate(contents, start=1):
        current = Note(user_id="u", id=f"n{index}", content=content,
                       occurred_at=f"2026-11-0{index}T08:00:00+08:00")
        storage.save_note(current)
        updates.append(flow.update(current))

    first_id = updates[0].task_context["current"]["episode_id"]
    second_id = updates[1].task_context["current"]["episode_id"]
    third_id = updates[2].task_context["current"]["episode_id"]
    assert first_id == second_id == "task-001-episode-01"
    assert third_id == "task-002-episode-01"
    final = updates[-1].profile
    entry = final.executive_function.dimensions["startup"][0]
    assert len(entry.evidence) == 3
    assert entry.episode_ids == [first_id, third_id]
    assert final.portrait["executive_function"] == [entry.description]
    assert storage.get_task_catalog("u")[1]["assignments"]["n2"]["episode_id"] == first_id


def test_direct_task_context_contract_rejects_wrong_current_note():
    current = resolution("wrong", "task-1", "episode-1")
    with pytest.raises(ValueError):
        merge_profile(UserProfile(user_id="u"), proposals(), note("n1", "事实。", "2026-11-01T08:00:00+08:00"),
                      [], context(current))
