"""检查给定审查意见后的目录行为，不把预设判断当作模型识别率。"""
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from app.agents import AgentSuite
from app.config import Settings
from app.llm import StructuredLLM
from app.schemas import Note
from app.task_models import TaskCatalog, TaskContext, TaskDecision
from app.task_resolver import TaskResolver


def note(key, text, minutes=0, user="student"):
    return Note(id=key, content=text, user_id=user,
                occurred_at=datetime(2026, 10, 1, 9, tzinfo=timezone.utc) + timedelta(minutes=minutes))


def follow(first, **updates):
    return TaskDecision(relation="continue", matching_task_id=first.task_id,
                        matching_episode_id=first.episode_id, **updates)


@pytest.mark.parametrize("ids,goal", [
    (("2", "3", "6"), "练同一段吉他副歌"),
    (("5", "7", "9"), "核对饮水点报告"),
    (("21", "22"), "补实验报告测量记录"),
    (("26", "27"), "裁同一张照片"),
    (("29", "30"), "排打印样片"),
])
def test_explicit_followup_keeps_episode_across_gaps(ids, goal):
    resolver = TaskResolver()
    first = resolver.resolve(note(ids[0], goal), TaskDecision(relation="new", task_name=goal))
    for key, minutes in zip(ids[1:], [30, 60 * 24 * 20]):
        result = resolver.resolve(
            note(key, "接着" + goal, minutes),
            follow(first, continuation_evidence=["接着"], passage_ids=[0],
                   task_status="in_progress", current_step_status="completed"),
        )
        assert (result.task_id, result.episode_id) == (first.task_id, first.episode_id)
        assert result.task_status == "in_progress" and result.current_step_status == "completed"
        assert result.continuation_evidence == ["接着"] and result.passage_ids == [0]


def test_independent_stage_keeps_project_after_reload():
    resolver = TaskResolver()
    first = resolver.resolve(note("21", "补记录"), TaskDecision(relation="new", task_status="paused"))
    restored = TaskResolver(TaskCatalog.model_validate_json(resolver.catalog.model_dump_json()))
    later = restored.resolve(note("24", "上周补记录和这次导出是两件事", 1440),
                             TaskDecision(relation="new", parent_task_id=first.task_id,
                                          boundary_evidence=["是两件事"]))
    assert later.task_id == first.task_id and later.episode_id != first.episode_id
    assert restored.task_context("24").for_note("21").task_status == "paused"
    assert restored.resolve(note("24", "再次分析"), TaskDecision(relation="new")) == later
    assert len(restored.catalog.assignments) == 2


def test_explicit_two_things_overrides_continue_but_keeps_project():
    resolver = TaskResolver()
    first = resolver.resolve(note("21", "补记录"), TaskDecision(relation="new", task_name="实验报告"))
    decision = follow(first, task_name="实验报告结果导出", boundary_evidence=["是两件事"])
    current = note("24", "上周补记录和这次导出是两件事")
    second = resolver.resolve(current, decision)
    assert second.relation == "new"
    assert second.task_id == first.task_id
    assert second.episode_id != first.episode_id
    assert second.boundary_evidence == ["是两件事"]


@pytest.mark.parametrize("text", [
    "今天完成了报告中的一页，剩下的还要核对。",
    "我想把整份报告写完，但今天只核完一个坐标。",
    "我没有完成整份报告，只完成了数据核对这一步。",
])
def test_completed_step_does_not_complete_whole_task(text):
    resolver = TaskResolver()
    result = resolver.resolve(note("step", text), TaskDecision(
        relation="new", task_status="completed", current_step_status="completed",
    ))
    assert result.task_status == "in_progress"
    assert result.current_step_status == "completed"


def test_explicit_whole_task_completion_is_preserved():
    resolver = TaskResolver()
    result = resolver.resolve(note("done", "整份实验报告已经全部完成并提交了。"), TaskDecision(
        relation="new", task_status="completed", current_step_status="completed",
    ))
    assert result.task_status == "completed"
    assert result.current_step_status == "completed"


def test_unlocated_relation_clue_is_removed():
    resolver = TaskResolver()
    result = resolver.resolve(note("clue", "今天核对了报告坐标。"), TaskDecision(
        relation="new", boundary_evidence=["这是另一件事"], passage_ids=[0],
    ))
    assert result.boundary_evidence == []
    assert any("原文中定位" in issue for issue in result.uncertainty)


@pytest.mark.parametrize("candidate", ["other", "missing", None])
def test_missing_or_foreign_episode_never_silently_uses_latest(candidate):
    resolver = TaskResolver()
    first = resolver.resolve(note("a", "报告"), TaskDecision(relation="new"))
    other = resolver.resolve(note("b", "吉他"), TaskDecision(relation="new"))
    bad = resolver.resolve(note("c", "继续上次的事"), TaskDecision(
        relation="continue", matching_task_id=first.task_id,
        matching_episode_id=other.episode_id if candidate == "other" else candidate,
    ))
    assert bad.relation == "uncertain" and bad.provisional and bad.needs_user_confirmation
    assert bad.episode_id not in {first.episode_id, other.episode_id}
    assert bad.uncertainty


def test_pending_step_remains_available_but_never_overwrites_confirmed_episode():
    resolver = TaskResolver()
    first = resolver.resolve(note("4", "填调查表"), TaskDecision(relation="new", task_status="blocked"))
    pending = resolver.resolve(note("5", "整理照片"), TaskDecision(
        relation="uncertain", matching_task_id=first.task_id, matching_episode_id=first.episode_id,
    ))
    assert pending.episode_id != first.episode_id and pending.provisional
    restored = TaskResolver(TaskCatalog.model_validate_json(resolver.catalog.model_dump_json()))
    resumed = restored.resolve(note("7", "接着整理照片"), follow(pending, continuation_evidence=["接着"]))
    assert resumed.episode_id == pending.episode_id and not resumed.provisional
    snapshot = restored.task_context("7")
    assert snapshot.for_note("4").task_status == "blocked"
    assert snapshot.for_note("5").needs_user_confirmation


def test_resolver_exposes_only_same_user_prior_notes_and_compact_directory():
    class Reviewer:
        def propose_task(self, current, history, catalog):
            assert current.keys() == history[0].keys() == {"id", "content", "occurred_at"}
            assert [item["id"] for item in history] == ["prior"]
            assert [item["note_id"] for item in catalog] == ["prior"]
            assert "user_id" not in catalog[0] and "uncertainty" not in catalog[0]
            return TaskDecision(relation="new", evidence_note_ids=["future", "prior", "else", "prior"])

    resolver = TaskResolver(agents=Reviewer())
    previous = note("prior", "本人的历史")
    future = note("future", "未来的事", 30)
    foreign = note("else", "他人的事", user="other")
    resolver.resolve(previous)
    resolver.resolve(future)
    current = note("now", "补写一篇", 10)
    result = resolver.resolve_context(current, [foreign, future, previous, current])
    assert result.assignments.keys() == {"prior", "now"}
    assert result.current.evidence_note_ids == ["now", "prior"]
    with pytest.raises(ValueError, match="用户"):
        resolver.resolve_context(foreign, [])


def test_context_rejects_mismatched_note_key():
    result = TaskResolver().resolve(note("a", "未确认"))
    with pytest.raises(ValidationError):
        TaskContext(current=result, assignments={"b": result})


def test_offline_agent_preserves_unconfirmed_record():
    agent = AgentSuite(StructuredLLM(Settings(llm_enabled=False)))
    result = TaskResolver(agents=agent).resolve_context(note("x", "写实验报告")).current
    assert result.relation == "uncertain" and result.needs_user_confirmation
    assert result.task_id.startswith("pending-task-") and result.episode_id.startswith(result.task_id)
