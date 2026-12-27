"""校验任务审查意见并分配项目、经历 ID，不按记录频率猜测任务关系。"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Optional

from .profile_evidence import passages
from .schemas import Note, instant
from .task_models import TaskCatalog, TaskContext, TaskDecision, TaskEvidence, TaskResolution


def _public_note(note: Note) -> dict:
    return note.model_dump(mode="json", include={"id", "occurred_at", "content"})


_EXPLICIT_BOUNDARY = re.compile(
    r"两件事|另一件事|另一项任务|另一个任务|不同任务|不是同一件事|不是一件事|各自(?:是|有)?(?:一件|不同)"
)
_WHOLE_COMPLETION = re.compile(
    r"(?:整份|整个|全部|整体).{0,8}(?:报告|任务|项目|作业|文档|论文|文件|样片|作品)"
    r"(?:已经|已|终于|全部|整体)(?:全部)?(?:完成|做完|写完|交完|提交|导出完)(?:了|毕)?"
    r"|(?:整份|整个|全部|整体)?(?:报告|任务|项目|作业|文档|论文|文件|样片|作品)"
    r"(?:已经|已|终于|都)?(?:全部)?(?:完成|做完|写完|交完|提交|导出完)(?:了|毕)"
    r"|(?:整份|整个|全部|整体)(?:已经|已|终于|都)?(?:完成|做完|写完|交完|提交)(?:了|毕)"
    r"|(?:已经|已|终于)(?:把)?(?:整份|整个|全部)?"
    r"(?:报告|任务|项目|作业|文档|论文|文件|样片|作品)(?:都)?"
    r"(?:完成|做完|写完|交完|提交|导出)(?:了|毕)"
)
_NOT_ACTUAL_COMPLETION = re.compile(
    r"没有|还没|还要|尚未|未能|不代表|没能|没把|没做完|没完成|没交|打算|计划|准备|希望|想(?:要)?|目标是"
)


def _explicit_whole_completion(text: str) -> bool:
    """只接受用户明确陈述的整个交付目标已完成。"""
    for passage in passages(text):
        match = _WHOLE_COMPLETION.search(passage)
        if not match or _NOT_ACTUAL_COMPLETION.search(passage):
            continue
        remainder = passage[match.end():]
        if re.match(r"(?:一页|一项|一条|一格|一章|一步|一部分|部分|局部|第[一二三四五六七八九十\d]|其中)", remainder):
            continue
        return True
    return False


def _directory(assignments: dict[str, TaskResolution]) -> list[dict]:
    """每段经历只传最近一次记录，保留临时经历供后续匹配。"""
    episodes = {item.episode_id: item for item in assignments.values() if item.episode_id}
    fields = {"task_id", "episode_id", "task_name", "task_status", "current_step_status",
              "provisional", "note_id", "occurred_at"}
    return [item.model_dump(mode="json", include=fields) for item in episodes.values()]


def _allocate(prefix: str, used: set, width: int) -> str:
    number = len(used) + 1
    while f"{prefix}-{number:0{width}d}" in used:
        number += 1
    return f"{prefix}-{number:0{width}d}"


class TaskResolver:
    """每个用户独立持有一份 TaskCatalog。模型提议，程序校验和分配 ID。"""

    def __init__(self, catalog: Optional[TaskCatalog] = None, agents=None):
        self.catalog = catalog or TaskCatalog()
        self.agents = agents

    def _visible(self, until: datetime) -> dict[str, TaskResolution]:
        # 补写较早日期时，目录和画像快照均不得展示未来的记录。
        rows = [item for item in self.catalog.assignments.values()
                if item.occurred_at and instant(item.occurred_at) <= instant(until)]
        return {item.note_id: item for item in sorted(rows, key=lambda x: instant(x.occurred_at))}

    def _check_owner(self, note: Note) -> None:
        if self.catalog.user_id is None and not self.catalog.assignments:
            self.catalog.user_id = note.user_id
        if self.catalog.user_id != note.user_id:
            raise ValueError("任务目录与当前用户不匹配")

    def resolve(self, note: Note, decision: Optional[TaskDecision] = None) -> TaskResolution:
        """同一 Note 重试时返回原快照。未知或跨项目 ID 不得默认续接最近经历。"""
        self._check_owner(note)
        saved = self.catalog.assignments
        if note.id in saved:
            return saved[note.id]
        decision = decision or TaskDecision(confidence=0, uncertainty=["尚无任务审查结果"])
        visible = self._visible(note.occurred_at)
        current_passages = passages(note.content)
        valid_passage_ids = [index for index in decision.passage_ids if index < len(current_passages)]
        valid_clues = [clue for clue in [*decision.continuation_evidence, *decision.boundary_evidence]
                       if clue and clue in note.content]
        continuation = [clue for clue in decision.continuation_evidence if clue and clue in note.content]
        boundary = [clue for clue in decision.boundary_evidence if clue and clue in note.content]
        if len(valid_passage_ids) != len(decision.passage_ids):
            uncertainty = list(decision.uncertainty) + ["任务句子索引超出当前笔记范围"]
        else:
            uncertainty = list(decision.uncertainty)
        if len(valid_clues) != len(decision.continuation_evidence) + len(decision.boundary_evidence):
            uncertainty.append("任务关系线索未能在当前笔记原文中定位")
        tasks = {item.task_id for item in visible.values()}
        episodes = {item.episode_id: item for item in visible.values() if item.episode_id}
        relation = decision.relation
        task_id = decision.parent_task_id if relation == "new" else (
            decision.matching_task_id or decision.parent_task_id
        )
        match = episodes.get(decision.matching_episode_id)
        if relation == "continue" and _EXPLICIT_BOUNDARY.search(note.content):
            # 明确的边界语句优先于模型给出的 continue。有效的项目归属保留，
            # 新阶段分配新的 episode_id。无效/缺失目录锚点则创建新任务。
            if match and task_id == match.task_id:
                relation = "new"
            else:
                relation, task_id = "new", None
        if task_id and task_id not in tasks:
            uncertainty.append("引用的项目不在任务目录中")
            relation, task_id = "uncertain", None
        elif relation == "continue" and (not match or not task_id or match.task_id != task_id):
            uncertainty.append("未找到属于该项目的指定经历")
            relation = "uncertain"
        if decision.needs_user_confirmation:
            relation = "uncertain"

        # 未确认片段另存，不覆盖已确认经历的状态。明确续接临时经历时只确认本次，
        # 原 Note 仍保留当时的不确定性，不能因此追加一条独立长期证据。
        provisional = relation == "uncertain"
        if not task_id:
            prefix = "pending-task" if provisional else "task"
            task_id = _allocate(prefix, {item.task_id for item in saved.values()}, 3)
        if relation == "continue":
            episode_id = match.episode_id
        else:
            ids = {item.episode_id for item in saved.values() if item.task_id == task_id}
            episode_id = _allocate(f"{task_id}-episode", ids, 2)

        data = decision.model_dump(include=set(TaskEvidence.model_fields))
        task_status = decision.task_status
        if task_status == "completed" and not _explicit_whole_completion(note.content):
            task_status = "in_progress"
        data.update(passage_ids=valid_passage_ids,
                    continuation_evidence=continuation, boundary_evidence=boundary)
        data.update(relation=relation, task_status=task_status,
                    needs_user_confirmation=provisional, uncertainty=uncertainty,
                    evidence_note_ids=list(dict.fromkeys(
                        [note.id, *(key for key in decision.evidence_note_ids if key in visible)]
                    )))
        result = TaskResolution(**data, note_id=note.id, occurred_at=note.occurred_at,
                                task_id=task_id, episode_id=episode_id, provisional=provisional)
        saved[note.id] = result
        return result

    def task_context(self, note_id: str) -> TaskContext:
        current = self.catalog.assignments[note_id]
        return TaskContext(current=current, assignments=self._visible(current.occurred_at))

    def propose_context(self, note: Note, history: Optional[list[Note]] = None) -> TaskDecision:
        """根据笔记和任务目录判断经历归属，不修改目录。"""
        self._check_owner(note)
        previous = [n for n in history or [] if n.user_id == note.user_id
                    and n.id != note.id and instant(n.occurred_at) <= instant(note.occurred_at)]
        previous.sort(key=lambda n: instant(n.occurred_at))
        if self.agents is None:
            return TaskDecision(confidence=0, uncertainty=["尚无任务审查结果"])
        return self.agents.propose_task(
            _public_note(note), [_public_note(n) for n in previous], _directory(self._visible(note.occurred_at)),
        )

    def resolve_context(self, note: Note, history: Optional[list[Note]] = None) -> TaskContext:
        self._check_owner(note)
        if note.id not in self.catalog.assignments:
            self.resolve(note, self.propose_context(note, history))
        return self.task_context(note.id)
