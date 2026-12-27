"""任务模块独立维护项目、经历及每篇笔记当时的归属。"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, model_validator


Relation = Literal["continue", "new", "uncertain"]
TaskStatus = Literal[
    "planned", "not_started", "in_progress", "paused", "blocked", "completed", "unknown"
]


class TaskEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    relation: Relation = "uncertain"
    task_name: str = Field(default="待澄清任务", min_length=1, max_length=120)
    task_status: TaskStatus = "unknown"
    current_step_status: TaskStatus = "unknown"
    passage_ids: List[NonNegativeInt] = Field(default_factory=list)
    evidence_note_ids: List[str] = Field(default_factory=list)
    continuation_evidence: List[str] = Field(default_factory=list, max_length=8)
    boundary_evidence: List[str] = Field(default_factory=list, max_length=8)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    uncertainty: List[str] = Field(default_factory=list)
    needs_user_confirmation: bool = False


class TaskDecision(TaskEvidence):
    """审查意见只能引用目录中的 ID，不能分配新 ID。"""

    matching_task_id: Optional[str] = None
    matching_episode_id: Optional[str] = None
    parent_task_id: Optional[str] = None
    rationale: str = Field(default="", max_length=400)


class TaskResolution(TaskEvidence):
    """按 Note 保存独立快照，后续继续任务不会覆盖先前的状态。"""

    note_id: str = Field(min_length=1)
    occurred_at: Optional[datetime] = None
    task_id: Optional[str] = None
    episode_id: Optional[str] = None
    provisional: bool = False


class Assignments(BaseModel):
    assignments: Dict[str, TaskResolution] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_note_ids(self):
        if any(key != item.note_id for key, item in self.assignments.items()):
            raise ValueError("任务归属的键和 Note ID 不一致")
        return self


class TaskCatalog(Assignments):
    """持久化时只存逐篇归属，任务与经历的最新状态由它汇总。"""

    user_id: Optional[str] = None


class TaskContext(Assignments):
    """画像只读快照，不携带用户标识和模型内部判断过程。"""

    current: TaskResolution

    @model_validator(mode="after")
    def include_current(self):
        self.assignments[self.current.note_id] = self.current
        return self

    def for_note(self, note_id: str) -> Optional[TaskResolution]:
        return self.assignments.get(note_id)

    def episode_ids(self) -> set[str]:
        return {item.episode_id for item in self.assignments.values() if item.episode_id}
