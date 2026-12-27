"""从笔记定位原文。只校验出处和范围，不替用户判断情绪。"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from .task_models import Relation, TaskContext


def passages(text: str) -> list[str]:
    """保留原文顺序和句内时间，避免把相邻活动的感受拼成同一句证据。"""
    return [part.strip() for part in re.split(r"(?<=[。！？；!?;])|\n+", text) if part.strip()]


class Quote(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    note_id: str
    # 兼容旧的回放提议，不能以名称归并经历。
    episode: Optional[str] = Field(default=None, max_length=120)
    episode_id: Optional[str] = None
    activity: str = Field(min_length=1, max_length=120)
    feeling: str = Field(default="", max_length=40)
    link: Literal["direct", "unclear", "adjacent", "inferred"]

    def locate(self, text: str, dimension: str) -> str:
        if self.link == "direct" and dimension in ("competence", "neuroticism") and not self.feeling:
            raise ValueError("胜任感和压力反应需要本人直接表达的感受")
        matches = [part for part in passages(text) if self.activity in part and self.feeling in part]
        if len(matches) != 1:
            raise ValueError("活动和感受须能在所引笔记中唯一定位同一句原文")
        return matches[0]


class Evidence(Quote):
    # 原句与时间取自保存的笔记，模型只提交定位片段。
    excerpt: str
    occurred_at: datetime
    interest_id: Optional[str] = Field(default=None, exclude_if=lambda v: v is None)
    event_id: Optional[str] = Field(default=None, exclude_if=lambda v: v is None)
    event_kind: Optional[str] = Field(default=None, exclude_if=lambda v: v is None)
    task_id: Optional[str] = None
    task_relation: Optional[Relation] = None
    task_needs_user_confirmation: bool = False


def resolve_quotes(quotes: list[Quote], sources: dict, dimension: str,
                   task_context: Optional[TaskContext] = None) -> list[Evidence]:
    """以笔记 ID 和句子位置核对归属。其余活动仍可保留原文，但不绑定主经历。"""
    result = []
    for quote in quotes:
        if quote.note_id not in sources:
            raise ValueError("使用了输入之外的笔记")
        source = sources[quote.note_id]
        excerpt = quote.locate(source["content"], dimension)
        if "map_events" in source:
            if quote.episode_id:
                raise ValueError("画像不能指定经历 ID")
            events = [e for e in source["map_events"] if excerpt in passages(e["evidence"])]
            if len(events) != 1:
                raise ValueError("引文须能唯一定位兴趣地图中的事件")
            event = events[0]
            result.append(Evidence(
                **quote.model_dump(exclude={"episode", "episode_id"}), excerpt=excerpt,
                occurred_at=event["occurred_at"], interest_id=event["interest_id"],
                event_id=event["event_id"], event_kind=event["kind"],
            ))
            continue
        assignment = task_context.for_note(quote.note_id) if task_context else None
        if assignment and passages(source["content"]).index(excerpt) not in assignment.passage_ids:
            assignment = None
        if quote.episode_id and (not assignment or quote.episode_id != assignment.episode_id):
            raise ValueError("引用的经历 ID 与任务模块的原句归属不一致")
        result.append(Evidence(
            **quote.model_dump(exclude={"episode", "episode_id"}),
            excerpt=excerpt, occurred_at=source["occurred_at"],
            episode=assignment.task_name if assignment else None,
            task_id=assignment.task_id if assignment else None,
            episode_id=assignment.episode_id if assignment else None,
            task_relation=assignment.relation if assignment else None,
            task_needs_user_confirmation=bool(assignment and (
                assignment.needs_user_confirmation or assignment.provisional
            )),
        ))
    return result


def independent(evidence: list[Evidence]) -> bool:
    """只计跨日的不同明确经历。单条待确认引文不会抹去已经成立的证据。"""
    # 同一兴趣也可以有多次独立行动。意愿、计划只作为背景，不能累加为行动证据。
    mapped = [q for q in evidence if q.event_id and q.interest_id
              and q.event_kind not in ("desire", "plan", "unknown")]
    if any(a.event_id != b.event_id and a.note_id != b.note_id
           and a.occurred_at.date() != b.occurred_at.date()
           and a.excerpt not in b.excerpt and b.excerpt not in a.excerpt
           for i, a in enumerate(mapped) for b in mapped[:i]):
        return True
    eligible = [q for q in evidence if q.task_id and q.episode_id
                and q.task_relation in ("new", "continue") and not q.task_needs_user_confirmation]
    return any(
        a.occurred_at.date() != b.occurred_at.date()
        and (a.task_id, a.episode_id) != (b.task_id, b.episode_id)
        and a.excerpt not in b.excerpt and b.excerpt not in a.excerpt
        for i, a in enumerate(eligible) for b in eligible[:i]
    )
