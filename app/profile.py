"""人物画像 ID。Agent 撰写自我描述，版本、确认状态和证据由程序维护。"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator

from .profile_evidence import Evidence, Quote, independent, resolve_quotes
from .task_models import TaskContext


class Statement(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    dimension: str
    scope: str = Field(min_length=1, max_length=32)
    feature_id: Optional[str] = None
    mechanism: str = Field(min_length=2, max_length=80)
    evidence: List[Quote] = Field(min_length=1, max_length=6)
    description: str = Field(min_length=2, max_length=56, pattern=r"^我[^。；;\n]*。$")
    contradicts_existing: bool = False

    def resolve_evidence(self, note_id: str, sources: Dict[str, dict],
                         task_context: Optional[TaskContext] = None) -> List[Evidence]:
        if not any(q.note_id == note_id for q in self.evidence):
            raise ValueError("请提供本篇的直接依据")
        return resolve_quotes(self.evidence, sources, self.dimension, task_context)

    @field_validator("description")
    @classmethod
    def person_only(cls, value: str) -> str:
        if any(word in value.lower() for word in (
            "note-", "note_", "记录者", "本次", "这次", "今天", "昨天", "昨晚", "上周",
            "第一次", "建议你", "你应该", "无法判断", "信息不足", "\n",
        )):
            raise ValueError("请只写人物特征。缺少依据时省略这项修改。")
        return value


class TraitStatement(Statement):
    dimension: Literal["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]


class AbilityStatement(Statement):
    dimension: Literal["startup", "switching", "time_management", "working_memory", "interruption_recovery"]


class NeedStatement(Statement):
    dimension: Literal["autonomy", "competence", "relatedness"]


class Portrait(BaseModel):
    model_config = ConfigDict(extra="forbid")
    descriptions: List[Statement]

    @model_validator(mode="after")
    def unique_scopes(self):
        if len({(item.dimension, item.scope) for item in self.descriptions}) != len(self.descriptions):
            raise ValueError("同一维度及适用范围只写一段自述")
        return self


class BigFivePortrait(Portrait):
    descriptions: List[TraitStatement]


class ExecutiveFunctionPortrait(Portrait):
    descriptions: List[AbilityStatement]


class SDTPortrait(Portrait):
    descriptions: List[NeedStatement]


# 下面的元数据全部由应用填写，模型没有权限将推测标成已确认。
class Description(BaseModel):
    description: str
    evidence_note_ids: List[str]
    evidence: List[Evidence] = Field(default_factory=list)
    mechanism: str = ""
    contexts: List[str] = Field(default_factory=list)
    # 仅兼容已保存的旧画像。新条目不再要求模型自评。
    confidence: Optional[float] = Field(default=None, exclude_if=lambda v: v is None)
    uncertainty: Optional[str] = Field(default=None, exclude_if=lambda v: v is None)
    inference_mode: Literal["llm", "demo_fallback", "user"]
    model_version: str


class Entry(Description):
    entry_id: str = Field(default_factory=lambda: uuid4().hex)
    scope: str = "通用"
    user_confirmed: bool = False
    pending_conflict: Optional[Description] = None

    @computed_field
    @property
    def episode_ids(self) -> List[str]:
        """只读兼容字段，唯一来源是逐条引用里的任务模块 episode_id。"""
        return list(dict.fromkeys(q.episode_id for q in self.evidence if q.episode_id))

    def established(self, dimension: str) -> bool:
        # 多次紧张仍不足以确定本人如何理解自己的压力反应。
        return self.user_confirmed or (dimension != "neuroticism" and independent(self.evidence))


class Section(BaseModel):
    theory: str
    dimensions: Dict[str, List[Entry]] = Field(default_factory=dict)

    @field_validator("dimensions", mode="before")
    @classmethod
    def read_legacy(cls, values):
        # 旧画像每个维度只有一条。重复读取时旧条目的编号必须一致。
        return {
            key: [dict(items, entry_id=f"legacy-{key}", scope="旧画像")]
            if isinstance(items, dict) else items
            for key, items in values.items()
        }

    def entries(self):
        for items in self.dimensions.values():
            yield from items


class UserProfile(BaseModel):
    user_id: str = Field(min_length=1)
    version: int = Field(default=0, ge=0)
    updated_at: Optional[datetime] = None
    big_five: Section = Field(default_factory=lambda: Section(theory="Big Five"))
    executive_function: Section = Field(default_factory=lambda: Section(theory="ADHD executive function"))
    self_determination: Section = Field(default_factory=lambda: Section(theory="Self-Determination Theory"))

    def _view(self, established: bool) -> Dict[str, List[str]]:
        return {
            key: [e.description for dimension, group in getattr(self, key).dimensions.items()
                  for e in group if not e.pending_conflict and e.established(dimension) == established]
            for key in PORTRAIT_TYPES
        }

    @computed_field
    @property
    def portrait(self) -> Dict[str, List[str]]:
        return self._view(True)

    @computed_field
    @property
    def candidates(self) -> Dict[str, List[str]]:
        return self._view(False)

    def advance(self) -> None:
        self.version += 1
        self.updated_at = datetime.now(timezone.utc)


PORTRAIT_TYPES = {
    "big_five": BigFivePortrait,
    "executive_function": ExecutiveFunctionPortrait,
    "self_determination": SDTPortrait,
}


class Proposal(BaseModel):
    inference_mode: Literal["llm", "demo_fallback", "unavailable"]
    model_version: str
    descriptions: List[Statement]


class ProfileUpdate(BaseModel):
    status: Literal["updated", "unchanged", "duplicate", "unavailable"]
    previous_version: int
    reviewed: bool = Field(default=False, exclude=True)
    profile: UserProfile
    agent_text: Dict[str, str] = Field(default_factory=dict)
    # 仅供测试核对原始依据，不向普通调用方展示模型内部结构。
    sources: Dict[str, List[dict]] = Field(default_factory=dict, exclude=True)
    agent_modes: Dict[str, str] = Field(default_factory=dict)
    skipped: List[str] = Field(default_factory=list)
    # 任务模块快照，仅作为画像与下游兴趣模块之间的结构化接口。
    task_context: Dict[str, Any] = Field(default_factory=dict)


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    version: int = Field(ge=0)
    section: Literal["big_five", "executive_function", "self_determination"]
    dimension: str
    entry_id: Optional[str] = None
    action: Literal["confirm", "accept_alternative", "edit", "remove"]
    description: Optional[str] = Field(default=None, min_length=2, max_length=120)

    @model_validator(mode="after")
    def edit_text(self):
        if (self.action == "edit") != (self.description is not None):
            raise ValueError("仅 edit 需要提交 description")
        return self


class ProfileChanged(Exception):
    """另一个请求已更新画像，客户端需要读取最新版本。"""
