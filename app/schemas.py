from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def instant(value: Union[str, datetime]) -> datetime:
    """解析时间戳。未标注时区的历史记录沿用 UTC。"""
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


class EvidenceBase(BaseModel):
    evidence_note_ids: List[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    uncertainty: List[str] = Field(default_factory=list)
    user_confirmed: bool = False
    model_version: str = "demo-heuristic-v1"
    inference_mode: str = "demo_fallback"
    created_at: datetime = Field(default_factory=utc_now)


class NoteCreate(BaseModel):
    user_id: str = "demo-user"
    content: str = Field(min_length=1, max_length=10000)
    occurred_at: datetime = Field(default_factory=utc_now)
    source: str = "manual"
    tags: List[str] = Field(default_factory=list)


class Note(NoteCreate):
    id: str = Field(default_factory=lambda: str(uuid4()))


class WearableSummaryCreate(BaseModel):
    user_id: str = "demo-user"
    timestamp: datetime = Field(default_factory=utc_now)
    sleep_delta_hours: Optional[float] = None
    activity_delta: Optional[float] = None
    heart_rate_baseline_delta: Optional[float] = None
    data_quality: str = "unknown"
    source_device: str = "unspecified"
    consented: bool = False


class WearableSummary(WearableSummaryCreate):
    id: str = Field(default_factory=lambda: str(uuid4()))


class LongTermContext(EvidenceBase):
    theory: str = "5P formulation"
    presenting: List[str] = Field(default_factory=list)
    predisposing: List[str] = Field(default_factory=list)
    precipitating: List[str] = Field(default_factory=list)
    perpetuating: List[str] = Field(default_factory=list)
    protective: List[str] = Field(default_factory=list)
    summary: str = ""


class CurrentState(EvidenceBase):
    theory: str = "EMA/JITAI state assessment"
    energy: str = "unknown"
    available_minutes: Optional[int] = None
    sleep_context: str = "unknown"
    schedule_context: str = "unknown"
    support_intensity: str = "low"
    rationale: str = ""


class RecoveryOption(BaseModel):
    action_type: str
    title: str
    rationale: str
    estimated_minutes: int = Field(ge=1, le=180)
    user_can_skip: bool = True


class RecoveryResult(EvidenceBase):
    theory: str = "PEO and behavioral activation"
    options: List[RecoveryOption] = Field(default_factory=list)
    preferred_start: str = ""
    caution: str = ""


class AnalyzeRequest(BaseModel):
    user_id: str = "demo-user"
    note_id: Optional[str] = None
    content: Optional[str] = Field(default=None, min_length=1, max_length=10000)
    occurred_at: Optional[datetime] = None
    wearable_summary_id: Optional[str] = None
    wearable_summary: Optional[WearableSummaryCreate] = None


class FeedbackCreate(BaseModel):
    user_id: str = "demo-user"
    run_id: str
    selected_action: Optional[str] = None
    completed: Optional[bool] = None
    felt_helpful: Optional[bool] = None
    reason: Optional[str] = None
    free_text: Optional[str] = None


class AnalysisResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    run_id: str
    user_id: str
    note: Note
    wearable_summary: Optional[WearableSummary] = None
    profile: Dict[str, Any] = Field(default_factory=dict)
    profile_update: Dict[str, Any] = Field(default_factory=dict)
    module_exchange: Dict[str, Any] = Field(default_factory=dict)
    event: Dict[str, Any] = Field(default_factory=dict)
    interest: Dict[str, Any] = Field(default_factory=dict)
    long_term: Dict[str, Any] = Field(default_factory=dict)
    current_state: Dict[str, Any] = Field(default_factory=dict)
    recovery: Dict[str, Any] = Field(default_factory=dict)
    safety: Dict[str, Any] = Field(default_factory=dict)
    status: str = "completed"
