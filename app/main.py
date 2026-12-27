from __future__ import annotations

from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .agents import AgentSuite
from .classification import TAXONOMY
from .config import settings
from .llm import AnalysisUnavailable, StructuredLLM
from .profile import ProfileChanged, ProfileUpdate, Review, UserProfile
from .schemas import (
    AnalyzeRequest,
    AnalysisResponse,
    FeedbackCreate,
    Note,
    NoteCreate,
    WearableSummary,
    WearableSummaryCreate,
)
from .storage import Storage
from .workflow import AnalysisWorkflow


storage = Storage(settings.database_file)
agents = AgentSuite(StructuredLLM(settings))
workflow = AnalysisWorkflow(agents, storage)

app = FastAPI(
    title="ADHD Interest Recovery Agent Platform",
    version="0.1.0",
    description="面向成年后确诊 ADHD 大学生的 Note、事件与兴趣恢复工作流接口",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.frontend_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "llm_enabled": agents.llm.enabled, "database": str(settings.database_file)}


@app.post("/notes", response_model=Note)
def create_note(payload: NoteCreate) -> Note:
    note = Note(**payload.model_dump())
    return storage.save_note(note)


@app.post("/wearables/summaries", response_model=WearableSummary)
def create_wearable_summary(payload: WearableSummaryCreate) -> WearableSummary:
    if not payload.consented:
        raise HTTPException(status_code=400, detail="需要用户同意后才能保存穿戴摘要")
    return storage.save_wearable(WearableSummary(**payload.model_dump()))


class ProfileInput(BaseModel):
    note_id: str = Field(min_length=1)


def owned_note(user_id: str, note_id: str) -> Note:
    note = storage.get_note(note_id)
    if not note or note.user_id != user_id:
        raise HTTPException(status_code=404, detail="未找到当前用户的 Note")
    return note


@app.exception_handler(ProfileChanged)
async def profile_changed(request, error):
    return JSONResponse(status_code=409, content={"detail": "画像或兴趣地图已更新，请读取最新版本后重试"})


@app.exception_handler(AnalysisUnavailable)
async def model_unavailable(request, error):
    return JSONResponse(status_code=503, content={"detail": "本轮分析未完成，可使用同一 Note 重试"})


@app.get("/interests/{user_id}")
def get_interests(user_id: str) -> Dict[str, Any]:
    """返回已保存的完整时间线与待确认事件，不触发模型。"""
    version, data = workflow.interests.read(user_id)
    return {"version": version, "taxonomy": TAXONOMY, "activities": list(data["activities"].values()),
            "pending": data["pending"]}


@app.get("/profiles/{user_id}", response_model=UserProfile)
def get_profile(user_id: str) -> UserProfile:
    return workflow.profiles.get(user_id)


@app.post("/profiles/{user_id}/update", response_model=ProfileUpdate)
def update_profile(user_id: str, payload: ProfileInput) -> ProfileUpdate:
    """使用兴趣地图的近期更新复核画像，重复调用同一笔记可安全重试。"""
    return workflow.update_profile(owned_note(user_id, payload.note_id))


@app.post("/profiles/{user_id}/review", response_model=UserProfile)
def review_profile(user_id: str, payload: Review) -> UserProfile:
    try:
        return workflow.profiles.review(user_id, payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/analyze", response_model=AnalysisResponse)
def analyze(payload: AnalyzeRequest) -> AnalysisResponse:
    note = owned_note(payload.user_id, payload.note_id) if payload.note_id else None
    if note is None and payload.content:
        note = storage.save_note(
            Note(
                user_id=payload.user_id,
                content=payload.content,
                occurred_at=payload.occurred_at or NoteCreate.model_fields["occurred_at"].default_factory(),
            )
        )
    if note is None:
        raise HTTPException(status_code=400, detail="请提供有效 note_id 或 content")

    wearable = storage.get_wearable(payload.wearable_summary_id) if payload.wearable_summary_id else None
    if payload.wearable_summary_id and (not wearable or wearable.user_id != note.user_id or not wearable.consented):
        raise HTTPException(status_code=404, detail="未找到当前用户已授权的穿戴摘要")
    if payload.wearable_summary:
        if payload.wearable_summary.user_id != note.user_id:
            raise HTTPException(status_code=400, detail="穿戴摘要与笔记用户不一致")
        if not payload.wearable_summary.consented:
            raise HTTPException(status_code=400, detail="需要用户同意后才能使用穿戴摘要")
        wearable = storage.save_wearable(WearableSummary(**payload.wearable_summary.model_dump()))
    return workflow.run(note, wearable)


@app.get("/runs/{run_id}")
def get_run(run_id: str) -> Dict[str, Any]:
    result = storage.get_run(run_id)
    if result is None:
        raise HTTPException(status_code=404, detail="运行记录不存在")
    return result


@app.post("/feedback")
def create_feedback(payload: FeedbackCreate) -> Dict[str, str]:
    if storage.get_run(payload.run_id) is None:
        raise HTTPException(status_code=404, detail="运行记录不存在")
    storage.save_feedback(payload)
    return {"status": "saved"}
