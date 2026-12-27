"""Note → 事件提取 → 兴趣地图 → 人物画像复核 → 兴趣恢复。"""
from __future__ import annotations

from typing import Optional
from uuid import uuid4

from .agents import AgentSuite
from .interest_map import InterestMap, recent_interests
from .profile_workflow import ProfileWorkflow, recent_notes
from .schemas import AnalysisResponse, Note, WearableSummary
from .storage import StoragePort


class AnalysisWorkflow:
    def __init__(self, agents: AgentSuite, storage: StoragePort):
        self.agents = agents
        self.storage = storage
        self.interests = InterestMap(agents.llm, storage)
        self.profiles = ProfileWorkflow(agents, storage)

    def _update(self, note: Note, wearable=None):
        version, data = self.interests.update(note, wearable)
        recent = recent_interests(data, note.occurred_at)
        update = self.profiles.from_interests(note, recent, version)
        return data, recent, update

    def update_profile(self, note: Note):
        """与完整分析使用同一条画像更新路径，跳过恢复建议。"""
        return self._update(note)[2]

    def run(self, note: Note, wearable: Optional[WearableSummary] = None) -> AnalysisResponse:
        if wearable and (wearable.user_id != note.user_id or not wearable.consented):
            raise ValueError("请核对穿戴摘要的归属与授权")
        wearable_payload = wearable.model_dump(mode="json", exclude={"user_id"}) if wearable else None
        data, recent, update = self._update(note, wearable_payload)
        event, interest = self.interests.for_note(data, note)
        note_payload = note.model_dump(mode="json", include={"id", "content", "occurred_at"})
        history = [n.model_dump(mode="json", include={"id", "content", "occurred_at"})
                   for n in recent_notes(self.storage, note)]
        long_term = self.agents.long_term(note_payload, history, interest, update.profile.portrait)
        current = self.agents.current_state(note_payload, wearable_payload)
        recovery = self.agents.recovery(note_payload, interest, long_term, current)
        response = AnalysisResponse(
            run_id=uuid4().hex, user_id=note.user_id, note=note, wearable_summary=wearable,
            profile=update.profile.model_dump(mode="json"),
            profile_update=update.model_dump(mode="json", exclude={"profile", "task_context"}),
            module_exchange={
                "direction": "interest_map_to_profile", "window_days": 30,
                "since": recent["since"], "as_of": recent["as_of"],
                "interest_ids": [a["interest_id"] for a in recent["activities"]],
                "profile_reviewed": update.reviewed,
            },
            event=event, interest=interest, long_term=long_term, current_state=current, recovery=recovery,
            safety={"user_choice_required": True, "can_skip": True,
                    "medical_boundary": "生活支持原型，不做诊断和药物建议"},
            status="partial" if update.status == "unavailable" else "completed",
        )
        self.storage.save_run(response.run_id, note.user_id, note.id, response.model_dump(mode="json"))
        return response
