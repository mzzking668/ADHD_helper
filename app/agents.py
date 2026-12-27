from __future__ import annotations

from typing import Any, Dict, List, Optional, Type, TypeVar

from pydantic import BaseModel

from .llm import StructuredLLM
from .prompts import render_prompt
from .profile import PORTRAIT_TYPES, Proposal
from .profile_demo_rules import demo_descriptions
from .schemas import (
    CurrentState,
    LongTermContext,
    RecoveryOption,
    RecoveryResult,
)
from .task_models import TaskDecision

T = TypeVar("T", bound=BaseModel)


class TaskUnavailable(Exception):
    """任务模型暂时不可用，本轮不提交到正式目录。"""


def evidence_ids(note: Dict[str, Any], history: Optional[List[Dict[str, Any]]] = None) -> List[str]:
    """返回去重后的证据 Note ID。画像 Agent 可以使用跨时间记录。"""
    ids: List[str] = []
    for item in [note, *(history or [])]:
        value = item.get("id")
        if value is not None and str(value) not in ids:
            ids.append(str(value))
    return ids


def text_of(note: Dict[str, Any]) -> str:
    return str(note.get("content", "")).strip()


class AgentSuite:
    def __init__(self, llm: StructuredLLM):
        self.llm = llm

    def _run(self, schema: Type[T], agent_key: str, note: Dict[str, Any], fallback: T, context: Dict[str, Any]) -> T:
        instructions, prompt = render_prompt(agent_key, note, context)
        result = self.llm.run(schema, instructions, prompt)
        return result or fallback

    def propose_profile(self, section: str, note: dict, history: List[dict], profile: dict,
                        task_context: Optional[dict] = None, *,
                        peer_context: Optional[dict] = None,
                        previous_draft: Optional[dict] = None) -> Proposal:
        """三条并行分支各绑定专属提示词和自述结构。"""
        schema = PORTRAIT_TYPES[section]
        key = "sdt" if section == "self_determination" else section
        if not self.llm.settings.llm_enabled:
            descriptions = demo_descriptions(section, note)
            draft = schema.model_validate({"descriptions": descriptions})
            return Proposal(inference_mode="demo_fallback", model_version="demo-profile-v2",
                            descriptions=draft.descriptions)
        instructions, prompt = render_prompt(key, note, {
            "history": history, "profile": profile, "task_context": task_context or {},
            "peer_context": peer_context or {}, "previous_draft": previous_draft or {},
        })

        # 合并时逐条查找原句，一条定位失败不影响其他自述。
        draft = self.llm.run(schema, instructions, prompt)
        return Proposal(
            inference_mode="llm" if draft is not None else "unavailable",
            model_version=self.llm.settings.model_name,
            descriptions=draft.descriptions if draft is not None else [],
        )

    def propose_task(self, note: dict, history: List[dict], catalog: List[dict]) -> TaskDecision:
        """任务目录由 TaskResolver 写入。模型故障与证据不足需要分别处理。"""
        if not self.llm.settings.llm_enabled:
            return TaskDecision(relation="uncertain", evidence_note_ids=[note["id"]],
                                confidence=0, needs_user_confirmation=True,
                                uncertainty=["离线演示未评估任务归属"])
        instructions, prompt = render_prompt("task", note, {
            "history": history[-12:], "known_tasks": catalog,
        })
        result = self.llm.run(TaskDecision, instructions, prompt)
        if result is None:
            raise TaskUnavailable()
        return result

    def long_term(self, note: Dict[str, Any], history: List[Dict[str, Any]], interest: Dict[str, Any], portrait: Optional[dict] = None) -> Dict[str, Any]:
        all_text = " ".join(str(item.get("content", "")) for item in history)
        protective = ["用户愿意记录体验并主动选择"]
        if any(w in all_text for w in ("朋友", "一起", "社团")):
            protective.append("同伴或社群可能是保护因素")
        fallback = LongTermContext(
            presenting=[f"当前 Note 讨论了 {interest.get('interest_name', '一项兴趣')}"],
            predisposing=["需要更多跨时间记录，暂不形成稳定标签"],
            precipitating=["近期任务、作息或情绪变化可能触发中断"],
            perpetuating=["中断后缺少低负担回归路径"],
            protective=protective,
            summary="长期整合仅用于生成可讨论的假设，需用户持续校准。",
            evidence_note_ids=evidence_ids(note, history),
            confidence=0.35,
            uncertainty=["当前历史样本有限", "不把 5P 结果当作临床诊断"],
        )
        return self._run(LongTermContext, "long_term", note, fallback, {"history": history, "interest": interest, "profile_hypotheses": portrait or {}}).model_dump()

    def current_state(self, note: Dict[str, Any], wearable: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        text = text_of(note)
        energy = "低" if any(w in text for w in ("累", "困", "疲惫")) else "未自评"
        sleep_context = "低于个人基线" if wearable and (wearable.get("sleep_delta_hours") or 0) < -1 else "无足够睡眠摘要"
        fallback = CurrentState(
            energy=energy,
            available_minutes=15,
            sleep_context=sleep_context,
            schedule_context="需要用户提供当下课程或日程",
            support_intensity="low" if energy == "低" else "medium",
            rationale="建议强度由用户当下精力、时间和选择偏好共同决定。",
            evidence_note_ids=evidence_ids(note),
            confidence=0.45,
            uncertainty=["穿戴摘要不能替代主观精力反馈"],
        )
        return self._run(CurrentState, "current_state", note, fallback, {"wearable": wearable or {}}).model_dump()

    def recovery(self, note: Dict[str, Any], interest: Dict[str, Any], long_term: Dict[str, Any], current: Dict[str, Any]) -> Dict[str, Any]:
        name = interest.get("interest_name") or "这项兴趣"
        minutes = int(current.get("available_minutes") or 15)
        low_energy = current.get("energy") == "低"
        options = [
            RecoveryOption(
                action_type="resume_small",
                title=f"只做 {name} 的最小一步",
                rationale="保留回到兴趣的线索，先降低启动成本。",
                estimated_minutes=min(minutes, 10),
            ),
            RecoveryOption(
                action_type="change_form",
                title=f"换一种更轻松的 {name} 形式",
                rationale="先恢复愉快和投入感，再考虑完整任务。",
                estimated_minutes=min(minutes, 15),
            ),
            RecoveryOption(
                action_type="pause",
                title="今天先暂停并记录原因",
                rationale="暂停也是有效选择，留下下次回归线索。",
                estimated_minutes=3,
            ),
        ]
        fallback = RecoveryResult(
            options=options,
            preferred_start="优先选择最小一步" if not low_energy else "优先选择换形式或暂停",
            caution="建议仅供自主选择。若持续影响学习、生活或安全，请联系专业人员。",
            evidence_note_ids=list({*interest.get("evidence_note_ids", []), *long_term.get("evidence_note_ids", []), *current.get("evidence_note_ids", [])}),
            confidence=0.45,
            uncertainty=["系统没有测量真实完成难度", "需要根据用户反馈调整"],
        )
        return self._run(RecoveryResult, "recovery", note, fallback, {"interest": interest, "long_term": long_term, "current": current}).model_dump()
