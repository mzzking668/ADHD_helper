"""三个画像分区并行起草和复核，旧的任务回放接口单独保留。"""
from __future__ import annotations

from typing import List, Optional

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from .agents import AgentSuite, TaskUnavailable
from .profile import (
    PORTRAIT_TYPES, ProfileChanged, ProfileUpdate, Proposal, Review, UserProfile,
)
from .profile_memory import apply_review, merge_profile
from .task_models import TaskCatalog, TaskContext
from .task_resolver import TaskResolver
from .schemas import Note, instant
from .storage import StoragePort


class ProfileState(TypedDict, total=False):
    note: dict
    history: List[dict]
    profile: dict
    task_context: dict
    peer_context: dict
    previous_draft: dict
    big_five: dict
    executive_function: dict
    self_determination: dict


def recent_notes(storage: StoragePort, note: Note) -> List[Note]:
    return [
        item for item in storage.list_notes(note.user_id, limit=31, until=note.occurred_at)
        if item.user_id == note.user_id and item.id != note.id and instant(item.occurred_at) <= instant(note.occurred_at)
    ][:30]


class ProfileWorkflow:
    def __init__(self, agents: AgentSuite, storage: StoragePort):
        self.storage = storage
        self.agents = agents
        self.demo = not agents.llm.settings.llm_enabled

        def branch(section):
            def propose(state: ProfileState) -> dict:
                draft = agents.propose_profile(
                    section, state["note"], state["history"], state["profile"],
                    state.get("task_context"), peer_context=state.get("peer_context"),
                    previous_draft=state.get("previous_draft", {}).get(section, {}),
                )
                return {section: draft.model_dump(mode="json")}
            return propose

        graph = StateGraph(ProfileState)
        for key in PORTRAIT_TYPES:
            name = "propose_" + key
            graph.add_node(name, branch(key))
            graph.add_edge(START, name)
            graph.add_edge(name, END)
        self.graph = graph.compile()

    def get(self, user_id: str) -> UserProfile:
        return self._load(user_id, self.storage.get_profile(user_id, demo=self.demo))

    @staticmethod
    def _load(user_id: str, saved: Optional[dict]) -> UserProfile:
        profile = UserProfile.model_validate(saved) if saved else UserProfile(user_id=user_id)
        if profile.user_id != user_id:
            raise ValueError("画像与用户不匹配")
        return profile

    def review(self, user_id: str, review: Review) -> UserProfile:
        old = self.get(user_id)
        edited = apply_review(old, review)
        if edited is not old and not self.storage.commit_profile(
            user_id, old.version, edited.model_dump(mode="json"), demo=self.demo
        ):
            raise ProfileChanged()
        return edited

    def propose(self, note: dict, history: List[dict], profile: UserProfile, *,
                task_context: Optional[dict] = None, peer_context: Optional[dict] = None,
                previous_draft: Optional[dict] = None) -> dict[str, Proposal]:
        """画像模块分析/复核自己的分区，不写数据库，也不改其他模块状态。"""
        snapshot = profile.model_dump(mode="json", exclude={"user_id", "portrait", "candidates"})
        state = self.graph.invoke({
            "profile": snapshot, "note": note, "history": history,
            "task_context": task_context or {}, "peer_context": peer_context or {},
            "previous_draft": previous_draft or {},
        })
        return {key: Proposal.model_validate(state[key]) for key in PORTRAIT_TYPES}

    def from_interests(self, note: Note, recent: dict, version: int) -> ProfileUpdate:
        """只取近期地图事件的原文。按 Note 归拢证据，不读取整篇历史或未归类事件。"""
        saved = self.storage.get_profile(note.user_id, demo=self.demo)
        old = self._load(note.user_id, saved)
        if self.storage.profile_processed(note.user_id, note.id, demo=self.demo):
            return ProfileUpdate(status="duplicate", previous_version=old.version, profile=old)

        sources = {}
        for item in recent["activities"]:
            for event in item["timeline"]:
                row = sources.setdefault(event["note_id"], {
                    "id": event["note_id"], "occurred_at": event["recorded_at"],
                    "map_events": [],
                })
                row["map_events"].append({**event, "interest_id": item["interest_id"]})
        for row in sources.values():
            row["content"] = "\n".join(e["evidence"] for e in row["map_events"])

        current = sources.pop(note.id, None)
        if current:
            history = sorted(sources.values(), key=lambda row: instant(row["occurred_at"]), reverse=True)
            # 原文和活动目录用于起草。第二轮再读 COM-B / ABC 并检查反例。
            draft_context = {**recent, "activities": [
                {k: v for k, v in activity.items() if k not in ("comb", "cbt_abc")}
                for activity in recent["activities"]
            ]}
            draft = self.propose(current, history, old, peer_context=draft_context)
            if any(p.inference_mode == "unavailable" for p in draft.values()):
                return ProfileUpdate(status="unavailable", previous_version=old.version, profile=old,
                                     agent_modes={k: p.inference_mode for k, p in draft.items()})
            final = self.propose(
                current, history, old, peer_context=recent,
                previous_draft={key: p.model_dump(mode="json", include={"descriptions"})
                                for key, p in draft.items()},
            )
            result = merge_profile(old, final, current, history)
            if result.status == "unavailable":
                return result
            result.reviewed = True
        else:
            result = ProfileUpdate(status="unchanged", previous_version=old.version, profile=old)

        snapshot = saved if saved and result.status == "unchanged" else result.profile.model_dump(mode="json")
        if not self.storage.commit_profile(note.user_id, old.version, snapshot, note.id, demo=self.demo,
                                           expected_map_version=version):
            raise ProfileChanged()
        return result

    def update(self, note: Note, history: Optional[List[Note]] = None, *,
               task_context: Optional[TaskContext] = None) -> ProfileUpdate:
        """兼容按任务快照更新画像的调用。线上接口统一使用 from_interests。"""
        def duplicate():
            profile = self.get(note.user_id)
            _, catalog = self.storage.get_task_catalog(note.user_id, demo=self.demo)
            current = (catalog or {}).get("assignments", {}).get(note.id)
            return ProfileUpdate(status="duplicate", previous_version=profile.version, profile=profile,
                                 task_context={"current": current} if current else {})

        if self.storage.profile_processed(note.user_id, note.id, demo=self.demo):
            return duplicate()
        saved = self.storage.get_profile(note.user_id, demo=self.demo)
        old = self._load(note.user_id, saved)
        if history is None:
            history = recent_notes(self.storage, note)
        sources = {n.id: n for n in history if n.user_id == note.user_id
                   and n.id != note.id and instant(n.occurred_at) <= instant(note.occurred_at)}
        history = sorted(sources.values(), key=lambda n: instant(n.occurred_at), reverse=True)[:30]

        task_catalog = task_version = None
        if task_context is None:
            task_version, data = self.storage.get_task_catalog(note.user_id, demo=self.demo)
            catalog = TaskCatalog.model_validate(data) if data else TaskCatalog()
            resolver = TaskResolver(catalog=catalog, agents=self.agents)
            try:
                task_context = resolver.resolve_context(note, history)
            except TaskUnavailable:
                return ProfileUpdate(status="unavailable", previous_version=old.version, profile=old,
                                     agent_modes={"task": "unavailable"})
            task_catalog = resolver.catalog.model_dump(mode="json")
        elif task_context.current.note_id != note.id:
            raise ValueError("任务归属与当前笔记不匹配")

        fields = {"id", "content", "occurred_at"}
        current = note.model_dump(mode="json", include=fields)
        prior = [n.model_dump(mode="json", include=fields) for n in history]
        proposals = self.propose(
            current, prior, old,
            task_context={key: value.model_dump(mode="json") for key, value in task_context.assignments.items()},
        )
        update = merge_profile(old, proposals, current, prior, task_context)
        if update.status == "unavailable":
            return update
        snapshot = saved if saved and update.status == "unchanged" else update.profile.model_dump(mode="json")
        if self.storage.commit_profile(
            note.user_id, old.version, snapshot, note.id, demo=self.demo,
            task_catalog=task_catalog, expected_task_version=task_version,
        ):
            return update
        if self.storage.profile_processed(note.user_id, note.id, demo=self.demo):
            return duplicate()
        raise ProfileChanged()
