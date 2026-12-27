"""同一版本上合并画像和处理本人修订。不调用模型或数据库。"""
from __future__ import annotations

from .profile import (
    PORTRAIT_TYPES, Description, Entry, ProfileChanged, ProfileUpdate,
    Proposal, Review, Statement, UserProfile,
)
from typing import Optional

from .profile_evidence import Evidence, independent
from .task_models import TaskContext


def apply_review(profile: UserProfile, review: Review) -> UserProfile:
    if profile.version != review.version:
        raise ProfileChanged()
    updated = profile.model_copy(deep=True)
    entries = getattr(updated, review.section).dimensions
    group = entries.get(review.dimension, [])
    if not review.entry_id and len(group) > 1:
        raise ValueError("该维度有多条描述，请指定 entry_id")
    entry = next((e for e in group if review.entry_id is None or e.entry_id == review.entry_id), None)
    if not entry:
        raise ValueError("找不到指定的画像条目")
    if review.action == "remove":
        group.remove(entry)
        if not group:
            del entries[review.dimension]
    elif review.action == "edit":
        group[group.index(entry)] = Entry(
            entry_id=entry.entry_id, scope=entry.scope, description=review.description,
            evidence_note_ids=[],
            inference_mode="user", model_version="user", user_confirmed=True,
        )
    elif review.action == "accept_alternative":
        if not entry.pending_conflict:
            raise ValueError("该维度没有待确认的备选描述")
        group[group.index(entry)] = Entry(
            entry_id=entry.entry_id, scope=entry.scope, **entry.pending_conflict.model_dump(), user_confirmed=True
        )
    else:
        if entry.user_confirmed and entry.pending_conflict is None:
            return profile
        entry.pending_conflict = None
        entry.user_confirmed = True
    updated.advance()
    return updated


def _description(item: Statement, proposal: Proposal, quotes: list[Evidence]) -> Description:
    return Description(
        description=item.description, evidence=quotes,
        evidence_note_ids=list(dict.fromkeys(q.note_id for q in quotes)),
        mechanism=item.mechanism, contexts=[item.scope],
        inference_mode=proposal.inference_mode, model_version=proposal.model_version,
    )


def _feature(profile: UserProfile, section: str, item: Statement) -> Optional[Entry]:
    entries = list(getattr(profile, section).entries())
    if item.feature_id:
        found = next((entry for entry in entries if entry.entry_id == item.feature_id), None)
        if found and found in getattr(profile, section).dimensions.get(item.dimension, []):
            return found
        return None
    return next((entry for entry in getattr(profile, section).dimensions.get(item.dimension, [])
                 if entry.scope == item.scope), None)


def _append_evidence(current: Entry, new: Description) -> None:
    # 同一原句再引用时只保留一份。如果后来明确了任务归属，替换原来的未绑定引用。
    by_quote = {(q.note_id, q.excerpt): q for q in current.evidence}
    for quote in new.evidence:
        key = (quote.note_id, quote.excerpt)
        if key not in by_quote or quote.episode_id:
            by_quote[key] = quote
    current.evidence = list(by_quote.values())
    current.evidence_note_ids = list(dict.fromkeys(q.note_id for q in current.evidence))


def _store(profile: UserProfile, section: str, item: Statement, desc: Description) -> str:
    """Stable feature IDs preserve one mechanism across scopes. New IDs are assigned here."""
    groups = getattr(profile, section).dimensions
    group = groups.get(item.dimension, [])
    current = _feature(profile, section, item)
    if item.feature_id and current is None:
        return "画像特征 ID 不存在或不属于当前维度"
    if any(e.description == desc.description and e is not current
           for key in PORTRAIT_TYPES for e in getattr(profile, key).entries()):
        return "与已有维度的自述重复"
    if current is None:
        if item.contradicts_existing:
            return "反例没有对应的旧条目"
        groups.setdefault(item.dimension, []).append(Entry(scope=item.scope, **desc.model_dump()))
        return ""
    if current.pending_conflict:
        return "已有待确认的分歧"
    if current.description == desc.description:
        if item.contradicts_existing:
            return "反例不能作为原句的新增依据"
        current.contexts = list(dict.fromkeys([*current.contexts, current.scope, item.scope]))
        if item.mechanism:
            current.mechanism = item.mechanism
        _append_evidence(current, desc)
    elif current.user_confirmed or item.contradicts_existing:
        current.pending_conflict = desc
        return "备选表述待本人确认"
    elif current.established(item.dimension) and not independent(desc.evidence):
        return "新证据不足以替换长期描述"
    else:
        # 改写后的句子须独立成立，不能借用未经重新引用的旧证据。
        group[group.index(current)] = Entry(
            entry_id=current.entry_id, scope=item.scope, **desc.model_dump(),
        )
    return ""


def merge_profile(old: UserProfile, proposals: dict[str, Proposal], note: dict, history: list[dict],
                  task_context: Optional[TaskContext] = None) -> ProfileUpdate:
    result = ProfileUpdate(
        status="unchanged", previous_version=old.version, profile=old.model_copy(deep=True),
        agent_modes={key: value.inference_mode for key, value in proposals.items()},
    )
    if "unavailable" in result.agent_modes.values():
        result.status = "unavailable"
        return result

    if task_context:
        if task_context.current.note_id != note["id"]:
            raise ValueError("任务归属与当前笔记不匹配")
        result.task_context = {"current": task_context.current.model_dump(mode="json")}

    sources = {n["id"]: n for n in [*history, note]}
    for section, schema in PORTRAIT_TYPES.items():
        proposal = proposals[section]
        draft = schema(descriptions=[s.model_dump() for s in proposal.descriptions])
        result.agent_text[section] = ""
        result.sources[section] = []
        for item in draft.descriptions:
            record = item.model_dump(mode="json")
            try:
                quotes = item.resolve_evidence(note["id"], sources, task_context)
                if any(q.link != "direct" for q in item.evidence):
                    reason = "缺少直接关联，仅保留原始笔记"
                elif item.dimension in ("startup", "interruption_recovery") and all(
                    q.event_kind in ("desire", "plan", "blocked") for q in quotes
                ):
                    reason = "只有意愿、计划或受阻，不能据此确认已经行动"
                else:
                    reason = _store(result.profile, section, item, _description(item, proposal, quotes))
            except ValueError as error:
                reason = str(error)
            if reason:
                result.skipped.append(f"{section}.{item.dimension} {reason}")
            else:
                result.agent_text[section] += item.description
                record["evidence"] = [q.model_dump(mode="json") for q in quotes]
                stored = _feature(result.profile, section, item)
                record["stored_feature_id"] = stored.entry_id if stored else None
            record["accepted"] = not reason
            result.sources[section].append(record)
    if result.profile != old:
        result.profile.advance()
        result.status = "updated"
    return result
