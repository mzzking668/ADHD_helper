"""分类建议经程序校验后，按活动保存事件。时间线始终按事件时间排列。"""
from __future__ import annotations

from datetime import datetime, timedelta
from uuid import uuid4

from .classification import classify_events
from .events import extract_events
from .map_analysis import analyze_activity
from .profile import ProfileChanged
from .schemas import Note, instant


def _metadata(item):
    return {key: item[key] for key in ("interest_id", "name", "life_domain", "activity_type")}


def _catalog(activities: dict, as_of: datetime) -> list[dict]:
    """归类只看已有活动及最近的原始事件，不看心理分析和人物画像。"""
    result = []
    for item in activities.values():
        latest = next((e for e in reversed(item["timeline"])
                       if instant(e["recorded_at"]) <= as_of), None)
        # 补记较早的日期时保留目录身份，但不暴露之后才发生的事件。
        result.append({**_metadata(item), "latest": latest})
    return result


def _timeline_summary(timeline):
    # 意愿和计划是时间线节点，不覆盖最近一次实际参与或停止的记录。
    last = next((e for e in reversed(timeline)
                 if e["kind"] not in ("plan", "desire", "unknown")), None)
    return {
        "latest_kind": timeline[-1]["kind"],
        "last_observed_kind": last["kind"] if last else "unknown",
        "last_observed_event_id": last["event_id"] if last else None,
        "total_events": len(timeline),
        "first_event_at": timeline[0]["occurred_at"],
        "updated_at": max((e["recorded_at"] for e in timeline), key=instant),
    }


def _visible_item(item: dict, end: datetime, start=None):
    """限制可见时间，混入后续事件的累计分析不得用于较早的回放。"""
    visible = [e for e in item["timeline"] if instant(e["recorded_at"]) <= end]
    changes = [e for e in visible if start is None or instant(e["recorded_at"]) >= start]
    if not changes:
        return None
    return {
        **_metadata(item), **_timeline_summary(visible),
        "timeline": changes,
        "comb": item["comb"] if len(visible) == len(item["timeline"]) else None,
        "cbt_abc": {e["event_id"]: item["cbt_abc"][e["event_id"]] for e in changes},
    }


def recent_interests(data: dict, when: datetime) -> dict:
    """按更新的 Note 时间筛选，窗口外的老事件只参与累计信息，补记时排除未来。"""
    end = instant(when)
    start = end - timedelta(days=30)
    recent = [row for item in data["activities"].values()
              if (row := _visible_item(item, end, start))]
    return {"module": "interest_map", "since": start.isoformat(), "as_of": end.isoformat(),
            "activities": recent}


def _append(data, events, decisions):
    activities = data["activities"]
    touched = {}
    created = {}
    for event, choice in zip(events, decisions):
        if choice["match"] == "uncertain":
            data["pending"].append({"event": event, "classification": choice})
            continue
        if choice["match"] == "new":
            # 同一批里的“开始”和“暂停”可以同时指向同一个新活动。
            key = (choice["life_domain"], choice["activity_type"], choice["name"])
            if key not in created:
                created[key] = uuid4().hex
            choice["interest_id"] = created[key]
        key = choice["interest_id"]
        if key not in activities:
            if choice["match"] != "new":
                raise ValueError("指定的活动不存在")
            activities[key] = {**_metadata(choice), "timeline": [], "cbt_abc": {}}
        activities[key]["timeline"].append(event)
        touched.setdefault(key, []).append(event)
    return touched


class InterestMap:
    def __init__(self, llm, storage):
        self.llm = llm
        self.storage = storage
        self.demo = not llm.settings.llm_enabled

    def read(self, user_id):
        return self.storage.get_interest_map(user_id, demo=self.demo)

    def update(self, note: Note, wearable=None):
        version, data = self.read(note.user_id)
        if note.id not in data["by_note"]:
            payload = note.model_dump(mode="json", include={"id", "content", "occurred_at"})
            events = extract_events(self.llm, payload)
            for event in events:
                event["recorded_at"] = note.occurred_at.isoformat()
            catalog = _catalog(data["activities"], instant(note.occurred_at))
            decisions = classify_events(self.llm, events, catalog)
            touched = _append(data, events, decisions)
            for key, added in touched.items():
                item = data["activities"][key]
                timeline = item["timeline"]
                timeline.sort(key=lambda e: instant(e["occurred_at"]))
                result = analyze_activity(self.llm, {**_metadata(item), "timeline": timeline},
                                          added, wearable)
                item["cbt_abc"].update(result["cbt_abc"])
                item["comb"] = result["comb"]
                item.update(_timeline_summary(timeline))
            data["by_note"][note.id] = decisions
            if not self.storage.save_interest_map(note.user_id, version, data, demo=self.demo):
                raise ProfileChanged()
            version += 1
        return version, data

    @staticmethod
    def for_note(data: dict, note: Note) -> tuple[dict, dict]:
        decisions = data["by_note"][note.id]
        keys = dict.fromkeys(d["interest_id"] for d in decisions if d["interest_id"])
        activities = [_visible_item(data["activities"][key], instant(note.occurred_at)) for key in keys]
        pending = [p for p in data["pending"] if p["event"]["note_id"] == note.id]
        sources = {e["event_id"]: e for a in activities for e in a["timeline"] if e["note_id"] == note.id}
        sources.update({p["event"]["event_id"]: p["event"] for p in pending})
        events = [sources[d["event_id"]] for d in decisions]
        return {"events": events}, {
            "activities": activities, "pending": pending, "classifications": decisions,
            "interest_name": "、".join(a["name"] for a in activities) or "待确认活动",
            "evidence_note_ids": [note.id] if events else [],
        }
