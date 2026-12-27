"""演示、回放和离线测试共用的 30 天虚构笔记。"""
from __future__ import annotations

import json
from collections import Counter
from datetime import timedelta

from app.config import PROJECT_ROOT
from app.schemas import Note


def load_notes() -> list[Note]:
    """读取唯一的 30 天样本并校验记录时间。"""
    source_path = PROJECT_ROOT / "tests" / "fixtures" / "student_notes_30d.json"
    samples = json.loads(source_path.read_text(encoding="utf-8-sig"))
    notes = [
        Note(id=f"note-{i:03d}", user_id="student-001", source="synthetic", **sample)
        for i, sample in enumerate(samples, start=1)
    ]
    per_day = Counter(note.occurred_at.date() for note in notes)
    if (len(notes) != 30 or len(per_day) < 15 or (max(per_day) - min(per_day)).days != 29
            or max(per_day.values()) < 3):
        raise ValueError("需要 30 天 30 篇笔记，至少 15 天有记录，且至少一天有三篇笔记")
    for i, note in enumerate(notes):
        stamp = note.occurred_at
        title = note.content.partition("\n")[0]
        date_header = f"{stamp.year}年{stamp.month}月{stamp.day}日 {stamp:%H:%M}"
        if stamp.utcoffset() != timedelta(hours=8) or title not in (stamp.strftime("%Y年%m月%d日 %H:%M"), date_header):
            raise ValueError(f"{note.id} 标题与北京时间不符")
        if i and stamp <= notes[i-1].occurred_at:
            raise ValueError(f"{note.id} 日期顺序不正确")
    return notes
