from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

from .schemas import FeedbackCreate, Note, WearableSummary


def json_default(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    raise TypeError(f"Cannot serialize {type(value)!r}")


class StoragePort(Protocol):
    """数据库接口。生产环境可以替换为 PostgreSQL 或其他实现。"""

    def list_notes(
        self, user_id: str, limit: int = 30, *, until: Optional[datetime] = None,
    ) -> List[Note]: ...

    def get_profile(self, user_id: str, *, demo: bool = False) -> Optional[Dict[str, Any]]: ...

    def get_task_catalog(self, user_id: str, *, demo: bool = False) -> tuple[int, Optional[dict]]: ...

    def get_interest_map(self, user_id: str, *, demo: bool = False) -> tuple[int, dict]: ...

    def save_interest_map(self, user_id: str, expected: int, data: dict, *, demo: bool = False) -> bool: ...

    def profile_processed(self, user_id: str, note_id: str, *, demo: bool = False) -> bool: ...

    def commit_profile(
        self, user_id: str, expected_version: int, profile: Dict[str, Any],
        note_id: Optional[str] = None, *, demo: bool = False,
        task_catalog: Optional[dict] = None, expected_task_version: Optional[int] = None,
        expected_map_version: Optional[int] = None,
    ) -> bool: ...

    def save_run(self, run_id: str, user_id: str, note_id: str, result: Dict[str, Any]) -> None: ...


class Storage:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path))
        conn.row_factory = sqlite3.Row
        return conn

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS notes (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_notes_user_time ON notes(user_id, occurred_at);

                CREATE TABLE IF NOT EXISTS wearable_summaries (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    sleep_delta_hours REAL,
                    activity_delta REAL,
                    heart_rate_baseline_delta REAL,
                    data_quality TEXT NOT NULL,
                    source_device TEXT NOT NULL,
                    consented INTEGER NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS workflow_runs (
                    run_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    note_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    feedback_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

            # 两种模式的画像及其去重标记相互隔离，表名只能来自这里的常量。
            for prefix in ("", "demo_"):
                conn.executescript(f"""
                    CREATE TABLE IF NOT EXISTS {prefix}profiles (
                        user_id TEXT PRIMARY KEY,
                        version INTEGER NOT NULL CHECK (version >= 0),
                        profile_json TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS {prefix}profile_processed_notes (
                        user_id TEXT NOT NULL,
                        note_id TEXT NOT NULL,
                        PRIMARY KEY (user_id, note_id)
                    );
                    CREATE TABLE IF NOT EXISTS {prefix}interest_maps (
                        user_id TEXT PRIMARY KEY,
                        version INTEGER NOT NULL CHECK (version >= 1),
                        map_json TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS {prefix}task_catalogs (
                        user_id TEXT PRIMARY KEY,
                        version INTEGER NOT NULL CHECK (version >= 1),
                        catalog_json TEXT NOT NULL
                    );
                """)

    def save_note(self, note: Note) -> Note:
        with self.connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO notes
                (id, user_id, content, occurred_at, source, tags_json)
                VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    note.id,
                    note.user_id,
                    note.content,
                    note.occurred_at.isoformat(),
                    note.source,
                    json.dumps(note.tags, ensure_ascii=False),
                ),
            )
        return note

    def get_note(self, note_id: str) -> Optional[Note]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
        if not row:
            return None
        return Note(
            id=row["id"],
            user_id=row["user_id"],
            content=row["content"],
            occurred_at=datetime.fromisoformat(row["occurred_at"]),
            source=row["source"],
            tags=json.loads(row["tags_json"]),
        )

    def list_notes(
        self, user_id: str, limit: int = 30, *, until: Optional[datetime] = None,
    ) -> List[Note]:
        cutoff = until.isoformat() if until else None
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT * FROM notes WHERE user_id = ?
                   AND (? IS NULL OR julianday(occurred_at) <= julianday(?))
                   ORDER BY julianday(occurred_at) DESC, rowid DESC LIMIT ?""",
                (user_id, cutoff, cutoff, limit),
            ).fetchall()
        return [
            Note(
                id=row["id"],
                user_id=row["user_id"],
                content=row["content"],
                occurred_at=datetime.fromisoformat(row["occurred_at"]),
                source=row["source"],
                tags=json.loads(row["tags_json"]),
            )
            for row in rows
        ]

    def get_profile(self, user_id: str, *, demo: bool = False) -> Optional[Dict[str, Any]]:
        prefix = "demo_" if demo else ""
        with self.connect() as conn:
            row = conn.execute(
                f"SELECT profile_json FROM {prefix}profiles WHERE user_id = ?", (user_id,)
            ).fetchone()
        return json.loads(row["profile_json"]) if row else None

    def get_interest_map(self, user_id: str, *, demo: bool = False) -> tuple[int, dict]:
        prefix = "demo_" if demo else ""
        with self.connect() as conn:
            row = conn.execute(
                f"SELECT version, map_json FROM {prefix}interest_maps WHERE user_id = ?", (user_id,)
            ).fetchone()
        if row:
            return row["version"], json.loads(row["map_json"])
        return 0, {"activities": {}, "pending": [], "by_note": {}}

    def save_interest_map(self, user_id: str, expected: int, data: dict, *, demo: bool = False) -> bool:
        """每位用户独立版本，避免推理期间另一个请求覆盖刚保存的时间线。"""
        prefix = "demo_" if demo else ""
        payload = json.dumps(data, ensure_ascii=False, allow_nan=False)
        with self.connect() as conn:
            if expected == 0:
                result = conn.execute(
                    f"INSERT INTO {prefix}interest_maps VALUES (?,1,?) ON CONFLICT(user_id) DO NOTHING",
                    (user_id, payload),
                )
            else:
                result = conn.execute(
                    f"UPDATE {prefix}interest_maps SET version=version+1, map_json=? "
                    "WHERE user_id=? AND version=?", (payload, user_id, expected),
                )
            return result.rowcount == 1

    def get_task_catalog(self, user_id: str, *, demo: bool = False) -> tuple[int, Optional[dict]]:
        prefix = "demo_" if demo else ""
        with self.connect() as conn:
            row = conn.execute(
                f"SELECT version, catalog_json FROM {prefix}task_catalogs WHERE user_id = ?", (user_id,)
            ).fetchone()
        return (row["version"], json.loads(row["catalog_json"])) if row else (0, None)

    def profile_processed(self, user_id: str, note_id: str, *, demo: bool = False) -> bool:
        prefix = "demo_" if demo else ""
        with self.connect() as conn:
            return conn.execute(
                f"SELECT 1 FROM {prefix}profile_processed_notes WHERE user_id = ? AND note_id = ?",
                (user_id, note_id),
            ).fetchone() is not None

    def commit_profile(
        self, user_id: str, expected_version: int, profile: Dict[str, Any],
        note_id: Optional[str] = None, *, demo: bool = False,
        task_catalog: Optional[dict] = None, expected_task_version: Optional[int] = None,
        expected_map_version: Optional[int] = None,
    ) -> bool:
        """同时校验两份快照并原子写入。手动修改画像时不触碰任务目录。"""
        prefix = "demo_" if demo else ""
        version = profile.get("version")
        if (
            not user_id or profile.get("user_id") != user_id
            or type(expected_version) is not int or expected_version < 0
            or type(version) is not int or version not in (expected_version, expected_version + 1)
            or note_id == ""
            or (task_catalog is None) != (expected_task_version is None)
            or task_catalog is not None and (
                not note_id or task_catalog.get("user_id") != user_id
                or type(expected_task_version) is not int or expected_task_version < 0
            )
        ):
            return False

        payload = json.dumps(profile, ensure_ascii=False, default=json_default, allow_nan=False)
        with self.connect() as conn:
            # 加锁后重新读取。模型推理期间其他请求可能已经更新了画像。
            conn.execute("BEGIN IMMEDIATE")
            current = conn.execute(
                f"SELECT version, profile_json FROM {prefix}profiles WHERE user_id = ?", (user_id,)
            ).fetchone()
            if (current["version"] if current else 0) != expected_version:
                return False
            if expected_map_version is not None:
                row = conn.execute(
                    f"SELECT version FROM {prefix}interest_maps WHERE user_id=?", (user_id,)
                ).fetchone()
                if not row or row["version"] != expected_map_version:
                    return False
            if task_catalog is not None:
                task_row = conn.execute(
                    f"SELECT version FROM {prefix}task_catalogs WHERE user_id = ?", (user_id,)
                ).fetchone()
                if (task_row["version"] if task_row else 0) != expected_task_version:
                    return False
            if current and version == expected_version:
                # 没有新线索时允许登记 Note，但禁止在同一版本下悄悄修改画像。
                if json.loads(current["profile_json"]) != json.loads(payload):
                    return False
            if note_id is not None:
                inserted = conn.execute(
                    f"""INSERT INTO {prefix}profile_processed_notes (user_id, note_id) VALUES (?, ?)
                    ON CONFLICT(user_id, note_id) DO NOTHING""",
                    (user_id, note_id),
                )
                if not inserted.rowcount:
                    return False
            if not current or version != expected_version:
                conn.execute(
                    f"""INSERT INTO {prefix}profiles (user_id, version, profile_json) VALUES (?, ?, ?)
                    ON CONFLICT(user_id) DO UPDATE
                    SET version = excluded.version, profile_json = excluded.profile_json""",
                    (user_id, version, payload),
                )
            if task_catalog is not None:
                conn.execute(
                    f"""INSERT INTO {prefix}task_catalogs (user_id, version, catalog_json) VALUES (?, ?, ?)
                    ON CONFLICT(user_id) DO UPDATE
                    SET version = excluded.version, catalog_json = excluded.catalog_json""",
                    (user_id, expected_task_version + 1, json.dumps(
                        task_catalog, ensure_ascii=False, default=json_default, allow_nan=False)),
                )
        return True

    def save_wearable(self, summary: WearableSummary) -> WearableSummary:
        with self.connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO wearable_summaries
                (id, user_id, timestamp, sleep_delta_hours, activity_delta,
                 heart_rate_baseline_delta, data_quality, source_device, consented)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    summary.id,
                    summary.user_id,
                    summary.timestamp.isoformat(),
                    summary.sleep_delta_hours,
                    summary.activity_delta,
                    summary.heart_rate_baseline_delta,
                    summary.data_quality,
                    summary.source_device,
                    int(summary.consented),
                ),
            )
        return summary

    def get_wearable(self, summary_id: str) -> Optional[WearableSummary]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM wearable_summaries WHERE id = ?", (summary_id,)
            ).fetchone()
        if not row:
            return None
        return WearableSummary(
            id=row["id"],
            user_id=row["user_id"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
            sleep_delta_hours=row["sleep_delta_hours"],
            activity_delta=row["activity_delta"],
            heart_rate_baseline_delta=row["heart_rate_baseline_delta"],
            data_quality=row["data_quality"],
            source_device=row["source_device"],
            consented=bool(row["consented"]),
        )

    def save_run(self, run_id: str, user_id: str, note_id: str, result: Dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO workflow_runs
                (run_id, user_id, note_id, status, result_json)
                VALUES (?, ?, ?, ?, ?)""",
                (
                    run_id,
                    user_id,
                    note_id,
                    result.get("status", "completed"),
                    json.dumps(result, ensure_ascii=False, default=json_default),
                ),
            )

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT result_json FROM workflow_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        return json.loads(row["result_json"]) if row else None

    def save_feedback(self, feedback: FeedbackCreate) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO feedback (user_id, run_id, feedback_json) VALUES (?, ?, ?)",
                (
                    feedback.user_id,
                    feedback.run_id,
                    feedback.model_dump_json(),
                ),
            )

