"""使用 30 天虚构 Note 重放兴趣地图到人物画像的单向更新。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import AgentSuite
from app.config import PROJECT_ROOT, Settings
from app.storage import Storage
from app.workflow import AnalysisWorkflow
from scripts.replay_cache import CachedLLM, save
from scripts.samples import load_notes


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "interest_map_30d_v2")
    parser.add_argument("--database", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=30, help="最多处理前 N 篇 Note")
    args = parser.parse_args()
    settings = Settings(llm_enabled=True)
    llm = CachedLLM(settings, args.output_dir / "cache")
    if not llm.client.enabled:
        raise SystemExit("未配置可用模型服务，测试已停止，没有使用演示替代。")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    storage = Storage(args.database or args.output_dir / "replay.sqlite3")
    workflow = AnalysisWorkflow(AgentSuite(llm), storage)
    notes = load_notes()
    result_path = args.output_dir / "result.json"
    report = {"workflow": "interest-map-v2", "synthetic": True, "model": settings.model_name, "notes": [], "profile": None}
    if storage.path.exists() and result_path.exists():
        saved = json.loads(result_path.read_text(encoding="utf-8"))
        if (saved.get("workflow") != report["workflow"] or saved.get("model") != settings.model_name
                or not saved.get("synthetic")):
            raise SystemExit("输出目录包含不同流程或模型的记录，请换用新目录")
        report = saved
    completed = {item["note"]["id"] for item in report.get("notes", [])}
    limit = max(0, min(args.limit, len(notes)))
    for index, note in enumerate(notes[:limit], start=1):
        if note.id in completed:
            continue
        storage.save_note(note)
        result = workflow.run(note)
        if result.status != "completed":
            raise SystemExit("画像更新未完成，保留地图供下次重试")
        report["notes"].append(result.model_dump(mode="json"))
        report["notes"].sort(key=lambda item: item["note"]["occurred_at"])
        report["profile"] = result.profile
        save(result_path, report)
        print(f"{index}/30 {note.id} · {result.status} · "
              f"events={len(result.event['events'])} interests={len(result.interest['activities'])} · "
              f"profile V{result.profile.get('version', 0)}", flush=True)
    print(f"complete notes={len(report['notes'])} "
          f"model_cache={len(list((args.output_dir / 'cache').glob('*.json')))}")


if __name__ == "__main__":
    main()
