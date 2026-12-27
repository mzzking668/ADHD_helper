from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import AgentSuite
from app.config import settings
from app.llm import StructuredLLM
from app.schemas import Note, WearableSummary
from app.storage import Storage
from app.workflow import AnalysisWorkflow
from scripts.samples import load_notes


def main() -> None:
    storage = Storage(settings.database_file)
    workflow = AnalysisWorkflow(AgentSuite(StructuredLLM(settings)), storage)
    first = load_notes()[0]
    note = Note(user_id="demo-user", content=first.content, occurred_at=first.occurred_at, source=first.source)
    storage.save_note(note)
    wearable = WearableSummary(
        user_id=note.user_id,
        timestamp=note.occurred_at,
        sleep_delta_hours=-1.2,
        activity_delta=0.08,
        heart_rate_baseline_delta=0.02,
        data_quality="good",
        source_device="demo-watch",
        consented=True,
    )
    result = workflow.run(note, wearable)
    print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
