from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import AgentSuite
from app.config import Settings
from app.llm import StructuredLLM
from app.schemas import Note, WearableSummary
from app.storage import Storage
from app.workflow import AnalysisWorkflow


def test_full_workflow_runs_without_model_key(tmp_path):
    settings = Settings(database_path=str(tmp_path / "test.db"), llm_enabled=False)
    storage = Storage(settings.database_file)
    workflow = AnalysisWorkflow(AgentSuite(StructuredLLM(settings)), storage)
    note = Note(user_id="u1", content="我想重新开始摄影，但最近很累，晚上忘了计划。")
    storage.save_note(note)
    result = workflow.run(
        note,
        WearableSummary(
            user_id="u1",
            sleep_delta_hours=-1.5,
            data_quality="good",
            source_device="test-watch",
            consented=True,
        ),
    )
    assert result.status == "completed"
    assert result.profile["big_five"]["theory"] == "Big Five"
    assert set(result.event) == {"events"}
    assert result.interest["activities"][0]["comb"]["theory"] == "COM-B"
    assert result.interest["interest_name"] == "摄影"
    assert len(result.recovery["options"]) >= 3
    assert storage.get_run(result.run_id) is not None

