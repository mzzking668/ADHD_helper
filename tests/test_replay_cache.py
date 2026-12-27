"""离线验证回放缓存。"""
from unittest.mock import Mock

from app.config import Settings
from app.schemas import CurrentState
from scripts.replay_cache import CachedLLM


def test_cache_reuses_only_successful_matching_requests(tmp_path):
    model = CachedLLM(Settings(), tmp_path)
    answer = CurrentState(energy="低")
    model.client.run = Mock(side_effect=[None, answer, answer])
    assert model.run(CurrentState, "指令", "笔记") is None
    assert not list(tmp_path.rglob("*.json"))
    assert model.run(CurrentState, "指令", "笔记") == answer
    assert model.run(CurrentState, "指令", "笔记") == answer
    assert model.client.run.call_count == 2
    assert model.run(CurrentState, "指令", "新笔记") == answer
    assert model.client.run.call_count == 3
    assert len(list(tmp_path.rglob("*.json"))) == 2
    assert not list(tmp_path.rglob("*.tmp"))
