from __future__ import annotations

from typing import Dict, Protocol


class WearableAdapter(Protocol):
    """穿戴设备适配接口。Android Health Connect 或 Apple HealthKit 适配器实现它。"""

    def summarize(self, raw_payload: Dict) -> Dict:
        """将原始设备数据转换成相对个人基线的摘要。"""
        ...


class SummaryPassthroughAdapter:
    """演示用适配器，接收已经摘要化的数据，不读取原始生理数据。"""

    def summarize(self, raw_payload: Dict) -> Dict:
        allowed = {
            "sleep_delta_hours",
            "activity_delta",
            "heart_rate_baseline_delta",
            "data_quality",
            "source_device",
            "timestamp",
            "user_id",
            "consented",
        }
        return {key: value for key, value in raw_payload.items() if key in allowed}

