from __future__ import annotations

import asyncio
import logging
from typing import Optional, Type, TypeVar

from pydantic import BaseModel

from .config import Settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class AnalysisUnavailable(RuntimeError):
    """缺少模型输出或来源校验未通过。允许同一笔记重试。"""


class StructuredLLM:
    """PydanticAI 封装。不可用时返回 None。画像模块会取消本轮更新。"""

    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def enabled(self) -> bool:
        return bool(self.settings.llm_enabled and self.settings.openai_api_key)

    def run(self, output_type: Type[T], instructions: str, prompt: str) -> Optional[T]:
        if not self.enabled:
            return None
        try:
            from pydantic_ai import Agent
            from pydantic_ai.models.openai import OpenAIModel, OpenAIResponsesModel
            from pydantic_ai.providers.openai import OpenAIProvider

            from openai import AsyncOpenAI

            async def invoke():
                # LangGraph 并行线程不能共用绑定在不同事件循环上的连接池。
                async with AsyncOpenAI(
                    base_url=self.settings.openai_base_url,
                    api_key=self.settings.openai_api_key, timeout=90, max_retries=1,
                ) as client:
                    provider = OpenAIProvider(openai_client=client)
                    model_class = (OpenAIResponsesModel
                                   if self.settings.wire_api.lower() == "responses" else OpenAIModel)
                    agent = Agent(
                        model=model_class(self.settings.model_name, provider=provider),
                        output_type=output_type, instructions=instructions, retries=1,
                    )
                    return (await agent.run(prompt)).output

            output = asyncio.run(invoke())
            model_fields = getattr(type(output), "model_fields", {})
            if "model_version" in model_fields or "inference_mode" in model_fields:
                output = output.model_copy(
                    update={
                        "model_version": f"llm:{self.settings.model_name}",
                        "inference_mode": "llm",
                    }
                )
            return output
        except Exception as exc:  # pragma: no cover - depends on external provider
            logger.warning("模型调用失败 %s %s", output_type.__name__, type(exc).__name__)
            return None
