"""只供回放脚本使用的模型响应缓存与结果写入。"""
import hashlib
import json
from pathlib import Path

from app.config import Settings
from app.llm import StructuredLLM


class CachedLLM:
    """以模型、schema、instructions、prompt 作为精确缓存键，不改结构化输出。"""

    def __init__(self, settings: Settings, cache_dir: Path):
        self.settings = settings
        self.client = StructuredLLM(settings)
        self.cache_dir = cache_dir

    def run(self, output_type, instructions: str, prompt: str):
        key_data = [self.settings.model_name, output_type.model_json_schema(), instructions, prompt]
        key = hashlib.sha256(json.dumps(
            key_data, ensure_ascii=False, sort_keys=True,
        ).encode("utf-8")).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            return output_type.model_validate(json.loads(path.read_text(encoding="utf-8"))["output"])
        output = self.client.run(output_type, instructions, prompt)
        if output is None:
            return None
        save(path, {
            "model": self.settings.model_name,
            "schema": output_type.__name__,
            "output": output.model_dump(mode="json"),
        })
        return output


def save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
