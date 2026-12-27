from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # 允许纯演示模式在未安装可选环境加载器时运行
    def load_dotenv(*args, **kwargs):
        return False


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def default_base_url() -> str:
    return os.getenv(
        "DEEPSEEK_BASE_URL",
        os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1"),
    )


def default_api_key() -> str:
    explicit_deepseek_key = os.getenv("DEEPSEEK_API_KEY", "")
    if explicit_deepseek_key:
        return explicit_deepseek_key
    # 不把已有的 OpenAI 密钥误发到 DeepSeek 地址。
    if "deepseek.com" in default_base_url():
        return ""
    return os.getenv("OPENAI_API_KEY", "")


@dataclass(frozen=True)
class Settings:
    app_env: str = os.getenv("APP_ENV", "development")
    database_path: str = os.getenv("DATABASE_PATH", "./data/app.db")
    llm_enabled: bool = os.getenv("LLM_ENABLED", "false").lower() == "true"
    model_name: str = os.getenv("MODEL_NAME", os.getenv("DEEPSEEK_MODEL", "deepseek-chat"))
    wire_api: str = os.getenv("WIRE_API", "chat")
    openai_api_key: str = default_api_key()
    openai_base_url: str = default_base_url()
    frontend_origins: tuple[str, ...] = tuple(
        value.strip()
        for value in os.getenv("FRONTEND_ORIGINS", "http://localhost:3000").split(",")
        if value.strip()
    )

    @property
    def database_file(self) -> Path:
        path = Path(self.database_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


settings = Settings()

