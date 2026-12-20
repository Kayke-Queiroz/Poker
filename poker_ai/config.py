"""Configurações centrais do Agente de IA para Poker (AWS Bedrock Mantle)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Configurações imutáveis carregadas de `.env`."""

    api_key: str
    region: str
    base_url: str
    vision_model: str
    strategy_model: str
    captures_dir: Path
    demo_dir: Path
    db_path: Path
    default_simulations: int = 2000


VISION_MODELS: tuple[str, ...] = (
    "qwen.qwen3-vl-235b-a22b-instruct",
    "mistral.ministral-3-14b-instruct",
    "mistral.ministral-3-8b-instruct",
    "mistral.mistral-large-3-675b-instruct",
    "moonshotai.kimi-k2.5",
)

STRATEGY_MODELS: tuple[str, ...] = (
    "openai.gpt-oss-120b",
    "openai.gpt-oss-20b",
    "deepseek.v3.2",
    "qwen.qwen3-coder-480b-a35b-instruct",
)


def load_settings() -> Settings:
    """Carrega variáveis do ambiente e garante diretórios de saída."""
    api_key = (
        os.getenv("bedrock_key")
        or os.getenv("BEDROCK_KEY")
        or os.getenv("AWS_BEARER_TOKEN_BEDROCK")
        or ""
    ).strip()

    region = os.getenv("BEDROCK_REGION", "sa-east-1").strip()
    vision_model = os.getenv("VISION_MODEL", "qwen.qwen3-vl-235b-a22b-instruct").strip()
    strategy_model = os.getenv("STRATEGY_MODEL", "openai.gpt-oss-120b").strip()
    base_url = os.getenv(
        "BEDROCK_BASE_URL",
        f"https://bedrock-mantle.{region}.api.aws/v1",
    ).strip()

    captures_dir = BASE_DIR / "captures"
    demo_dir = BASE_DIR / "demo_screens"
    captures_dir.mkdir(parents=True, exist_ok=True)
    demo_dir.mkdir(parents=True, exist_ok=True)

    return Settings(
        api_key=api_key,
        region=region,
        base_url=base_url,
        vision_model=vision_model,
        strategy_model=strategy_model,
        captures_dir=captures_dir,
        demo_dir=demo_dir,
        db_path=BASE_DIR / "poker_agent.db",
    )
