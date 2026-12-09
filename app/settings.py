import json
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    name: str
    prompt_version: str
    prompt: str
    embedder: str
    embedding_dim: int
    search_k: int
    search_hybrid: bool
    min_score: float
    temperature: float
    max_output_tokens: int
    max_steps: int
    max_tool_calls: int
    max_llm_calls: int
    max_request_seconds: float
    max_parallel: int
    max_chunks: int
    max_history: int
    max_memory: int
    pricing: dict
    path: str
    max_input_bytes: int = 24_000
    max_request_output_tokens: int = 1_600
    max_repeated_tool_calls: int = 2
    max_llm_attempts_per_call: int = 3

    def __post_init__(self):
        for field in (
            "max_input_bytes", "max_output_tokens", "max_request_output_tokens",
            "max_repeated_tool_calls", "max_llm_attempts_per_call",
        ):
            value = getattr(self, field)
            if type(value) is not int or value < 1:
                raise ValueError(f"{field} must be a positive integer")


def load_settings(path: Path | None = None) -> Settings:
    configured = path or Path(os.environ.get("CONFIG_PATH", ROOT / "config" / "active.json"))
    if not configured.is_file():
        configured = ROOT / "config" / "baseline.json"
    data = json.loads(configured.read_text(encoding="utf-8"))
    search = data["search"]
    if "hybrid" not in search and search.get("expand"):
        raise ValueError(f"{configured}: старый профиль search.expand; выберите актуальный candidate.json или baseline.json")
    prompt_path = ROOT / "config" / "prompts" / f"{data['prompt_version']}.txt"
    return Settings(
        name=data["name"],
        prompt_version=data["prompt_version"],
        prompt=prompt_path.read_text(encoding="utf-8"),
        embedder=data["embedder"],
        embedding_dim=data["embedding_dim"],
        search_k=search["k"],
        search_hybrid=search.get("hybrid", False),
        min_score=search["min_score"],
        temperature=data["llm"]["temperature"],
        max_output_tokens=data["llm"]["max_output_tokens"],
        max_steps=data["budget"]["max_steps"],
        max_tool_calls=data["budget"]["max_tool_calls"],
        max_llm_calls=data["budget"]["max_llm_calls"],
        max_request_seconds=data["budget"]["max_request_seconds"],
        max_parallel=data["budget"]["max_parallel_requests"],
        max_chunks=data["context"]["max_chunks"],
        max_history=data["context"]["max_history_messages"],
        max_memory=data["context"]["max_memory"],
        pricing=data["pricing"],
        path=str(configured),
        max_input_bytes=data["budget"].get("max_input_bytes", 24_000),
        max_request_output_tokens=data["budget"].get("max_request_output_tokens", 1_600),
        max_repeated_tool_calls=data["budget"].get("max_repeated_tool_calls", 2),
        max_llm_attempts_per_call=data["budget"].get("max_llm_attempts_per_call", 3),
    )
