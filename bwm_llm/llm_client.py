"""LLM access layer.

  DeepSeekClient : calls the DeepSeek chat API (needs DEEPSEEK_API_KEY)
  CachedClient : disk cache around the API client -> resumable runs and replayable responses
"""
from __future__ import annotations

import hashlib
import json
import os
from abc import ABC, abstractmethod
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


class LLMClient(ABC):
    @abstractmethod
    def complete(self, system: str, messages: list[dict], key: str, meta: dict) -> str: ...


class DeepSeekClient(LLMClient):
    def __init__(
        self,
        model: str,
        temperature: float | None = 0.7,
        max_tokens: int = 1500,
        request_timeout_ms: int = 120_000,
    ):
        from openai import OpenAI

        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is missing; add it to bwm_llm_panel/.env")
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com",
            timeout=request_timeout_ms / 1000,
        )
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens

    def complete(self, system, messages, key, meta):
        api_messages = [{"role": "system", "content": system}]
        api_messages.extend(messages)
        config = {
            "model": self.model,
            "messages": api_messages,
            "max_tokens": self.max_tokens,
            "extra_body": {"thinking": {"type": "disabled"}},
        }
        if self.temperature is not None:
            config["temperature"] = self.temperature
        response = self.client.chat.completions.create(**config)
        if not response.choices or not response.choices[0].message.content:
            raise RuntimeError("DeepSeek returned no text content")
        return response.choices[0].message.content


class CachedClient(LLMClient):
    def __init__(self, inner: LLMClient, cache_dir: str | Path, namespace: str):
        self.inner = inner
        self.dir = Path(cache_dir) / namespace
        self.dir.mkdir(parents=True, exist_ok=True)

    def complete(self, system, messages, key, meta):
        path = self.dir / (hashlib.sha1(key.encode()).hexdigest() + ".json")
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["text"]
        text = self.inner.complete(system, messages, key, meta)
        path.write_text(json.dumps({"key": key, "text": text}, ensure_ascii=False), encoding="utf-8")
        return text
