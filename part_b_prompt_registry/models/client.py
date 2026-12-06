"""Thin OpenAI-compatible chat client with per-model variant handling (Ollama / vLLM / hosted)."""
from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

CONFIG = Path(__file__).parent / "config.yaml"


@dataclass
class ChatResult:
    text: str
    reasoning: str
    input_tokens: int
    output_tokens: int
    latency_s: float


def load_model_cfg(name: str) -> dict[str, Any]:
    cfg = yaml.safe_load(CONFIG.read_text())
    if name not in cfg["models"]:
        raise KeyError(f"model '{name}' not in models/config.yaml: {sorted(cfg['models'])}")
    return {**cfg["defaults"], **cfg["models"][name], "alias": name}


class OpenAICompatClient:
    def __init__(self, cfg: dict[str, Any]):
        from openai import OpenAI
        self.cfg = cfg
        self.client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"], timeout=cfg["timeout_s"])

    def chat(self, messages, params: dict[str, Any], json_schema: dict | None = None) -> ChatResult:
        kw: dict[str, Any] = dict(model=self.cfg["model_name"], messages=messages,
                                  temperature=params.get("temperature", 0.0),
                                  max_tokens=params.get("max_tokens", 1024),
                                  top_p=params.get("top_p", 1.0), seed=params.get("seed", 42))
        extra: dict[str, Any] = {}
        rf = params.get("response_format", "none")
        if rf == "json_object":
            kw["response_format"] = {"type": "json_object"}
        elif rf == "json_schema" and json_schema:
            kw["response_format"] = {"type": "json_schema",
                                     "json_schema": {"name": "output", "schema": json_schema, "strict": True}}
        if params.get("reasoning_effort"):
            extra["reasoning_effort"] = params["reasoning_effort"]
        if extra:
            kw["extra_body"] = extra
        t0 = time.perf_counter()
        r = self.client.chat.completions.create(**kw)
        dt = time.perf_counter() - t0
        msg = r.choices[0].message
        reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or ""
        u = r.usage
        return ChatResult(msg.content or "", reasoning, getattr(u, "prompt_tokens", 0) or 0,
                          getattr(u, "completion_tokens", 0) or 0, dt)


class MockOracleClient:
    """Harness self-test: returns the golden expected output, with deterministic injected faults
    (markdown fences, think tags, trailing commas, invalid enum) so every repair path is exercised."""

    def __init__(self, cfg, seed: int = 42):
        self.cfg, self.rng, self.expected = cfg, random.Random(seed), {}

    def prime(self, expected: dict) -> None:
        """Evaluator tells the oracle which golden answer to replay for the next call."""
        self.expected = expected

    def chat(self, messages, params, json_schema=None) -> ChatResult:
        if "invalid" in messages[-1]["content"] and messages[-1]["role"] == "user" and len(messages) > 2 \
                and messages[-2]["role"] == "assistant":
            return ChatResult(json.dumps(self.expected), "", 100, 100, 0.05)  # reprompt path
        text = json.dumps(self.expected)
        roll = self.rng.random()
        if roll < 0.10:
            text = "```json\n" + text + "\n```"
        elif roll < 0.15:
            text = "<think>checking rules...</think>" + text
        elif roll < 0.20:
            text = text[:-1] + ",}"
        elif roll < 0.23 and '"computed_priority": "P' in text:
            text = text.replace('"computed_priority": "P', '"computed_priority": "Q', 1)
        n_in = sum(len(m["content"]) for m in messages) // 4
        return ChatResult(text, "", n_in, len(text) // 4, 0.05 + self.rng.random() * 0.05)


def case_fingerprint(stage_input: dict) -> str:
    return hashlib.sha1(json.dumps(stage_input, sort_keys=True).encode()).hexdigest()[:12]
