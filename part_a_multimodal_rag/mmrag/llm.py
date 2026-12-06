"""LLM client (OpenAI-compatible: Ollama / vLLM in Colab) + an extractive MockLLM for offline smoke tests."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float


class OpenAICompatLLM:
    def __init__(self, lcfg):
        from openai import OpenAI
        self.cfg = lcfg
        self.client = OpenAI(base_url=lcfg["base_url"], api_key=lcfg["api_key"], timeout=lcfg["timeout_s"])
        self.name = lcfg["model"]

    def chat(self, messages, task: str = "answer", max_tokens: int | None = None, temperature: float | None = None,
             json_mode: bool = False, stop: list[str] | None = None) -> LLMResult:
        kw = dict(model=self.cfg["model"], messages=messages, seed=self.cfg["seed"],
                  temperature=self.cfg["temperature"] if temperature is None else temperature,
                  max_tokens=max_tokens or self.cfg["max_tokens"])
        if json_mode:
            kw["response_format"] = {"type": "json_object"}
        if stop:
            kw["stop"] = stop
        t0 = time.perf_counter()
        r = self.client.chat.completions.create(**kw)
        u = r.usage
        return LLMResult(r.choices[0].message.content or "", getattr(u, "prompt_tokens", 0) or 0,
                         getattr(u, "completion_tokens", 0) or 0, time.perf_counter() - t0)


class MockLLM:
    """Deterministic stand-in so the whole pipeline can be smoke-tested without a GPU.
    Answers extractively (best-overlap sentence from the context, with its [S#] citation).
    NEVER used for reported results."""
    name = "mock-extractive"

    def chat(self, messages, task="answer", max_tokens=None, temperature=None, json_mode=False, stop=None) -> LLMResult:
        prompt = "\n".join(m["content"] for m in messages)
        n_in = len(prompt) // 4
        if task == "judge":
            out = json.dumps({"correctness": 1, "faithfulness": 1, "relevance": 1, "reason": "mock"})
        elif task == "qgen":
            ctx = prompt.split("CHUNK:", 1)[-1].strip().split("\n")[0][:160]
            out = json.dumps({"question": f"What does the document state about: {ctx[:60]}?", "answer": ctx})
        elif task == "optimize":
            cur = re.search(r"CURRENT INSTRUCTION:\n(.*?)\nFAILURES:", prompt, re.S)
            base = cur.group(1).strip() if cur else "Answer from the sources."
            out = base + " Always copy figures exactly as written in the cited source, including units."
        elif task == "rewrite":
            out = prompt.splitlines()[-1].replace("Follow-up:", "").strip()
        else:
            out = self._extractive(prompt)
        return LLMResult(out, n_in, len(out) // 4, 0.01)

    @staticmethod
    def _extractive(prompt: str) -> str:
        q = re.findall(r"(?:Question|QUESTION|Request):\s*(.+)", prompt)
        q = q[-1] if q else prompt[-200:]
        qw = {w for w in re.findall(r"[a-z0-9.%]+", q.lower()) if len(w) > 2}
        best, best_s = None, 0.0
        body_area = re.split(r"\n(?:Question|Request):", re.split(r"(?:Sources|Context):\n", prompt)[-1])[0]
        for m in re.finditer(r"\[S(\d+)\][^\n]*\n(.*?)(?=\n\[S\d+\]|\Z)", body_area, re.S):
            sid, body = m.group(1), m.group(2)
            for sent in re.split(r"(?<=[.!?])\s+|\n", body):
                sw = {w for w in re.findall(r"[a-z0-9.%]+", sent.lower()) if len(w) > 2}
                s = len(qw & sw) / (len(qw) or 1)
                if s > best_s and len(sent) > 15:
                    best, best_s = (sid, sent.strip()), s
        if not best or best_s < 0.15:
            return "I could not find enough evidence in the indexed documents to answer this reliably."
        return f"{best[1]} [S{best[0]}]"
