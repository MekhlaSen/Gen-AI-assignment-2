"""File-backed, versioned Prompt Registry.

Storage: one YAML file per prompt version, at registry/prompts/<id>@<semver>.yaml
API:
    reg = PromptRegistry()
    reg.list()                                   -> [(id, [versions...]), ...]
    p = reg.get("rootcause_classifier", version="1.1.0", model="qwen2.5-7b-instruct")
    msgs = reg.render("rootcause_classifier", inputs, version="1.1.0", model="gpt-oss-20b")
    reg.diff("rootcause_classifier", "1.0.0", "1.1.0")

Model-variant resolution: default_params  <-  model_variants[model]  (variant wins).
Variant keys understood by the runner:
    response_format      json_object | json_schema | none
    system_prompt_mode   separate | merge_into_user   (DeepSeek-R1 recommends no system prompt)
    strip_think_tags     true -> remove <think>...</think> before parsing
    enable_thinking      false -> Qwen3 '/no_think' soft switch appended to the user turn
    reasoning_effort     low | medium | high (gpt-oss harmony reasoning level)
    temperature, max_tokens, top_p, seed
"""
from __future__ import annotations

import difflib
import json
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import sys

import yaml
from jinja2 import Environment, StrictUndefined
from pydantic import BaseModel

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:      # lets `python registry/registry.py` find the schemas package
    sys.path.insert(0, str(_ROOT))

from schemas import resolve  # noqa: E402

REQUIRED_KEYS = {"id", "version", "owner", "description", "task_type", "input_schema",
                 "output_schema", "template", "model_variants", "default_params",
                 "changelog", "created_at"}
DEFAULT_DIR = Path(__file__).parent / "prompts"


def _semver_key(v: str) -> tuple[int, int, int]:
    major, minor, patch = (int(x) for x in v.split("."))
    return major, minor, patch


@dataclass
class ResolvedPrompt:
    id: str
    version: str
    model: str | None
    entry: dict[str, Any]
    params: dict[str, Any]
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    path: Path = field(repr=False, default=None)

    @property
    def output_json_schema(self) -> str:
        return json.dumps(self.output_model.model_json_schema(), separators=(",", ":"))


class PromptRegistry:
    def __init__(self, root: str | Path = DEFAULT_DIR):
        self.root = Path(root)
        self._entries: dict[str, dict[str, dict]] = {}
        self._paths: dict[tuple[str, str], Path] = {}
        self._env = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True,
                                keep_trailing_newline=True)
        self.reload()

    # ------------------------------------------------------------------ loading
    def reload(self) -> None:
        self._entries.clear()
        for path in sorted(self.root.glob("*.yaml")):
            entry = yaml.safe_load(path.read_text(encoding="utf-8"))
            missing = REQUIRED_KEYS - entry.keys()
            if missing:
                raise ValueError(f"{path.name}: missing required metadata {sorted(missing)}")
            expected_name = f"{entry['id']}@{entry['version']}.yaml"
            if path.name != expected_name:
                raise ValueError(f"{path.name}: file name must be {expected_name}")
            _semver_key(entry["version"])  # validates semver
            resolve(entry["input_schema"]); resolve(entry["output_schema"])  # validates refs
            self._entries.setdefault(entry["id"], {})[entry["version"]] = entry
            self._paths[(entry["id"], entry["version"])] = path

    # ------------------------------------------------------------------ queries
    def list(self) -> list[tuple[str, list[str]]]:
        return [(pid, sorted(vs, key=_semver_key)) for pid, vs in sorted(self._entries.items())]

    def versions(self, prompt_id: str) -> list[str]:
        return sorted(self._entries[prompt_id], key=_semver_key)

    def latest(self, prompt_id: str) -> str:
        return self.versions(prompt_id)[-1]

    def get(self, prompt_id: str, version: str | None = None, model: str | None = None) -> ResolvedPrompt:
        if prompt_id not in self._entries:
            raise KeyError(f"unknown prompt id '{prompt_id}'")
        version = version or self.latest(prompt_id)
        if version not in self._entries[prompt_id]:
            raise KeyError(f"{prompt_id} has no version {version}; have {self.versions(prompt_id)}")
        entry = self._entries[prompt_id][version]
        params = dict(entry["default_params"])
        if model:
            variants = entry.get("model_variants") or {}
            if model not in variants:
                raise KeyError(f"{prompt_id}@{version} has no variant for model '{model}'. "
                               f"Known: {sorted(variants)}")
            params.update(variants[model] or {})
        return ResolvedPrompt(prompt_id, version, model, entry, params,
                              resolve(entry["input_schema"]), resolve(entry["output_schema"]),
                              self._paths[(prompt_id, version)])

    # ------------------------------------------------------------------ rendering
    def render(self, prompt_id: str, inputs: BaseModel | dict, version: str | None = None,
               model: str | None = None) -> tuple[list[dict[str, str]], ResolvedPrompt]:
        rp = self.get(prompt_id, version, model)
        if isinstance(inputs, dict):
            inputs = rp.input_model.model_validate(inputs)  # typed variables: validate before render
        elif not isinstance(inputs, rp.input_model):
            raise TypeError(f"{prompt_id} expects {rp.input_model.__name__}, got {type(inputs).__name__}")
        ctx = dict(rp.entry.get("partials") or {})
        ctx.update(input_json=inputs.model_dump_json(exclude_none=True, indent=1),
                   input=inputs.model_dump(mode="json"),
                   output_json_schema=rp.output_json_schema)
        tpl = rp.entry["template"]
        system = self._env.from_string(tpl["system"]).render(**ctx).strip()
        user = self._env.from_string(tpl["user"]).render(**ctx).strip()
        if rp.params.get("enable_thinking") is False:
            user += "\n/no_think"
        if rp.params.get("system_prompt_mode") == "merge_into_user":
            msgs = [{"role": "user", "content": system + "\n\n" + user}]
        else:
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return msgs, rp

    def static_text(self, prompt_id: str, version: str | None = None) -> str:
        """All authored prompt content (system policy, rules, few-shots, template) - for token counting."""
        rp = self.get(prompt_id, version)
        e = rp.entry
        parts = [e["template"]["system"], e["template"]["user"]]
        for k, v in (e.get("partials") or {}).items():
            parts.append(v if isinstance(v, str) else yaml.safe_dump(v, allow_unicode=True, sort_keys=False))
        return "\n".join(parts)

    # ------------------------------------------------------------------ governance
    def diff(self, prompt_id: str, v_old: str, v_new: str) -> str:
        a = self._paths[(prompt_id, v_old)].read_text().splitlines()
        b = self._paths[(prompt_id, v_new)].read_text().splitlines()
        return "\n".join(difflib.unified_diff(a, b, f"{prompt_id}@{v_old}", f"{prompt_id}@{v_new}", lineterm=""))

    def metadata_table(self) -> list[dict[str, Any]]:
        rows = []
        for pid, versions in self.list():
            for v in versions:
                e = self._entries[pid][v]
                rows.append({"id": pid, "version": v, "owner": e["owner"], "task_type": e["task_type"],
                             "input_schema": e["input_schema"], "output_schema": e["output_schema"],
                             "models": ",".join(sorted(e["model_variants"])),
                             "created_at": str(e["created_at"])})
        return rows


if __name__ == "__main__":
    reg = PromptRegistry()
    for pid, vs in reg.list():
        print(f"{pid:24s} versions={vs}")
