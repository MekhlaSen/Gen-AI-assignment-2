"""Self-improving prompt loop (FR5 / Task A5 / E8) - DSPy-style, implemented without the DSPy dependency.

Each iteration proposes candidates and keeps the best (hill climbing on the DEV split only):
  (a) instruction rewrite   - an LLM critiques failed dev cases and rewrites the instruction (critique-and-rewrite)
  (b) bootstrapped demo     - add one dev example the current prompt answered correctly (BootstrapFewShot idea),
                              preferring the modality with the most failures
  (c) demo pruning          - drop the demo that contributes least (keeps input tokens down)
Score = 0.6 * correctness + 0.4 * grounded-citation rate, minus a small token penalty, so a longer prompt
must buy real quality. The final prompt is evaluated once on the held-out TEST split and saved to
artifacts/optimized_prompt.json, which the production pipeline loads (variant jinja2_optimized).
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from statistics import mean

from .evaluation.metrics import is_relevant, lexical_correct
from .prompts.variants import BASE_INSTRUCTION, VARIANTS

META_PROMPT = """You improve instructions for a retrieval-augmented banking QA assistant.
Below is the CURRENT INSTRUCTION and FAILURES on development questions (question, reference answer, model answer, failure type).
Write an improved instruction (max 110 words) that fixes the failure patterns in general terms. Do not mention specific questions,
banks or numbers. Keep: answer only from sources, cite [S#], refuse when evidence is missing. Return only the instruction text.

CURRENT INSTRUCTION:
{instruction}
FAILURES:
{failures}
{rejected}"""


class PromptOptimizer:
    def __init__(self, system, dev: list[dict], test: list[dict], log_path: Path, seed: int = 42, token_penalty: float = 0.00003):
        self.sys, self.dev, self.test, self.log_path = system, dev, test, Path(log_path)
        self.rng, self.pen = random.Random(seed), token_penalty
        self._ret = {}
        self.rejected: list[str] = []

    def _retrieved(self, q):
        if q not in self._ret:
            self._ret[q] = self.sys.retriever.retrieve(q)
        return self._ret[q]

    def evaluate(self, state: dict, rows: list[dict]) -> dict:
        per, toks = [], []
        for g in rows:
            res = self._retrieved(g["question"])
            msgs = VARIANTS["jinja2_optimized"](g["question"], res.items, res.route, [], optimized=state)
            r = self.sys.llm.chat(msgs)
            oc = self.sys.out_guard.check(r.text, [it.chunk.text for it in res.items])
            correct = lexical_correct(oc.answer, g["answer"])
            cited_ok = any(is_relevant(res.items[i - 1].chunk, g) for i in oc.cited if 1 <= i <= len(res.items))
            grounded = int(oc.ok and bool(oc.cited) and (cited_ok or not any(is_relevant(it.chunk, g) for it in res.items)))
            per.append({"qid": g["qid"], "modality": g["modality"], "question": g["question"], "gold": g["answer"],
                        "answer": oc.answer, "correct": correct, "grounded": grounded, "issues": oc.issues})
            toks.append(r.input_tokens)
        q = mean(0.6 * p["correct"] + 0.4 * p["grounded"] for p in per)
        return {"quality": round(q, 4), "correct": round(mean(p["correct"] for p in per), 4),
                "grounded": round(mean(p["grounded"] for p in per), 4), "avg_input_tokens": round(mean(toks)),
                "score": round(q - self.pen * mean(toks), 4), "per": per}

    def _rewrite(self, state, ev) -> dict | None:
        fails = [p for p in ev["per"] if not p["correct"] or not p["grounded"]][:4]
        if not fails:
            return None
        ftxt = "\n".join(f"- Q: {p['question']}\n  Reference: {p['gold']}\n  Model: {p['answer'][:220]}\n  Type: "
                         f"{'wrong answer' if not p['correct'] else 'citation/grounding'} {p['issues']} ({p['modality']})" for p in fails)
        rej = ("PREVIOUSLY TRIED (did not improve the dev score - propose something different):\n" +
               "\n".join(f"- {r[:300]}" for r in self.rejected[-3:])) if self.rejected else ""
        msg = [{"role": "user", "content": META_PROMPT.format(instruction=state["instruction"], failures=ftxt, rejected=rej)}]
        temp = 0.0 if not self.rejected else 0.4   # explore once greedy proposals stop helping (seed stays fixed)
        new = self.sys.llm.chat(msg, task="optimize", max_tokens=220, temperature=temp).text.strip().strip('"')
        if new in self.rejected or new == state["instruction"]:
            return None
        if len(new.split()) < 8:
            return None
        return {"instruction": new, "demos": list(state["demos"]), "_change": "instruction rewritten from "
                f"{len(fails)} dev failures ({', '.join(sorted({p['modality'] for p in fails}))})"}

    def _add_demo(self, state, ev) -> dict | None:
        fail_mod = [p["modality"] for p in ev["per"] if not p["correct"]]
        target = max(set(fail_mod), key=fail_mod.count) if fail_mod else None
        used = {d["question"] for d in state["demos"]}
        good = [p for p in ev["per"] if p["correct"] and p["grounded"] and p["question"] not in used]
        good.sort(key=lambda p: (p["modality"] != target, len(p["answer"])))
        if not good or len(state["demos"]) >= 3:
            return None
        p = good[0]
        return {"instruction": state["instruction"], "demos": state["demos"] + [{"question": p["question"], "answer": p["answer"][:300]}],
                "_change": f"bootstrapped demo added ({p['modality']} question {p['qid']})"}

    def _prune_demo(self, state, ev) -> dict | None:
        if not state["demos"]:
            return None
        return {"instruction": state["instruction"], "demos": state["demos"][:-1], "_change": "pruned last demo to save tokens"}

    def run(self, iterations: int = 4) -> dict:
        state = {"instruction": BASE_INSTRUCTION, "demos": []}
        ev = self.evaluate(state, self.dev)
        log = [{"iteration": 0, "change": "baseline instruction", "accepted": True, "instruction": state["instruction"],
                "demos": [], **{k: v for k, v in ev.items() if k != "per"}}]
        best, best_ev = state, ev
        print(f"iter 0  dev score={ev['score']:.3f} quality={ev['quality']:.3f} tokens={ev['avg_input_tokens']}")
        for it in range(1, iterations + 1):
            cands = [c for c in (self._rewrite(best, best_ev), self._add_demo(best, best_ev), self._prune_demo(best, best_ev)) if c]
            if not cands:
                break
            scored = []
            for c in cands:
                cev = self.evaluate({"instruction": c["instruction"], "demos": c["demos"]}, self.dev)
                scored.append((cev["score"], c, cev))
                log.append({"iteration": it, "change": c["_change"], "accepted": False, "instruction": c["instruction"],
                            "demos": [d["question"] for d in c["demos"]], **{k: v for k, v in cev.items() if k != "per"}})
            s, c, cev = max(scored, key=lambda x: x[0])
            for sc, cc, _ in scored:
                if sc <= best_ev["score"] and cc["_change"].startswith("instruction"):
                    self.rejected.append(cc["instruction"])
            if s > best_ev["score"]:
                best, best_ev = {"instruction": c["instruction"], "demos": c["demos"]}, cev
                for entry in log[::-1]:
                    if entry["iteration"] == it and entry["change"] == c["_change"]:
                        entry["accepted"] = True; break
            print(f"iter {it}  best candidate: {c['_change']}  dev score={s:.3f}  "
                  f"{'ACCEPTED' if best_ev is cev else 'rejected'}")
        base_test = self.evaluate({"instruction": BASE_INSTRUCTION, "demos": []}, self.test)
        final_test = self.evaluate(best, self.test)
        out = {"final_prompt": best, "dev_baseline": log[0]["score"], "dev_final": best_ev["score"],
               "test_baseline": {k: v for k, v in base_test.items() if k != "per"},
               "test_final": {k: v for k, v in final_test.items() if k != "per"}, "log": log}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text(json.dumps(out, indent=2))
        (self.log_path.parent.parent / "optimized_prompt.json").write_text(json.dumps(best, indent=2))
        print(f"TEST baseline quality={base_test['quality']:.3f} -> optimized {final_test['quality']:.3f} "
              f"(tokens {base_test['avg_input_tokens']} -> {final_test['avg_input_tokens']})")
        return out
