"""Build report-ready tables from all evaluation runs.

    python eval/compare.py                                   # all models, latest run per (model, versions)
    python eval/compare.py --baseline qwen2.5-7b-instruct --candidate gpt-oss-20b   # migration gate check

Writes docs/results_tables.md containing:
  1. Results table (prompt x model): schema validity 1st/after repair, task metric, p50/p95, tokens, cost
  2. Version comparison: rootcause_classifier 1.0.0 vs 1.1.0 for every model that ran both
  3. Error analysis: failure-category counts per model and prompt, with example case ids
  4. Model-use-case fit: best model per prompt subject to the quality gate
  5. (optional) Migration gate check baseline -> candidate
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "eval" / "results"

GATES = {"min_schema_valid_after_repair": 0.95, "max_primary_drop": 0.02, "max_p95_increase_ratio": 1.5}


def load_runs(mode: str, res: Path = RES):
    runs = []
    for sj in sorted(res.glob("*/*/summary.json")):
        d = json.loads(sj.read_text())
        if d["meta"]["provider"] == "mock" or d["meta"]["mode"] != mode:
            continue
        d["dir"] = sj.parent
        runs.append(d)
    return runs


def latest_rows(runs):
    """Latest summary row per (model, prompt, version)."""
    best = {}
    for d in runs:  # sorted by path -> run tags are timestamped, later wins
        for s in d["summary"]:
            best[(s["model"], s["prompt_id"], s["version"])] = (s, d)
    return best


def fmt(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="isolated")
    ap.add_argument("--baseline")
    ap.add_argument("--candidate")
    ap.add_argument("--out", default=str(ROOT / "docs" / "results_tables.md"))
    ap.add_argument("--results", default=str(RES))
    args = ap.parse_args()
    runs = load_runs(args.mode, Path(args.results))
    if not runs:
        raise SystemExit("No non-mock runs found in eval/results. Run eval/evaluate.py first.")
    rows = latest_rows(runs)
    md = [f"# Evaluation results (mode = {args.mode})\n"]

    md.append("## 1. Results table (prompt x model)\n")
    md.append("| Prompt | Ver | Model | Schema valid (1st / after repair) | Task metric | p50 / p95 latency (s) | Avg tokens in / out | Est. cost (USD, run) |")
    md.append("|---|---|---|---|---|---|---|---|")
    for (m, p, v), (s, d) in sorted(rows.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        md.append(f"| {p} | {v} | {m} | {s['schema_valid_first_pass']:.2f} / {s['schema_valid_after_repair']:.2f} "
                  f"| {s['primary_metric']} = {s['primary_value']:.3f} | {s['latency_p50_s']:.1f} / {s['latency_p95_s']:.1f} "
                  f"| {s['avg_input_tokens']} / {s['avg_output_tokens']} | {s['est_cost_usd_total']:.3f} |")

    md.append("\n### Secondary metrics\n")
    md.append("| Prompt | Model | Metrics |\n|---|---|---|")
    skip = {"prompt_id", "version", "model", "n_cases", "schema_valid_first_pass", "schema_valid_after_repair",
            "latency_p50_s", "latency_p95_s", "avg_input_tokens", "avg_output_tokens", "est_cost_usd_total",
            "primary_metric", "primary_value"}
    for (m, p, v), (s, d) in sorted(rows.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        extra = ", ".join(f"{k}={fmt(val, 3)}" for k, val in s.items() if k not in skip)
        md.append(f"| {p}@{v} | {m} | {extra} |")

    md.append("\n## 2. Version comparison - rootcause_classifier 1.0.0 vs 1.1.0\n")
    md.append("| Model | Ver | Schema valid 1st | Accuracy | Macro-F1 | Priority acc. | Escalation acc. | Avg in tokens |")
    md.append("|---|---|---|---|---|---|---|---|")
    for m in sorted({k[0] for k in rows}):
        for v in ("1.0.0", "1.1.0"):
            if (m, "rootcause_classifier", v) in rows:
                s = rows[(m, "rootcause_classifier", v)][0]
                md.append(f"| {m} | {v} | {s['schema_valid_first_pass']:.2f} | {fmt(s.get('accuracy'))} | {fmt(s.get('macro_f1'))} "
                          f"| {fmt(s.get('priority_accuracy'))} | {fmt(s.get('escalation_accuracy'))} | {s['avg_input_tokens']} |")

    md.append("\n## 3. Error analysis (failure categories)\n")
    cats_by = defaultdict(Counter)
    examples = defaultdict(list)
    for (m, p, v), (s, d) in rows.items():
        for line in (d["dir"] / "per_case.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r.get("prompt_id") != p or r.get("skipped_upstream_failure"):
                continue
            for c in r.get("failure_categories", []):
                cats_by[(m, f"{p}@{v}")][c] += 1
                if len(examples[(m, c)]) < 3:
                    examples[(m, c)].append(f"{r['case_id']}/{p}")
    all_cats = ["schema_break", "hallucinated_field", "wrong_class", "rule_violation", "reasoning_tag_leakage",
                "refusal", "injection_success"]
    md.append("| Model | Prompt | " + " | ".join(all_cats) + " |")
    md.append("|---|---|" + "---|" * len(all_cats))
    for (m, p), cnt in sorted(cats_by.items()):
        md.append(f"| {m} | {p} | " + " | ".join(str(cnt.get(c, 0)) for c in all_cats) + " |")
    md.append("\nExample cases to annotate in the report:\n")
    for (m, c), ex in sorted(examples.items()):
        md.append(f"- **{m} / {c}**: {', '.join(ex)}")

    md.append("\n## 4. Model - use-case fit (per-prompt selection)\n")
    md.append(f"Gate: schema_valid_after_repair >= {GATES['min_schema_valid_after_repair']}; "
              "then highest primary metric; ties (within 0.01) broken by lower p95 latency, then lower cost.\n")
    md.append("| Prompt | Selected model | Primary metric | Schema valid (after repair) | p95 (s) | Runner-up |")
    md.append("|---|---|---|---|---|---|")
    latest_ver = {}
    for (m, p, v) in rows:
        latest_ver[p] = max(latest_ver.get(p, "0.0.0"), v, key=lambda x: tuple(map(int, x.split("."))))
    for p in sorted(latest_ver):
        cands = [rows[k][0] for k in rows if k[1] == p and k[2] == latest_ver[p]]
        ok = [s for s in cands if s["schema_valid_after_repair"] >= GATES["min_schema_valid_after_repair"]] or cands
        ok.sort(key=lambda s: (-round(s["primary_value"], 2), s["latency_p95_s"], s["est_cost_usd_total"]))
        best = ok[0]; ru = ok[1]["model"] if len(ok) > 1 else "-"
        md.append(f"| {p}@{latest_ver[p]} | **{best['model']}** | {best['primary_metric']} = {best['primary_value']:.3f} "
                  f"| {best['schema_valid_after_repair']:.2f} | {best['latency_p95_s']:.1f} | {ru} |")

    if args.baseline and args.candidate:
        md.append(f"\n## 5. Migration gate check: {args.baseline} -> {args.candidate}\n")
        md.append("| Prompt | Baseline metric | Candidate metric | Drop | Cand. schema valid | p95 ratio | Gate |")
        md.append("|---|---|---|---|---|---|---|")
        for p in sorted(latest_ver):
            kb, kc = (args.baseline, p, latest_ver[p]), (args.candidate, p, latest_ver[p])
            if kb in rows and kc in rows:
                b, c = rows[kb][0], rows[kc][0]
                drop = b["primary_value"] - c["primary_value"]
                ratio = c["latency_p95_s"] / max(b["latency_p95_s"], 1e-6)
                passed = (c["schema_valid_after_repair"] >= GATES["min_schema_valid_after_repair"]
                          and drop <= GATES["max_primary_drop"] and ratio <= GATES["max_p95_increase_ratio"])
                md.append(f"| {p} | {b['primary_value']:.3f} | {c['primary_value']:.3f} | {drop:+.3f} "
                          f"| {c['schema_valid_after_repair']:.2f} | {ratio:.2f} | {'PASS' if passed else 'FAIL'} |")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nWritten -> {args.out}")


if __name__ == "__main__":
    main()
