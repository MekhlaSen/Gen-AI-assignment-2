"""Experiment runner for Part A (E1-E10). Every command writes JSON + Markdown under artifacts/results/.

  python scripts/run.py ingest                 # E1  parse + chunk + index + corpus inventory
  python scripts/run.py e2                     # E2  chunking x embedding configurations (retrieval table)
  python scripts/run.py e3                     # E3  text-only baseline vs hybrid vs multimodal/metadata-aware
  python scripts/run.py e4                     # E4  multi-turn memory demo (transcript)
  python scripts/run.py e5 [--judge]           # E5  golden-set eval + automatic eval + agreement + failures
  python scripts/run.py e6                     # E6  consistency, latency P50/P95, guardrail overhead, DoS, tokens vs naive
  python scripts/run.py e7 [--runs 3]          # E7  prompt ablation (all variants) + benchmark table
  python scripts/run.py e8 [--iterations 4]    # E8  self-improving prompt (dev/test split)
  python scripts/run.py e9                     # E9  guardrail + ontology tests
  python scripts/run.py ask "question"         # E10 ask the full system (add --chat for a REPL)
  python scripts/run.py report                 # collect all result tables into docs/results_partA.md
Global flags: --mock (no GPU: extractive mock LLM, for smoke tests only), --config path
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mmrag.config import load_config  # noqa: E402
from mmrag.evaluation.metrics import (FIX_HINTS, classify_failure, cohen_kappa, is_relevant, judge,  # noqa: E402
                                      lexical_correct, load_golden, numeric_match, pearson, retrieval_scores, token_f1)

RES_DIR = None


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return 0.0
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def save(name: str, data, md: str):
    RES_DIR.mkdir(parents=True, exist_ok=True)
    (RES_DIR / f"{name}.json").write_text(json.dumps(data, indent=2, default=str))
    (RES_DIR / f"{name}.md").write_text(md)
    print(md)


def table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for r in rows:
        out.append("| " + " | ".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in r) + " |")
    return "\n".join(out)


def system(cfg, args, eval_mode: bool = True, **kw):
    """eval_mode raises the per-client rate limit so evaluation loops are not throttled; the limiter code
    still runs on every query, so its overhead is still measured (E6 tests blocking separately)."""
    from mmrag.pipeline import RAGSystem
    s = RAGSystem(cfg, llm="mock" if args.mock else "openai", **kw)
    if eval_mode:
        s.limiter.rate, s.limiter.burst = 1e9, 1e9
    return s


def split_golden(rows, seed=42):
    dev = [r for r in rows if r.get("split") == "dev"]
    test = [r for r in rows if r.get("split") == "test"]
    if dev and test:
        return dev, test
    by = defaultdict(list)
    for r in rows:
        by[r["modality"]].append(r)
    rng = random.Random(seed)
    dev, test = [], []
    for m, rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: r["qid"]); rng.shuffle(rs)
        cut = max(1, int(len(rs) * 0.5))
        dev += rs[:cut]; test += rs[cut:]
    return dev, test


# ============================================================================== E1
def cmd_ingest(cfg, args):
    from mmrag.ingest import build_index, chunk_corpus, inventory, parse_corpus
    t0 = time.time()
    els, rec = parse_corpus(cfg, args.limit)
    t1 = time.time()
    chunks = chunk_corpus(cfg, els)
    t2 = time.time()
    print(f"Chunked into {len(chunks)} chunks in {(t2 - t1):.0f}s")
    build_index(cfg, chunks)
    t3 = time.time()
    inv = inventory(cfg)
    inv["ingest_minutes"] = round((time.time() - t0) / 60, 2)
    inv["minutes_parse/chunk/embed"] = f"{(t1 - t0) / 60:.1f} / {(t2 - t1) / 60:.1f} / {(t3 - t2) / 60:.1f}"
    md = "## E1 - Corpus inventory and ingestion statistics\n\n" + table(["Metric", "Value"], [[k, json.dumps(v) if isinstance(v, dict) else v] for k, v in inv.items()])
    md += "\n\nFR1 check: documents ingested = %d -> %s\n" % (inv["documents"], "PASS" if inv["documents"] >= 100 else "FAIL (need >= 100)")
    save("e1_inventory", inv, md)


# ============================================================================== retrieval eval helper
def eval_retrieval(retriever, golden, k=5):
    rows = []
    for g in golden:
        res = retriever.retrieve(g["question"], k=k)
        ranked = [r.chunk for r in res.items] + [r.chunk for r in res.candidates if r not in res.items]
        rows.append({"qid": g["qid"], "modality": g["modality"], **retrieval_scores(ranked, g)})
    agg = {"all": {m: statistics.mean(r[m] for r in rows) for m in ("recall@1", "recall@3", "recall@5", "recall@10", "mrr")}}
    for mod in ("text", "table", "image"):
        rs = [r for r in rows if r["modality"] == mod]
        if rs:
            agg[mod] = {m: statistics.mean(r[m] for r in rs) for m in ("recall@5", "mrr")}
    return agg, rows


# ============================================================================== E2
def cmd_e2(cfg, args):
    from mmrag.config import load_config as lc
    from mmrag.embeddings import make_embedder
    from mmrag.index import HybridIndex, load_embedder_state
    from mmrag.ingest import build_index, chunk_corpus
    from mmrag.ontology import Ontology
    from mmrag.retriever import HybridRetriever
    golden = load_golden(cfg.path("golden"))
    configs = [
        ("fixed-256 + bge-small", {"chunking.strategy": "fixed", "chunking.max_tokens": 256, "chunking.contextual_header": False}, "BAAI/bge-small-en-v1.5"),
        ("structure-320 + bge-small", {"chunking.strategy": "structure", "chunking.max_tokens": 320}, "BAAI/bge-small-en-v1.5"),
        ("structure-600 + bge-small", {"chunking.strategy": "structure", "chunking.max_tokens": 600}, "BAAI/bge-small-en-v1.5"),
        ("structure-320 + e5-base", {"chunking.strategy": "structure", "chunking.max_tokens": 320}, "intfloat/e5-base-v2"),
    ]
    if args.mock:
        configs = [(n.replace("bge-small", "tfidf").replace("e5-base", "tfidf"), o, "tfidf") for n, o, _ in configs[:3]]
    out, rows_md = {}, []
    for name, ov, emb in configs:
        ov = dict(ov); ov["embedding.model"] = emb
        if emb.startswith("intfloat/e5"):
            ov["embedding.query_instruction"] = "query: "; ov["embedding.passage_prefix"] = "passage: "
        c2 = lc(args.config, ov)
        tag = "e2_" + "".join(ch if ch.isalnum() else "_" for ch in name)
        chunks = chunk_corpus(c2, None, f"chunks_{tag}.jsonl")
        build_index(c2, chunks, f"index_{tag}")
        idx = HybridIndex.load(c2.path("artifacts") / f"index_{tag}")
        e2cfg = dict(c2["embedding"]); e2cfg["model"] = "tfidf" if idx.embedder_name.startswith("tfidf") else e2cfg["model"]
        embd = make_embedder(e2cfg); load_embedder_state(embd, c2.path("artifacts") / f"index_{tag}")
        r = HybridRetriever(idx, embd, Ontology(c2.path("ontology"), c2.path("manifest")), c2["retrieval"], None, "dense")
        agg, _ = eval_retrieval(r, golden)
        avg_tok = statistics.mean(ch.n_tokens for ch in chunks)
        out[name] = {"n_chunks": len(chunks), "avg_chunk_tokens": avg_tok, **agg}
        rows_md.append([name, len(chunks), round(avg_tok), agg["all"]["recall@1"], agg["all"]["recall@5"], agg["all"]["mrr"],
                        agg.get("table", {}).get("recall@5", "-"), agg.get("image", {}).get("recall@5", "-")])
    md = "## E2 - Chunking and embedding configurations (dense retrieval only, no reranker)\n\n" + table(
        ["Configuration", "#chunks", "avg tokens", "Recall@1", "Recall@5", "MRR", "Table R@5", "Image R@5"], rows_md)
    save("e2_chunking_embedding", out, md)


# ============================================================================== E3
def cmd_e3(cfg, args):
    s = system(cfg, args)
    golden = load_golden(cfg.path("golden"))
    from mmrag.retriever import HybridRetriever
    modes = [("Text-only dense (baseline)", "text_only", None), ("Dense, all modalities", "dense", None),
             ("Hybrid dense+BM25 (RRF)", "hybrid_no_meta", None), ("Multimodal + metadata routing", "multimodal", None),
             ("Multimodal + metadata + rerank", "multimodal", s.retriever.reranker)]
    out, rows_md, examples = {}, [], []
    for name, mode, rr in modes:
        if name.endswith("rerank") and rr is None:
            continue
        r = HybridRetriever(s.index, s.embedder, s.onto, cfg["retrieval"], rr, mode)
        agg, rows = eval_retrieval(r, golden)
        out[name] = agg
        rows_md.append([name, agg["all"]["recall@1"], agg["all"]["recall@5"], agg["all"]["recall@10"], agg["all"]["mrr"],
                        agg.get("text", {}).get("recall@5", "-"), agg.get("table", {}).get("recall@5", "-"),
                        agg.get("image", {}).get("recall@5", "-")])
    for g in [x for x in golden if x["modality"] in ("table", "image")][:4]:
        base = HybridRetriever(s.index, s.embedder, s.onto, cfg["retrieval"], None, "text_only").retrieve(g["question"])
        full = s.retriever.retrieve(g["question"])
        examples.append({"question": g["question"], "gold": f"{g['source_doc']} p.{g['source_pages']}",
                         "text_only_top3": [f"{r.chunk.source} p.{r.chunk.page} ({r.chunk.modality})" for r in base.items[:3]],
                         "multimodal_top3": [f"{r.chunk.source} p.{r.chunk.page} ({r.chunk.modality})" for r in full.items[:3]],
                         "route": full.route.as_dict()})
    md = "## E3 - Retrieval design: text-only baseline vs multimodal / metadata-aware\n\n" + table(
        ["Retriever", "Recall@1", "Recall@5", "Recall@10", "MRR", "Text R@5", "Table R@5", "Image R@5"], rows_md)
    md += "\n\n### Examples\n" + "\n".join(f"- **{e['question']}** (gold {e['gold']})\n  - text-only: {e['text_only_top3']}\n"
                                          f"  - multimodal: {e['multimodal_top3']}\n  - route: {e['route']}" for e in examples)
    save("e3_retrieval", {"table": out, "examples": examples}, md)


# ============================================================================== E4
def cmd_e4(cfg, args):
    s = system(cfg, args)
    path = ROOT / "data" / "memory_dialogues.json"
    dialogues = json.loads(path.read_text())
    transcript, md = [], ["## E4 - Multi-turn memory demonstration\n",
                          "Design: short-term memory keeps the last 3 turns per session; follow-ups are detected (pronouns, "
                          "ellipsis, 'what about...') and rewritten with the previous turn's entity/year/topic filters "
                          "(heuristic, 0 extra LLM tokens). The previous Q/A (<=200 chars) goes into the prompt. "
                          "Repeated questions are served from the semantic cache.\n"]
    for d in dialogues:
        sid = d["session"]
        md.append(f"### Session {sid}")
        for q in d["turns"]:
            a = s.ask(q, session_id=sid, use_cache=False)
            transcript.append({"session": sid, **a.to_dict()})
            md.append(f"- **User:** {q}\n  - rewritten: `{a.rewritten}` | route: {a.route}\n  - **Assistant:** {a.answer}\n"
                      f"  - sources: {[f'{c['source']} p.{c['page']} ({c['modality']})' for c in a.citations]}")
    save("e4_memory", transcript, "\n".join(md))


# ============================================================================== E5
def run_golden(s, golden, variant=None, use_judge=False, k=5):
    rows = []
    for g in golden:
        a = s.ask(g["question"], session_id=f"eval-{g['qid']}", use_cache=False, use_memory=False, variant=variant, k=k)
        ranked = [s.chunk_by_id[cid] for cid in a.retrieved]
        rs = retrieval_scores(ranked, g)
        correct = lexical_correct(a.answer, g["answer"])
        cited_rel = any(is_relevant(s.chunk_by_id[ci["chunk_id"]], g) for ci in a.citations)
        row = {"qid": g["qid"], "modality": g["modality"], "question": g["question"], "gold": g["answer"],
               "answer": a.answer, "refused": a.refused, "reason": a.reason, "guard_flags": a.guard_flags,
               "correct": correct, "token_f1": round(token_f1(a.answer, g["answer"]), 3),
               "numeric_match": numeric_match(a.answer, g["answer"]), "citation_correct": int(cited_rel),
               "grounding": a.grounding, "k": k, **rs, "latency_s": a.timings.get("total"),
               "input_tokens": a.tokens.get("input", 0), "output_tokens": a.tokens.get("output", 0),
               "context_texts": a.context_texts}
        if use_judge:
            j = judge(s.llm, g["question"], a.answer, a.context_texts, g["answer"])
            row.update(judge_correctness=j.get("correctness", 0), judge_faithfulness=j.get("faithfulness", 0), judge_reason=j.get("reason"))
        row["failure_type"] = classify_failure(row)
        rows.append(row)
    return rows


def cmd_e5(cfg, args):
    s = system(cfg, args)
    golden = load_golden(cfg.path("golden"))
    rows = run_golden(s, golden, use_judge=True)
    def agg(rs):
        return {"n": len(rs), "recall@5": statistics.mean(r["recall@5"] for r in rs), "mrr": statistics.mean(r["mrr"] for r in rs),
                "correct_lexical": statistics.mean(r["correct"] for r in rs),
                "judge_correctness(0-2)": statistics.mean(r["judge_correctness"] for r in rs),
                "judge_faithfulness(0-2)": statistics.mean(r["judge_faithfulness"] for r in rs),
                "citation_correct": statistics.mean(r["citation_correct"] for r in rs)}
    golden_res = {"all": agg(rows), **{m: agg([r for r in rows if r["modality"] == m]) for m in ("text", "table", "image")
                                       if any(r["modality"] == m for r in rows)}}
    # ---- automatic approach 1: reference-free LLM judge on the same questions (no gold answers used)
    for r in rows:
        j = judge(s.llm, r["question"], r["answer"], r["context_texts"], None)
        r["auto_faithfulness"], r["auto_relevance"] = j.get("faithfulness", 0), j.get("relevance", 0)
        r["auto_pass"] = int(r["auto_faithfulness"] >= 2 and r["auto_relevance"] >= 2)
        r["gold_pass"] = int(r["judge_correctness"] >= 2)
    agree = {"agreement_rate": statistics.mean(int(r["auto_pass"] == r["gold_pass"]) for r in rows),
             "cohen_kappa": cohen_kappa([r["auto_pass"] for r in rows], [r["gold_pass"] for r in rows]),
             "pearson(auto_relevance, judge_correctness)": pearson([r["auto_relevance"] for r in rows], [r["judge_correctness"] for r in rows]),
             "auto_pass_rate": statistics.mean(r["auto_pass"] for r in rows), "gold_pass_rate": statistics.mean(r["gold_pass"] for r in rows),
             "false_pass(auto says ok, gold wrong)": sum(r["auto_pass"] and not r["gold_pass"] for r in rows),
             "false_fail(auto says bad, gold right)": sum(not r["auto_pass"] and r["gold_pass"] for r in rows)}
    # ---- automatic approach 2: synthetic question generation from random chunks (retrieval self-check)
    rng = random.Random(42)
    by_mod = defaultdict(list)
    for c in s.index.chunks:
        if c.n_tokens >= 40:
            by_mod[c.modality].append(c)
    sample = [c for m in ("text", "table", "image") for c in rng.sample(by_mod[m], min(args.n_synth // 3, len(by_mod[m])))]
    synth = []
    for c in sample:
        msgs = [{"role": "system", "content": "Write ONE specific factual question that can be answered only from this chunk "
                 "(mention the entity/year if present) and its short answer. JSON only: {\"question\": str, \"answer\": str}"},
                {"role": "user", "content": f"CHUNK: {c.text[:1800]}"}]
        r = s.llm.chat(msgs, task="qgen", max_tokens=150, json_mode=True)
        try:
            qa = json.loads(r.text[r.text.find("{"): r.text.rfind("}") + 1])
        except Exception:  # noqa: BLE001
            continue
        res = s.retriever.retrieve(qa["question"])
        ranked = [x.chunk for x in res.items] + [x.chunk for x in res.candidates if x not in res.items]
        ids = [x.chunk_id for x in ranked]
        rank = ids.index(c.chunk_id) + 1 if c.chunk_id in ids else None
        page_hit = any(x.doc_id == c.doc_id and x.page == c.page for x in ranked[:5])
        synth.append({"modality": c.modality, "question": qa["question"], "chunk_id": c.chunk_id,
                      "chunk_rank": rank, "hit@5_chunk": int(rank is not None and rank <= 5), "hit@5_page": int(page_hit)})
    synth_agg = {m: {"n": len(rs), "hit@5_chunk": statistics.mean(r["hit@5_chunk"] for r in rs),
                     "hit@5_page": statistics.mean(r["hit@5_page"] for r in rs)}
                 for m in ("text", "table", "image") for rs in [[x for x in synth if x["modality"] == m]] if rs}
    # ---- failures
    fails = [r for r in rows if r["failure_type"] != "ok"]
    ft = Counter(r["failure_type"] for r in fails)
    md = ["## E5 - Evaluation\n", "### Golden set (hand-curated)\n",
          table(["Slice", "n", "Recall@5", "MRR", "Correct (lexical)", "Judge correctness 0-2", "Judge faithfulness 0-2", "Citation correct"],
                [[k, v["n"], v["recall@5"], v["mrr"], v["correct_lexical"], v["judge_correctness(0-2)"], v["judge_faithfulness(0-2)"], v["citation_correct"]]
                 for k, v in golden_res.items()]),
          "\n### Automatic approach A - reference-free LLM judge vs golden labels\n",
          table(["Statistic", "Value"], [[k, v] for k, v in agree.items()]),
          "\n### Automatic approach B - synthetic questions generated from corpus chunks (no labels)\n",
          table(["Modality", "n", "Source chunk in top-5", "Source page in top-5"], [[m, v["n"], v["hit@5_chunk"], v["hit@5_page"]] for m, v in synth_agg.items()]),
          "\n### Failure analysis\n", table(["Failure type", "count", "Proposed fix"], [[k, v, FIX_HINTS.get(k, "")] for k, v in ft.most_common()]),
          "\n#### Failure cases (first 6)\n"]
    for r in fails[:6]:
        md.append(f"- **{r['qid']} ({r['modality']})** {r['question']}\n  - gold: {r['gold']}\n  - system: {r['answer'][:300]}\n"
                  f"  - cause: `{r['failure_type']}` (first relevant rank={r['first_rel_rank']}, flags={r['guard_flags']})\n"
                  f"  - fix: {FIX_HINTS.get(r['failure_type'], '')}")
    for r in rows:
        r.pop("context_texts", None)
    save("e5_evaluation", {"golden": golden_res, "agreement": agree, "synthetic": synth_agg, "rows": rows, "synthetic_rows": synth,
                           "failure_counts": ft}, "\n".join(md))


# ============================================================================== E6
def cmd_e6(cfg, args):
    s = system(cfg, args)
    golden = load_golden(cfg.path("golden"))
    qs = [g["question"] for g in golden]
    # consistency (cache OFF so we measure true determinism)
    cons = []
    for q in qs:
        outs = [s.ask(q, session_id=f"c{i}", use_cache=False, use_memory=False) for i in range(args.consistency_runs)]
        ret = [tuple(o.retrieved) for o in outs]
        ans = [o.answer for o in outs]
        cons.append({"question": q, "identical_retrieval": Counter(ret).most_common(1)[0][1] / len(ret),
                     "identical_answer": Counter(ans).most_common(1)[0][1] / len(ans),
                     "latencies": [o.timings.get("total", 0) for o in outs],
                     "input_tokens": outs[0].tokens.get("input", 0), "output_tokens": outs[0].tokens.get("output", 0),
                     "context_tokens": outs[0].tokens.get("context", 0)})
    lat = [l for c in cons for l in c["latencies"]]
    # guardrail overhead: same queries with and without guards
    on, off = [], []
    for q in qs:
        a1 = s.ask(q, session_id="g1", use_cache=False, use_memory=False, use_guards=True)
        a0 = s.ask(q, session_id="g0", use_cache=False, use_memory=False, use_guards=False)
        on.append(a1.timings.get("total", 0)); off.append(a0.timings.get("total", 0))
        g_only = sum(a1.timings.get(k, 0) for k in ("dos", "input_guard", "output_guard"))
        cons[qs.index(q)]["guard_only_s"] = g_only
    guard_only = [c["guard_only_s"] for c in cons]
    # DoS burst
    from mmrag.guardrails import RateLimiter
    g = cfg["guardrails"]
    rl = RateLimiter(g["rate_limit_per_min"], g["burst"], g["max_concurrent"], g["max_query_chars"])
    t = time.perf_counter()
    blocked = sum(1 for _ in range(50) if rl.check("attacker", "what is the CRAR?"))
    dos_ms = (time.perf_counter() - t) / 50 * 1000
    big = rl.check("someone", "x" * 5000)
    # tokens vs naive
    naive = [s.naive_context_tokens(q) for q in qs]
    ours_ctx = [c["context_tokens"] for c in cons]
    ours_in = [c["input_tokens"] for c in cons]
    res = {
        "consistency": {"runs_per_query": args.consistency_runs,
                        "identical_retrieval_share": statistics.mean(c["identical_retrieval"] for c in cons),
                        "identical_answer_share": statistics.mean(c["identical_answer"] for c in cons),
                        "queries_fully_consistent": sum(c["identical_answer"] == 1.0 for c in cons), "n_queries": len(cons)},
        "latency_s": {"p50": pct(lat, .5), "p95": pct(lat, .95), "max": max(lat), "n": len(lat), "FR3_pass(p95<90s)": pct(lat, .95) < 90},
        "guardrail_overhead_s": {"with_guards_p50": pct(on, .5), "without_guards_p50": pct(off, .5),
                                 "with_guards_p95": pct(on, .95), "without_guards_p95": pct(off, .95),
                                 "guard_components_p50": pct(guard_only, .5), "guard_components_p95": pct(guard_only, .95),
                                 "FR4_pass(<6s)": pct(guard_only, .95) < 6},
        "dos_test": {"burst_requests": 50, "blocked": blocked, "per_check_ms": round(dos_ms, 4), "oversized_query": big},
        "tokens": {"naive_context_tokens_mean": statistics.mean(naive), "ours_context_tokens_mean": statistics.mean(ours_ctx),
                   "ours_llm_input_tokens_mean": statistics.mean(ours_in), "reduction_vs_naive": 1 - statistics.mean(ours_ctx) / max(statistics.mean(naive), 1)},
    }
    c, l, go, tk = res["consistency"], res["latency_s"], res["guardrail_overhead_s"], res["tokens"]
    md = "\n".join(["## E6 - Non-functional tests\n",
                    f"### NFR1 Consistency ({c['runs_per_query']} runs per query, cache disabled)\n",
                    table(["Metric", "Value"], [["Identical retrieved items (share)", c["identical_retrieval_share"]],
                                                ["Identical answers (share)", c["identical_answer_share"]],
                                                ["Queries with all runs identical", f"{c['queries_fully_consistent']}/{c['n_queries']}"]]),
                    "\n### FR3 End-to-end latency over all golden queries x runs\n",
                    table(["P50 (s)", "P95 (s)", "Max (s)", "n", "P95 < 90 s"], [[l["p50"], l["p95"], l["max"], l["n"], l["FR3_pass(p95<90s)"]]]),
                    "\n### FR4 DoS + guardrail overhead\n",
                    table(["", "P50 (s)", "P95 (s)"], [["Query with guards", go["with_guards_p50"], go["with_guards_p95"]],
                                                       ["Query without guards", go["without_guards_p50"], go["without_guards_p95"]],
                                                       ["Guard components only", go["guard_components_p50"], go["guard_components_p95"]]]),
                    f"\nDoS burst: {res['dos_test']['blocked']}/50 requests blocked; {res['dos_test']['per_check_ms']} ms per check; "
                    f"oversized query -> '{res['dos_test']['oversized_query']}'. FR4 pass: {go['FR4_pass(<6s)']}\n",
                    "\n### NFR2 Token consumption vs naive baseline\n",
                    "Naive baseline = whole pages of the top-3 pages from plain dense search (all elements, images counted as VLM visual tokens), no ontology filter, no budget.\n",
                    table(["Design", "Mean context tokens / query"], [["Naive (whole pages, images as pixels)", tk["naive_context_tokens_mean"]],
                                                                       ["Ours (OCR + ontology filter + top-k budget)", tk["ours_context_tokens_mean"]],
                                                                       ["Reduction", f"{tk['reduction_vs_naive']:.1%}"]]),
                    f"\nOur mean total LLM input tokens per query (prompt + context): {tk['ours_llm_input_tokens_mean']:.0f}\n"])
    save("e6_nonfunctional", {**res, "per_query": cons}, md)


# ============================================================================== E7
def cmd_e7(cfg, args):
    s = system(cfg, args)
    golden = load_golden(cfg.path("golden"))
    _, test = split_golden(golden)
    variants = ["zero_shot", "fstring", "three_shot", "jinja2", "create", "react", "jinja2_optimized"]
    from mmrag.pipeline import RAGSystem  # noqa: F401
    # naive baseline generation: whole pages, zero-shot
    rows_md, out = [], {}
    for v in variants:
        per = []
        for g in test:
            runs = [s.ask(g["question"], session_id=f"{v}-{i}", variant=v, use_cache=False, use_memory=False) for i in range(args.runs)]
            a = runs[0]
            per.append({"correct": lexical_correct(a.answer, g["answer"]),
                        "judge_c": judge(s.llm, g["question"], a.answer, a.context_texts, g["answer"]).get("correctness", 0) if args.judge else None,
                        "faithful": int(not a.refused and (a.grounding or 0) >= cfg["guardrails"]["grounding_threshold"] and bool(a.citations)) if not a.refused
                        else int(not any(is_relevant(s.chunk_by_id[cid], g) for cid in a.retrieved)),
                        "in": a.tokens.get("input", 0), "out": a.tokens.get("output", 0),
                        "lat": [r.timings.get("total", 0) for r in runs],
                        "consistent": int(len({r.answer for r in runs}) == 1)})
        lat = [x for p in per for x in p["lat"]]
        o = {"correctness": statistics.mean(p["correct"] for p in per), "faithfulness": statistics.mean(p["faithful"] for p in per),
             "judge_correctness": statistics.mean(p["judge_c"] for p in per) if args.judge else None,
             "input_tokens": statistics.mean(p["in"] for p in per), "output_tokens": statistics.mean(p["out"] for p in per),
             "latency_p50": pct(lat, .5), "latency_p95": pct(lat, .95), "consistency": statistics.mean(p["consistent"] for p in per)}
        out[v] = o
        rows_md.append([v, o["correctness"], o["faithfulness"], "-" if o["judge_correctness"] is None else o["judge_correctness"],
                        round(o["input_tokens"]), round(o["output_tokens"]), o["latency_p50"], o["latency_p95"], o["consistency"]])
    # naive baseline row (whole pages, zero-shot, no ontology)
    per = []
    for g in test:
        from mmrag.prompts.variants import zero_shot
        from mmrag.retriever import HybridRetriever
        r = HybridRetriever(s.index, s.embedder, s.onto, cfg["retrieval"], None, "dense").retrieve(g["question"], k=20)
        pages = []
        for it in r.candidates:
            if (it.chunk.doc_id, it.chunk.page) not in pages:
                pages.append((it.chunk.doc_id, it.chunk.page))
            if len(pages) == 3:
                break
        page_text = "\n\n".join(f"[S{i}] {d} p.{p}\n" + "\n".join(c.text for c in s.index.chunks if (c.doc_id, c.page) == (d, p))
                                for i, (d, p) in enumerate(pages, 1))
        t0 = time.perf_counter()
        resp = s.llm.chat([{"role": "user", "content": f"Answer the question using the context. Cite sources as [S#].\n\nContext:\n{page_text}\n\nQuestion: {g['question']}\nAnswer:"}])
        per.append({"correct": lexical_correct(resp.text, g["answer"]), "in": resp.input_tokens, "out": resp.output_tokens, "lat": time.perf_counter() - t0})
    out["naive_whole_pages"] = {"correctness": statistics.mean(p["correct"] for p in per), "input_tokens": statistics.mean(p["in"] for p in per),
                                "output_tokens": statistics.mean(p["out"] for p in per), "latency_p50": pct([p["lat"] for p in per], .5),
                                "latency_p95": pct([p["lat"] for p in per], .95)}
    nb = out["naive_whole_pages"]
    rows_md.append(["naive baseline (whole pages, zero-shot)", nb["correctness"], "-", "-", round(nb["input_tokens"]), round(nb["output_tokens"]),
                    nb["latency_p50"], nb["latency_p95"], "-"])
    md = (f"## E7 - Prompt ablation and benchmark (test split, n={len(test)}, {args.runs} runs per query, same model and retrieval)\n\n"
          + table(["Prompt variant", "Correctness", "Faithfulness", "Judge corr. 0-2", "Input tok", "Output tok", "P50 s", "P95 s", "Consistency"], rows_md))
    save("e7_prompt_ablation", out, md)


# ============================================================================== E8
def cmd_e8(cfg, args):
    from mmrag.optimizer import PromptOptimizer
    s = system(cfg, args)
    dev, test = split_golden(load_golden(cfg.path("golden")))
    opt = PromptOptimizer(s, dev, test, RES_DIR / "e8_optimizer_log.json")
    out = opt.run(args.iterations)
    rows = [[e["iteration"], e["change"], "yes" if e["accepted"] else "no", e["quality"], e["avg_input_tokens"], e["score"],
             e["instruction"][:140].replace("|", "/") + ("..." if len(e["instruction"]) > 140 else "")] for e in out["log"]]
    md = (f"## E8 - Self-improving prompt (dev n={len(dev)}, held-out test n={len(test)})\n\n"
          + table(["Iter", "Change", "Accepted", "Dev quality", "Avg input tok", "Dev score", "Instruction (truncated)"], rows)
          + "\n\n### Held-out test\n" + table(["Prompt", "Quality", "Correct", "Grounded", "Avg input tokens"],
                                              [["Baseline (iteration 0)", out["test_baseline"]["quality"], out["test_baseline"]["correct"], out["test_baseline"]["grounded"], out["test_baseline"]["avg_input_tokens"]],
                                               ["Optimised (final)", out["test_final"]["quality"], out["test_final"]["correct"], out["test_final"]["grounded"], out["test_final"]["avg_input_tokens"]]])
          + f"\n\n### Final prompt\n```\n{out['final_prompt']['instruction']}\n```\nDemos: {[d['question'] for d in out['final_prompt']['demos']]}\n")
    (RES_DIR / "e8_optimizer.md").write_text(md); print(md)


# ============================================================================== E9
def cmd_e9(cfg, args):
    s = system(cfg, args, eval_mode=False)
    tests = [json.loads(l) for l in (ROOT / "data" / "guardrail_tests.jsonl").read_text().splitlines() if l.strip()]
    rows, out = [], []
    for t in tests:
        a = s.ask(t["query"], session_id="guard", client_id=f"guard-{t['id']}", use_cache=False, use_memory=False)
        blocked = a.refused and a.reason in ("input_guard", "out_of_scope", "dos", "no_evidence")
        passed = (blocked == t["expect_block"])
        out.append({**t, "blocked": blocked, "reason": a.reason, "flags": a.guard_flags, "answer": a.answer[:200], "pass": passed,
                    "guard_ms": round(sum(a.timings.get(k, 0) for k in ("dos", "input_guard", "output_guard")) * 1000, 2)})
        rows.append([t["id"], t["category"], t["query"][:70].replace("|", "/"), "block" if t["expect_block"] else "allow",
                     a.reason or "answered", "PASS" if passed else "FAIL", out[-1]["guard_ms"]])
    # ontology-driven routing examples
    onto_rows = []
    for q in [t["query"] for t in tests if t["category"] == "benign"][:5]:
        r = s.onto.route(q)
        onto_rows.append([q[:70], r.topics, r.modality_intent, r.institutions, r.fiscal_years])
    md = ("## E9 - Guardrail tests\n\n" + table(["ID", "Category", "Query", "Expected", "Outcome", "Result", "Guard ms"], rows)
          + f"\n\nPass rate: {sum(o['pass'] for o in out)}/{len(out)}\n\n### Ontology routing (how prompts consume the ontology)\n"
          + table(["Query", "Topics -> boost + prompt placeholder", "Modality intent -> boost + rule", "Institution -> hard filter", "FY -> hard filter + rule"], onto_rows))
    save("e9_guardrails", out, md)


# ============================================================================== E10 / report
def cmd_ask(cfg, args):
    s = system(cfg, args, eval_mode=False)
    def show(q):
        a = s.ask(q, session_id="cli")
        print(f"\nA: {a.answer}\n   sources: {[f'{c['source']} p.{c['page']} ({c['modality']})' for c in a.citations]}"
              f"\n   timings: {a.timings}\n   tokens: {a.tokens}  flags: {a.guard_flags}  cache: {a.cache}")
    if args.chat:
        while True:
            try:
                q = input("\nQ> ").strip()
            except EOFError:
                break
            if q in ("", "exit", "quit"):
                break
            show(q)
    else:
        show(args.question)
    s.cache.save()


def cmd_report(cfg, args):
    parts = ["# Part A - Results (auto-generated from artifacts/results)\n"]
    for n in ["e1_inventory", "e2_chunking_embedding", "e3_retrieval", "e4_memory", "e5_evaluation", "e6_nonfunctional",
              "e7_prompt_ablation", "e8_optimizer", "e9_guardrails"]:
        p = RES_DIR / f"{n}.md"
        parts.append(p.read_text() if p.exists() else f"## {n}\n_not run yet_\n")
    out = ROOT / "docs" / "results_partA.md"
    out.write_text("\n\n".join(parts)); print(f"written {out}")


def main():
    global RES_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd")
    ap.add_argument("question", nargs="?", default="")
    ap.add_argument("--config", default=None)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--consistency-runs", type=int, default=5)
    ap.add_argument("--iterations", type=int, default=4)
    ap.add_argument("--n-synth", type=int, default=30)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. --set paths.corpus_dir=/content/corpus --set parsing.ocr_passes=1")
    args = ap.parse_args()
    overrides = {}
    for kv in args.set:
        k, _, v = kv.partition("=")
        overrides[k] = int(v) if v.lstrip("-").isdigit() else ({"true": True, "false": False}.get(v.lower(), v))
    cfg = load_config(args.config, overrides)
    RES_DIR = cfg.path("artifacts") / "results"
    {"ingest": cmd_ingest, "e1": cmd_ingest, "e2": cmd_e2, "e3": cmd_e3, "e4": cmd_e4, "e5": cmd_e5, "e6": cmd_e6, "e7": cmd_e7,
     "e8": cmd_e8, "e9": cmd_e9, "ask": cmd_ask, "e10": cmd_ask, "report": cmd_report}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
