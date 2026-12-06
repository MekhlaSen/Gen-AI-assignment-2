"""Query path:
user query -> DoS check -> input guardrail -> ontology route -> follow-up rewrite (memory) -> semantic cache
-> hybrid multimodal retrieval -> scope check -> prompt (variant + ontology) -> LLM -> output guardrail
-> grounded answer with citations -> memory / cache update.
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field

from .config import Config
from .embeddings import Reranker, make_embedder
from .guardrails import REFUSAL, InputGuard, OutputGuard, RateLimiter
from .index import HybridIndex, load_embedder_state
from .llm import MockLLM, OpenAICompatLLM
from .memory import ConversationMemory, SemanticCache, Turn
from .ontology import Ontology
from .prompts import VARIANTS, load_optimized
from .prompts.variants import sources_block
from .retriever import HybridRetriever
from .tokens import count_tokens

OUT_OF_SCOPE = "This question is outside the scope of the banking & finance document collection."


@dataclass
class Answer:
    question: str
    rewritten: str
    answer: str
    citations: list[dict] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)
    route: dict = field(default_factory=dict)
    refused: bool = False
    reason: str = ""
    guard_flags: list[str] = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    tokens: dict = field(default_factory=dict)
    cache: str = ""
    variant: str = ""
    grounding: float | None = None
    context_texts: list[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


class RAGSystem:
    def __init__(self, cfg: Config, llm: str = "openai", retrieval_mode: str = "multimodal", index_dir: str = "index",
                 use_reranker: bool | None = None):
        self.cfg = cfg
        art = cfg.path("artifacts")
        self.index = HybridIndex.load(art / index_dir)
        self.chunk_by_id = {c.chunk_id: c for c in self.index.chunks}
        ecfg = dict(cfg["embedding"])
        if self.index.embedder_name.startswith("tfidf"):
            ecfg["model"] = "tfidf"
        self.embedder = make_embedder(ecfg)
        load_embedder_state(self.embedder, art / index_dir)
        self.onto = Ontology(cfg.path("ontology"), cfg.path("manifest"))
        rr = None
        if (cfg["retrieval"]["rerank"] if use_reranker is None else use_reranker):
            try:
                rr = Reranker(cfg["retrieval"]["reranker"])
            except Exception:  # noqa: BLE001
                rr = None
        self.retriever = HybridRetriever(self.index, self.embedder, self.onto, cfg["retrieval"], rr, retrieval_mode)
        self.llm = MockLLM() if llm == "mock" else OpenAICompatLLM(cfg["llm"])
        g = cfg["guardrails"]
        self.limiter = RateLimiter(g["rate_limit_per_min"], g["burst"], g["max_concurrent"], g["max_query_chars"])
        domain = {w for vals in self.onto.topics.values() for kw in vals for w in kw.split()} | \
                 {w for vals in self.onto.doc_types.values() for kw in vals for w in kw.split()} | \
                 {"bank", "banks", "banking", "rbi", "loan", "loans", "deposit", "credit", "finance", "financial", "fy",
                  "interest", "rate", "capital", "npa", "ratio", "profit", "revenue", "branch", "customers"}
        self.in_guard = InputGuard(g, domain)
        self.out_guard = OutputGuard(g)
        self.memory = ConversationMemory(cfg["memory"]["max_turns"])
        self.cache = SemanticCache(cfg.path("artifacts") / "semantic_cache.json", cfg["memory"]["cache_threshold"],
                                   cfg["memory"]["semantic_cache"])
        self.optimized = load_optimized(cfg.path("artifacts") / "optimized_prompt.json")
        self.tok = cfg["llm"]["tokenizer"]

    # ------------------------------------------------------------------------------------------
    def ask(self, question: str, session_id: str = "default", client_id: str = "default", variant: str | None = None,
            use_guards: bool = True, use_cache: bool = True, use_memory: bool = True, k: int | None = None) -> Answer:
        variant = variant or self.cfg["prompting"]["variant"]
        T, t0 = {}, time.perf_counter()
        ans = Answer(question, question, "", variant=variant)

        def done(text, refused=False, reason=""):
            ans.answer, ans.refused, ans.reason = text, refused, reason
            T["total"] = time.perf_counter() - t0
            ans.timings = {k2: round(v, 4) for k2, v in T.items()}
            return ans

        # 1. DoS + input guardrails
        if use_guards:
            t = time.perf_counter()
            msg = self.limiter.check(client_id, question)
            T["dos"] = time.perf_counter() - t
            if msg:
                ans.guard_flags.append("rate_limited"); return done(msg, True, "dos")
            t = time.perf_counter()
            g = self.in_guard.check(question)
            T["input_guard"] = time.perf_counter() - t
            if not g.allowed:
                ans.guard_flags += g.flags; return done(g.reason, True, "input_guard")
        if use_guards and not self.limiter.acquire():
            return done("Server busy, please retry.", True, "dos")
        try:
            # 2. route + memory rewrite
            t = time.perf_counter()
            route = self.onto.route(question)
            rewritten = question
            if use_memory:
                rewritten, route, was_fu = self.memory.rewrite(
                    session_id, question, route, self.llm if self.cfg["memory"]["followup_rewrite"] == "llm" else None)
                if was_fu:
                    ans.guard_flags.append("follow_up_rewritten")
            ans.rewritten, ans.route = rewritten, route.as_dict()
            T["route_memory"] = time.perf_counter() - t
            # 3. cache
            qvec = self.embedder.embed_query(rewritten)
            if use_cache:
                hit = self.cache.get(rewritten, qvec, route)
                if hit:
                    ans.citations, ans.retrieved, ans.cache = hit["citations"], hit["retrieved"], hit["cache"]
                    ans.tokens = {"input": 0, "output": 0, "context": 0}
                    return done(hit["answer"])
            # 4. retrieval
            t = time.perf_counter()
            res = self.retriever.retrieve(rewritten, route, k)
            T["retrieve"] = time.perf_counter() - t
            ans.retrieved = [r.chunk.chunk_id for r in res.items]
            ans.context_texts = [r.chunk.text for r in res.items]
            if use_guards and res.max_dense < self.cfg["retrieval"]["min_relevance"] and not self.in_guard.in_domain(rewritten):
                ans.guard_flags.append("out_of_scope"); return done(OUT_OF_SCOPE, True, "out_of_scope")
            # 5. generation
            t = time.perf_counter()
            items = res.items
            history = self.memory.history(session_id) if use_memory else []
            if variant == "react":
                text, tin, tout, items = self._react(rewritten, items, route, history)
            else:
                msgs = VARIANTS[variant](rewritten, items, route, history, optimized=self.optimized)
                r = self.llm.chat(msgs)
                text, tin, tout = r.text.strip(), r.input_tokens, r.output_tokens
            T["generate"] = time.perf_counter() - t
            ctx_tokens = sum(it.chunk.n_tokens for it in items)
            ans.tokens = {"input": tin, "output": tout, "context": ctx_tokens}
            # 6. output guardrail
            final = text
            if use_guards:
                t = time.perf_counter()
                oc = self.out_guard.check(text, [it.chunk.text for it in items])
                T["output_guard"] = time.perf_counter() - t
                ans.grounding = round(oc.grounding, 3)
                ans.guard_flags += oc.issues
                final = oc.answer
            cited = sorted({int(x) for x in re.findall(r"\[S(\d+)\]", final)})
            ans.citations = [{"sid": f"S{i}", "chunk_id": items[i - 1].chunk.chunk_id, "source": items[i - 1].chunk.source,
                              "page": items[i - 1].chunk.page, "modality": items[i - 1].chunk.modality}
                             for i in cited if 1 <= i <= len(items)]
            refused = final.startswith("I could not find")
            if use_memory:
                self.memory.add(session_id, Turn(question, rewritten, final, route.as_dict(), ans.retrieved))
            if use_cache and not refused:
                self.cache.put(rewritten, qvec, route, {"answer": final, "citations": ans.citations, "retrieved": ans.retrieved})
            return done(final, refused, "no_evidence" if refused else "")
        finally:
            if use_guards:
                self.limiter.release()

    def _react(self, q, items, route, history, max_steps: int = 2):
        msgs = VARIANTS["react"](q, items, route, history)
        tin = tout = 0
        all_items = list(items)
        for _ in range(max_steps + 1):
            r = self.llm.chat(msgs, stop=["Observation:"])
            tin += r.input_tokens; tout += r.output_tokens
            m = re.search(r"Action:\s*search\[(.+?)\]", r.text)
            a = re.search(r"Answer:\s*(.+)", r.text, re.S)
            if a and not m:
                return a.group(1).strip(), tin, tout, all_items
            if not m:
                return r.text.strip(), tin, tout, all_items
            new = [x for x in self.retriever.retrieve(m.group(1), None, 3).items
                   if x.chunk.chunk_id not in {y.chunk.chunk_id for y in all_items}]
            start = len(all_items)
            all_items += new
            obs = "\n".join(f"[S{start + i}] {x.chunk.source} p.{x.chunk.page} ({x.chunk.modality})\n{x.chunk.text}"
                            for i, x in enumerate(new, 1)) or "No new sources."
            msgs = msgs + [{"role": "assistant", "content": r.text.strip()}, {"role": "user", "content": f"Observation:\n{obs}"}]
        return REFUSAL, tin, tout, all_items

    # ------------------------------------------------------------------------------------------
    def naive_context_tokens(self, question: str, n_pages: int = 3) -> int:
        """Naive baseline: whole pages (all elements, raw) of the top-n distinct pages from text-only dense search,
        images counted as VLM visual tokens instead of OCR text, no ontology filter, no budget."""
        from .tokens import vlm_image_tokens
        res = HybridRetriever(self.index, self.embedder, self.onto, self.cfg["retrieval"], None, "dense").retrieve(question, k=20)
        pages = []
        for r in res.candidates:
            key = (r.chunk.doc_id, r.chunk.page)
            if key not in pages:
                pages.append(key)
            if len(pages) >= n_pages:
                break
        total = 0
        for c in self.index.chunks:
            if (c.doc_id, c.page) in pages:
                if c.modality == "image" and c.meta.get("img_w"):
                    total += vlm_image_tokens(int(c.meta["img_w"]), int(c.meta["img_h"]))
                else:
                    total += c.n_tokens
        return total + count_tokens(question, self.tok) + 60
