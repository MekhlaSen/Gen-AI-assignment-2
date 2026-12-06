"""Metadata-aware, multimodal hybrid retrieval.

1. Ontology route (0 tokens): institution / fiscal-year hard filters, topic + modality intent soft signals
2. Dense (FAISS) top-k  +  BM25 top-k   within the filtered candidate set (fallback: unfiltered if empty)
3. Reciprocal Rank Fusion
4. Multimodal fusion: boost chunks whose modality matches the query intent (table/image) and whose
   topic matches the routed topic; guarantee at least one chunk of the intended modality survives
5. Cross-encoder re-rank of the top-N (optional)
6. Token-budgeted context selection (final_k and context_token_budget), deduplicated per page
"""
from __future__ import annotations

from dataclasses import dataclass

from .ontology import Ontology, Route
from .types import Retrieved


@dataclass
class RetrievalResult:
    items: list[Retrieved]
    route: Route
    max_dense: float
    filtered: bool
    candidates: list[Retrieved]        # pre-budget ranking (for Recall@k up to rerank_top_n)


class HybridRetriever:
    def __init__(self, index, embedder, onto: Ontology, rcfg, reranker=None, mode: str = "multimodal"):
        """mode: 'multimodal' (full design) | 'text_only' (E3 baseline: text chunks, dense only, no routing)
                 | 'dense' | 'hybrid_no_meta'"""
        self.index, self.emb, self.onto, self.cfg, self.reranker, self.mode = index, embedder, onto, rcfg, reranker, mode

    def retrieve(self, query: str, route: Route | None = None, k: int | None = None) -> RetrievalResult:
        cfg = self.cfg
        k = k or cfg["final_k"]
        route = route or self.onto.route(query)
        use_meta = self.mode in ("multimodal",)
        mask = None
        filtered = False
        if self.mode == "text_only":
            mask = self.index.modality == "text"
        elif use_meta and route.hard_filters():
            mask = self.index.mask(route.hard_filters())
            filtered = True
            if not mask.any():
                mask, filtered = None, False
        qv = self.emb.embed_query(query)
        dense = self.index.dense_search(qv, cfg["dense_k"], mask)
        max_dense = dense[0][1] if dense else 0.0
        fused: dict[int, float] = {}
        d_rank = {i: r for r, (i, _) in enumerate(dense)}
        d_score = dict(dense)
        for r, (i, _) in enumerate(dense):
            fused[i] = fused.get(i, 0) + 1 / (cfg["rrf_k"] + r + 1)
        b_rank = {}
        if self.mode in ("multimodal", "hybrid_no_meta"):
            for r, (i, _) in enumerate(self.index.bm25_search(query, cfg["bm25_k"], mask)):
                b_rank[i] = r
                fused[i] = fused.get(i, 0) + 1 / (cfg["rrf_k"] + r + 1)
        if use_meta:
            for i in fused:
                c = self.index.chunks[i]
                if route.modality_intent and c.modality == route.modality_intent:
                    fused[i] *= cfg["modality_boost"]
                if route.topics and c.meta.get("topic") in route.topics:
                    fused[i] *= cfg["topic_boost"]
        ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[: max(cfg["rerank_top_n"], k)]
        cands = [Retrieved(self.index.chunks[i], s, d_score.get(i, 0.0), b_rank.get(i), d_rank.get(i)) for i, s in ranked]
        if self.reranker is not None and cfg.get("rerank") and cands and self.mode == "multimodal":
            scores = self.reranker.score(query, [c.chunk.text for c in cands])
            for c, s in zip(cands, scores):
                boost = 0.5 if (route.modality_intent and c.chunk.modality == route.modality_intent) else 0.0
                c.rerank = s + boost
            cands.sort(key=lambda c: (-c.rerank, c.chunk.chunk_id))
        items = self._budget(cands, k, route)
        return RetrievalResult(items, route, max_dense, filtered, cands)

    def _budget(self, cands: list[Retrieved], k: int, route: Route) -> list[Retrieved]:
        out, used, seen = [], 0, set()
        budget = self.cfg["context_token_budget"]
        if self.mode == "multimodal" and route.modality_intent:
            first = next((c for c in cands[: self.cfg["rerank_top_n"]] if c.chunk.modality == route.modality_intent), None)
            if first and first not in cands[:k]:   # guarantee one chunk of the intended modality
                cands = [first] + [c for c in cands if c is not first]
        for c in cands:
            key = (c.chunk.doc_id, c.chunk.page, c.chunk.modality, c.chunk.text[:80])
            if key in seen:
                continue
            if out and used + c.chunk.n_tokens > budget:
                continue
            out.append(c); used += c.chunk.n_tokens; seen.add(key)
            if len(out) >= k:
                break
        return out
