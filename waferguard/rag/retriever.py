"""Hybrid FAISS + BM25 SOP/8D Retriever with signature-aware metadata filtering."""

from __future__ import annotations

from typing import Any

import numpy as np

from waferguard.core.decorators import circuit_breaker, timed
from waferguard.rag.chunker import SOPChunk
from waferguard.rag.index import HybridSOPIndex, tokenize


class HybridSOPRetriever:
    """Implements Retriever protocol over FAISS IndexFlatIP + BM25Okapi."""

    def __init__(
        self,
        index: HybridSOPIndex,
        *,
        dense_weight: float = 0.65,
        bm25_weight: float = 0.35,
    ) -> None:
        self.index = index
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self._doc_map: dict[str, list[SOPChunk]] = {}
        for chunk in index.chunks:
            self._doc_map.setdefault(chunk.doc_id, []).append(chunk)
            self._doc_map.setdefault(chunk.section_id, []).append(chunk)

    def get_chunks(self, doc_or_section_id: str) -> list[SOPChunk]:
        """Look up all chunks matching a doc_id or section_id for citation validation."""
        return self._doc_map.get(doc_or_section_id, [])

    def has_id(self, doc_or_section_id: str) -> bool:
        """Return True iff doc_id or section_id exists in the index."""
        return doc_or_section_id in self._doc_map

    @timed(budget_ms=150.0)
    @circuit_breaker(failure_threshold=3, recovery_s=30.0)
    def retrieve(
        self,
        query: str,
        module: str | None = None,
        k: int = 4,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k SOP/8D sections fusing dense cosine + BM25 + module/signature boost."""
        n = len(self.index.chunks)
        if n == 0:
            return []

        q_vec = self.index.embedder.encode([query])
        dense_scores_raw, dense_ids = self.index.faiss_index.search(q_vec, n)
        dense_scores = np.zeros(n, dtype=np.float64)
        for rank_idx, doc_idx in enumerate(dense_ids[0]):
            if doc_idx >= 0:
                dense_scores[int(doc_idx)] = max(0.0, float(dense_scores_raw[0, rank_idx]))

        bm25_raw = np.asarray(self.index.bm25.get_scores(tokenize(query)), dtype=np.float64)
        bm25_max = float(bm25_raw.max()) if n > 0 else 1.0
        bm25_norm = bm25_raw / bm25_max if bm25_max > 1e-8 else bm25_raw

        q_lower = query.lower()
        mod_upper = module.upper() if module else None

        scored: list[tuple[float, SOPChunk]] = []
        for idx, chunk in enumerate(self.index.chunks):
            if mod_upper and chunk.module != mod_upper:
                continue
            sig_boost = 0.2 if any(s.lower() in q_lower for s in chunk.signatures) else 0.0
            score = (
                self.dense_weight * float(dense_scores[idx])
                + self.bm25_weight * float(bm25_norm[idx])
                + sig_boost
            )
            scored.append((score, chunk))

        # Fall back to unfiltered if strict module filter matched nothing
        if not scored and mod_upper:
            for idx, chunk in enumerate(self.index.chunks):
                score = self.dense_weight * float(dense_scores[idx]) + self.bm25_weight * float(
                    bm25_norm[idx]
                )
                scored.append((score, chunk))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            {
                "doc_id": chunk.doc_id,
                "section_id": chunk.section_id,
                "doc_type": chunk.doc_type,
                "module": chunk.module,
                "score": round(float(score), 4),
                "text": chunk.text,
                "signatures": list(chunk.signatures),
                "sensors": list(chunk.sensors),
                "actions": list(chunk.actions),
            }
            for score, chunk in scored[:k]
        ]
