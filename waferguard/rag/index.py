"""FAISS IndexFlatIP + BM25 index builder with deterministic offline dense fallback."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np
import numpy.typing as npt
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import HashingVectorizer

from waferguard.rag.chunker import SOPChunk, build_default_sop_corpus, chunk_fab_manuals

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Tokenize technical SOP text preserving sensor names like RF_FWD_PWR_W."""
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


class TextEmbedder(Protocol):
    """Protocol for L2-normalised dense text embedders."""

    dim: int

    def encode(self, texts: list[str]) -> npt.NDArray[np.float32]:
        """Encode texts into L2-normalised float32 matrix [N, dim]."""
        ...


class HashingDenseEmbedder:
    """Fast deterministic L2-normalised char/word n-gram embedder (no external model download)."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self._vec = HashingVectorizer(
            n_features=dim,
            analyzer="word",
            token_pattern=r"[a-zA-Z0-9_]+",
            ngram_range=(1, 2),
            alternate_sign=False,
            norm="l2",
        )

    def encode(self, texts: list[str]) -> npt.NDArray[np.float32]:
        mat = self._vec.transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        return np.asarray(mat / norms, dtype=np.float32)


class HybridSOPIndex:
    """Persisted FAISS IndexFlatIP + BM25Okapi + chunk metadata store."""

    def __init__(
        self,
        chunks: list[SOPChunk],
        faiss_index: faiss.Index,
        bm25: BM25Okapi,
        embedder: TextEmbedder,
    ) -> None:
        self.chunks = chunks
        self.faiss_index = faiss_index
        self.bm25 = bm25
        self.embedder = embedder

    @classmethod
    def build(
        cls,
        chunks: list[SOPChunk],
        embedder: TextEmbedder | None = None,
    ) -> HybridSOPIndex:
        """Build L2-normalised FAISS IndexFlatIP and BM25Okapi from SOPChunks."""
        emb = embedder or HashingDenseEmbedder()
        texts = [
            " ".join(
                [
                    c.doc_id,
                    c.module,
                    c.title,
                    " ".join(c.signatures),
                    " ".join(c.sensors),
                    c.text,
                ]
            )
            for c in chunks
        ]
        vecs = emb.encode(texts)
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)

        tokenized = [tokenize(t) for t in texts]
        bm25 = BM25Okapi(tokenized)
        return cls(chunks=chunks, faiss_index=index, bm25=bm25, embedder=emb)

    def save(self, index_dir: Path) -> Path:
        """Persist FAISS index and chunk metadata to disk."""
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.faiss_index, str(index_dir / "sop.faiss"))
        with (index_dir / "chunks.json").open("w", encoding="utf-8") as fh:
            json.dump([asdict(c) for c in self.chunks], fh, indent=2)
        return index_dir

    @classmethod
    def load(
        cls,
        index_dir: Path,
        embedder: TextEmbedder | None = None,
    ) -> HybridSOPIndex:
        """Load persisted FAISS index and rebuild BM25 from stored chunks."""
        faiss_index = faiss.read_index(str(index_dir / "sop.faiss"))
        with (index_dir / "chunks.json").open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        chunks = [
            SOPChunk(
                chunk_id=r["chunk_id"],
                doc_id=r["doc_id"],
                doc_type=r["doc_type"],
                module=r["module"],
                title=r["title"],
                section_id=r["section_id"],
                text=r["text"],
                signatures=tuple(r["signatures"]),
                sensors=tuple(r["sensors"]),
                actions=tuple(r["actions"]),
                related_8d=tuple(r["related_8d"]),
            )
            for r in raw
        ]
        texts = [
            " ".join(
                [
                    c.doc_id,
                    c.module,
                    c.title,
                    " ".join(c.signatures),
                    " ".join(c.sensors),
                    c.text,
                ]
            )
            for c in chunks
        ]
        bm25 = BM25Okapi([tokenize(t) for t in texts])
        return cls(
            chunks=chunks,
            faiss_index=faiss_index,
            bm25=bm25,
            embedder=embedder or HashingDenseEmbedder(dim=faiss_index.d),
        )


def build_and_save_sop_index(manuals_path: Path, index_dir: Path) -> HybridSOPIndex:
    """Build and save SOP/8D index; seeds starter corpus if manuals_path is absent."""
    if not manuals_path.exists():
        build_default_sop_corpus(manuals_path)
    chunks = chunk_fab_manuals(manuals_path)
    idx = HybridSOPIndex.build(chunks)
    idx.save(index_dir)
    return idx


if __name__ == "__main__":
    from waferguard.config import Settings

    settings = Settings()
    manuals = settings.resolve_path(settings.sop_dir) / "fab_8d_manuals.json"
    out_dir = settings.resolve_path(settings.artifacts_dir) / "index"
    built = build_and_save_sop_index(manuals, out_dir)
    print({"indexed_chunks": len(built.chunks), "index_dir": str(out_dir)})
