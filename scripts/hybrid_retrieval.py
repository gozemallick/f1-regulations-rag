from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sentence_transformers import SentenceTransformer

try:
    from build_rag_indexes import load_rag_indexes, tokenize_for_bm25
except ImportError:
    from scripts.build_rag_indexes import load_rag_indexes, tokenize_for_bm25


SECTION_HINTS = {
    "A": {
        "general", "principle", "governance", "definitions", "eligibility", "championship", "regulatory",
        "preamble", "interpretation",
    },
    "B": {
        "sporting", "competition", "race", "sprint", "qualifying", "practice", "stewards", "driver",
        "pit", "parc ferme", "safety car", "tyre", "grid", "start", "penalty", "incident",
    },
    "C": {
        "technical", "car", "chassis", "bodywork", "aerodynamic", "power unit", "fuel", "mass",
        "weight", "engine", "battery", "ers", "brake", "wheel", "floor", "wing",
    },
    "D": {
        "financial", "team", "cost cap", "excluded cost", "relevant cost", "reporting", "audit",
        "breach", "f1 team",
    },
    "E": {
        "power unit manufacturer", "pu manufacturer", "financial regulation", "manufacturer", "power unit",
        "cost cap", "audit", "reporting",
    },
    "F": {
        "operational", "factory", "wind tunnel", "cfd", "testing", "aerodynamic testing", "restricted",
        "operation", "facility",
    },
}

BROAD_QUERY_HINTS = {
    "overview", "summarize", "summary", "compare", "differences", "all", "main", "key", "rules",
    "requirements", "explain", "how do", "what are",
}


@dataclass
class RetrievalHit:
    chunk_id: str
    parent_id: str
    text: str
    metadata: dict[str, Any]
    score: float
    source: str
    rank: int


class HybridRegulationRetriever:
    def __init__(
        self,
        index_dir: Path,
        rewrite_fn: Callable[[str], str] | None = None,
        reranker_model: str | None = None,
    ):
        self.bundle = load_rag_indexes(index_dir)
        self.model = SentenceTransformer(self.bundle["manifest"]["model_name"])
        self.rewrite_fn = rewrite_fn
        self.children = self.bundle["child_chunks"]
        self.children_by_id = {chunk["chunk_id"]: chunk for chunk in self.children}
        self.child_id_to_pos = {chunk["chunk_id"]: idx for idx, chunk in enumerate(self.children)}
        self.faiss_id_by_chunk_id = {row["chunk_id"]: row["faiss_id"] for row in self.bundle["faiss_mapping"]}
        self.reranker = None
        if reranker_model:
            from sentence_transformers import CrossEncoder

            self.reranker = CrossEncoder(reranker_model)

    def retrieve(
        self,
        query: str,
        bm25_top_k: int = 25,
        dense_top_k: int = 25,
        rrf_top_k: int = 15,
        rerank_top_k: int = 8,
        final_top_k: int = 6,
        retrieval_mode: str = "hybrid",
        section_filter: str | None = None,
        use_query_rewrite: bool = False,
        route_sections: bool = True,
        use_reranker: bool = False,
        use_mmr: bool | None = None,
    ) -> dict[str, Any]:
        normalized_query = normalize_query(query)
        rewritten_query = self.rewrite_query(normalized_query) if use_query_rewrite else normalized_query
        routed_sections = normalize_section_filter(section_filter)
        if not routed_sections and route_sections:
            routed_sections = route_query_to_sections(rewritten_query)

        mode = retrieval_mode.lower().replace("_", " ").strip()
        bm25_hits = self.search_bm25(rewritten_query, bm25_top_k, routed_sections) if mode in {"bm25", "hybrid", "hybrid + reranker"} else []
        dense_hits = self.search_dense(rewritten_query, dense_top_k, routed_sections) if mode in {"dense", "hybrid", "hybrid + reranker"} else []

        if mode == "bm25":
            fused_hits = bm25_hits[:rrf_top_k]
        elif mode == "dense":
            fused_hits = dense_hits[:rrf_top_k]
        else:
            fused_hits = reciprocal_rank_fusion([bm25_hits, dense_hits], top_k=rrf_top_k)

        if use_reranker and self.reranker:
            fused_hits = self.rerank(rewritten_query, fused_hits, top_k=rerank_top_k)
        else:
            fused_hits = fused_hits[:rerank_top_k]

        should_mmr = is_broad_query(rewritten_query) if use_mmr is None else use_mmr
        if should_mmr:
            fused_hits = self.apply_mmr(fused_hits, top_k=final_top_k)

        parents = self.expand_to_parent_context(fused_hits, final_top_k)
        return {
            "query": query,
            "normalized_query": normalized_query,
            "retrieval_query": rewritten_query,
            "retrieval_mode": retrieval_mode,
            "routed_sections": routed_sections,
            "bm25_hits": [hit_to_dict(hit) for hit in bm25_hits],
            "dense_hits": [hit_to_dict(hit) for hit in dense_hits],
            "fused_child_hits": [hit_to_dict(hit) for hit in fused_hits],
            "parent_context": parents,
        }

    def rewrite_query(self, query: str) -> str:
        if not self.rewrite_fn:
            return query
        rewritten = normalize_query(self.rewrite_fn(query))
        return rewritten or query

    def search_bm25(self, query: str, top_k: int, sections: list[str]) -> list[RetrievalHit]:
        scores = self.bundle["bm25"].get_scores(tokenize_for_bm25(query))
        ranked = np.argsort(scores)[::-1]
        hits: list[RetrievalHit] = []
        for pos in ranked:
            chunk_id = self.bundle["bm25_chunk_ids"][int(pos)]
            chunk = self.children_by_id[chunk_id]
            if sections and chunk["metadata"].get("section_code") not in sections:
                continue
            if scores[pos] <= 0:
                continue
            hits.append(make_hit(chunk, float(scores[pos]), "bm25", len(hits) + 1))
            if len(hits) >= top_k:
                break
        return hits

    def search_dense(self, query: str, top_k: int, sections: list[str]) -> list[RetrievalHit]:
        query_vector = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        search_k = min(max(top_k * 5, top_k), len(self.children)) if sections else top_k
        scores, ids = self.bundle["faiss_index"].search(query_vector, search_k)

        hits: list[RetrievalHit] = []
        for score, faiss_id in zip(scores[0], ids[0]):
            if faiss_id < 0:
                continue
            mapping = self.bundle["faiss_mapping"][int(faiss_id)]
            chunk = self.children_by_id[mapping["chunk_id"]]
            if sections and chunk["metadata"].get("section_code") not in sections:
                continue
            hits.append(make_hit(chunk, float(score), "dense", len(hits) + 1))
            if len(hits) >= top_k:
                break
        return hits

    def rerank(self, query: str, hits: list[RetrievalHit], top_k: int) -> list[RetrievalHit]:
        if not hits:
            return []
        pairs = [(query, hit.text) for hit in hits]
        scores = self.reranker.predict(pairs)
        reranked: list[RetrievalHit] = []
        for rank, idx in enumerate(np.argsort(scores)[::-1][:top_k], start=1):
            hit = hits[int(idx)]
            reranked.append(RetrievalHit(hit.chunk_id, hit.parent_id, hit.text, hit.metadata, float(scores[int(idx)]), "rerank", rank))
        return reranked

    def apply_mmr(self, hits: list[RetrievalHit], top_k: int, lambda_mult: float = 0.65) -> list[RetrievalHit]:
        if len(hits) <= top_k:
            return hits

        vectors = []
        for hit in hits:
            faiss_id = self.faiss_id_by_chunk_id[hit.chunk_id]
            vectors.append(self.bundle["faiss_index"].reconstruct(int(faiss_id)))
        matrix = np.asarray(vectors, dtype="float32")
        scores = np.asarray([hit.score for hit in hits], dtype="float32")
        scores = min_max_normalize(scores)

        selected: list[int] = []
        remaining = set(range(len(hits)))
        while remaining and len(selected) < top_k:
            if not selected:
                chosen = int(max(remaining, key=lambda i: scores[i]))
            else:
                def mmr_score(i: int) -> float:
                    diversity_penalty = max(float(np.dot(matrix[i], matrix[j])) for j in selected)
                    return lambda_mult * float(scores[i]) - (1 - lambda_mult) * diversity_penalty

                chosen = int(max(remaining, key=mmr_score))
            selected.append(chosen)
            remaining.remove(chosen)

        return [
            RetrievalHit(hits[idx].chunk_id, hits[idx].parent_id, hits[idx].text, hits[idx].metadata, hits[idx].score, f"{hits[idx].source}+mmr", rank)
            for rank, idx in enumerate(selected, start=1)
        ]

    def expand_to_parent_context(self, hits: list[RetrievalHit], final_top_k: int) -> list[dict[str, Any]]:
        seen: set[str] = set()
        parents: list[dict[str, Any]] = []
        for hit in hits:
            if hit.parent_id in seen:
                continue
            seen.add(hit.parent_id)
            parent = self.bundle["parent_store"][hit.parent_id]
            parents.append(
                {
                    "parent_id": hit.parent_id,
                    "best_child_id": hit.chunk_id,
                    "score": hit.score,
                    "text": parent["text"],
                    "metadata": parent["metadata"],
                }
            )
            if len(parents) >= final_top_k:
                break
        return parents


def normalize_query(query: str) -> str:
    query = re.sub(r"\s+", " ", query)
    return query.strip()


def route_query_to_sections(query: str) -> list[str]:
    lowered = query.lower()
    explicit = sorted(set(re.findall(r"\bsection\s+([a-f])\b", lowered, flags=re.I)))
    if explicit:
        return [section.upper() for section in explicit]

    sporting_permission_terms = (
        ("driver" in lowered or "competitor" in lowered or "team" in lowered)
        and any(term in lowered for term in ["without permission", "without approval", "permission", "approval"])
        and any(term in lowered for term in ["change", "replace", "component", "components", "part", "parts"])
    )
    if sporting_permission_terms:
        return ["B"]

    scores: dict[str, int] = {}
    for section, hints in SECTION_HINTS.items():
        score = sum(1 for hint in hints if hint in lowered)
        if score:
            scores[section] = score

    if not scores:
        return []
    best = max(scores.values())
    return [section for section, score in sorted(scores.items()) if score >= max(1, best - 1)]


def normalize_section_filter(section_filter: str | None) -> list[str]:
    if not section_filter or section_filter.lower() == "all":
        return []
    sections = re.findall(r"[A-F]", section_filter.upper())
    return sorted(set(sections))


def is_broad_query(query: str) -> bool:
    lowered = query.lower()
    return len(tokenize_for_bm25(query)) <= 8 or any(hint in lowered for hint in BROAD_QUERY_HINTS)


def make_hit(chunk: dict[str, Any], score: float, source: str, rank: int) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk["chunk_id"],
        parent_id=chunk["parent_id"],
        text=chunk["text"],
        metadata=chunk["metadata"],
        score=score,
        source=source,
        rank=rank,
    )


def reciprocal_rank_fusion(result_lists: list[list[RetrievalHit]], top_k: int, rrf_k: int = 60) -> list[RetrievalHit]:
    fused_scores: dict[str, float] = {}
    best_hit: dict[str, RetrievalHit] = {}

    for hits in result_lists:
        for rank, hit in enumerate(hits, start=1):
            fused_scores[hit.chunk_id] = fused_scores.get(hit.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            if hit.chunk_id not in best_hit or hit.score > best_hit[hit.chunk_id].score:
                best_hit[hit.chunk_id] = hit

    ordered = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
    return [
        RetrievalHit(
            chunk_id=chunk_id,
            parent_id=best_hit[chunk_id].parent_id,
            text=best_hit[chunk_id].text,
            metadata=best_hit[chunk_id].metadata,
            score=float(score),
            source="rrf",
            rank=rank,
        )
        for rank, (chunk_id, score) in enumerate(ordered, start=1)
    ]


def min_max_normalize(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    low = float(values.min())
    high = float(values.max())
    if math.isclose(low, high):
        return np.ones_like(values)
    return (values - low) / (high - low)


def hit_to_dict(hit: RetrievalHit) -> dict[str, Any]:
    return {
        "chunk_id": hit.chunk_id,
        "parent_id": hit.parent_id,
        "score": hit.score,
        "source": hit.source,
        "rank": hit.rank,
        "metadata": hit.metadata,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Hybrid BM25 + FAISS retrieval over FIA 2026 regulation chunks.")
    parser.add_argument("query")
    parser.add_argument("--index-dir", type=Path, default=Path("output/rag_index"))
    parser.add_argument("--bm25-top-k", type=int, default=25)
    parser.add_argument("--dense-top-k", type=int, default=25)
    parser.add_argument("--rrf-top-k", type=int, default=15)
    parser.add_argument("--rerank-top-k", type=int, default=8)
    parser.add_argument("--final-top-k", type=int, default=6)
    parser.add_argument("--reranker-model", default=None, help="Example: BAAI/bge-reranker-base")
    parser.add_argument("--retrieval-mode", default="hybrid", choices=["bm25", "dense", "hybrid", "hybrid + reranker"])
    parser.add_argument("--section-filter", default=None, help="A, B, C, D, E, F, or All")
    parser.add_argument("--use-reranker", action="store_true")
    parser.add_argument("--no-section-routing", action="store_true")
    parser.add_argument("--no-mmr", action="store_true")
    args = parser.parse_args()

    wants_reranker = args.use_reranker or args.retrieval_mode == "hybrid + reranker"
    retriever = HybridRegulationRetriever(args.index_dir, reranker_model=args.reranker_model if wants_reranker else None)
    result = retriever.retrieve(
        args.query,
        bm25_top_k=args.bm25_top_k,
        dense_top_k=args.dense_top_k,
        rrf_top_k=args.rrf_top_k,
        rerank_top_k=args.rerank_top_k,
        final_top_k=args.final_top_k,
        retrieval_mode=args.retrieval_mode,
        section_filter=args.section_filter,
        route_sections=not args.no_section_routing,
        use_reranker=wants_reranker,
        use_mmr=False if args.no_mmr else None,
    )
    print(json.dumps(result["parent_context"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
