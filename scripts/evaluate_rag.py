from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

try:
    from hybrid_retrieval import HybridRegulationRetriever
except ImportError:
    from scripts.hybrid_retrieval import HybridRegulationRetriever


def load_eval_questions(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def relevant_hit(hit: dict[str, Any], expected: dict[str, Any]) -> bool:
    metadata = hit.get("metadata", {})
    if expected.get("parent_ids") and hit.get("parent_id") in expected["parent_ids"]:
        return True
    if expected.get("chunk_ids") and hit.get("chunk_id") in expected["chunk_ids"]:
        return True

    constraints = {
        "sections": metadata.get("section_code"),
        "articles": metadata.get("article_number"),
        "sub_articles": metadata.get("sub_article_number"),
    }
    supplied = [(field, value) for field, value in constraints.items() if expected.get(field)]
    if not supplied:
        return False
    return all(value in expected[field] for field, value in supplied)


def score_retrieval(hits: list[dict[str, Any]], expected: dict[str, Any], k: int) -> dict[str, float]:
    top_hits = hits[:k]
    relevance = [1 if relevant_hit(hit, expected) else 0 for hit in top_hits]
    relevant_total = max(1, int(expected.get("relevant_count") or len(expected.get("parent_ids") or []) or len(expected.get("sub_articles") or []) or 1))
    first_relevant_rank = next((idx + 1 for idx, rel in enumerate(relevance) if rel), None)
    return {
        f"hit_rate@{k}": 1.0 if any(relevance) else 0.0,
        f"precision@{k}": sum(relevance) / k,
        f"recall@{k}": min(sum(relevance) / relevant_total, 1.0),
        f"mrr@{k}": 1.0 / first_relevant_rank if first_relevant_rank else 0.0,
    }


def evaluate_retrieval(
    questions: list[dict[str, Any]],
    retriever: HybridRegulationRetriever,
    k_values: list[int],
    retrieval_mode: str,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    rows: list[dict[str, Any]] = []
    for item in questions:
        result = retriever.retrieve(
            item["question"],
            retrieval_mode=retrieval_mode,
            section_filter=item.get("section_filter", "All"),
            route_sections=item.get("section_filter", "All") == "All",
            rrf_top_k=max(k_values),
            rerank_top_k=max(k_values),
            final_top_k=max(k_values),
            use_mmr=False,
        )
        hits = result["fused_child_hits"]
        row = {"id": item.get("id"), "question": item["question"], "retrieval_mode": retrieval_mode}
        for k in k_values:
            row.update(score_retrieval(hits, item.get("expected", {}), k))
        rows.append(row)

    summary: dict[str, float] = {}
    for key in rows[0].keys() if rows else []:
        if "@" in key:
            summary[key] = mean(float(row[key]) for row in rows)
    return rows, summary


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FIA regulation retrieval against manually labeled questions.")
    parser.add_argument("--questions", type=Path, default=Path("eval/questions_template.jsonl"))
    parser.add_argument("--index-dir", type=Path, default=Path("output/rag_index"))
    parser.add_argument("--output", type=Path, default=Path("output/eval/retrieval_metrics.json"))
    parser.add_argument("--retrieval-mode", default="hybrid", choices=["bm25", "dense", "hybrid"])
    parser.add_argument("--k", default="5,8,10")
    args = parser.parse_args()

    questions = load_eval_questions(args.questions)
    k_values = [int(value.strip()) for value in args.k.split(",") if value.strip()]
    retriever = HybridRegulationRetriever(args.index_dir)
    rows, summary = evaluate_retrieval(questions, retriever, k_values, args.retrieval_mode)
    write_json(args.output, {"summary": summary, "rows": rows})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
