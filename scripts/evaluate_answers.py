from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any


ANSWER_DIMENSIONS = [
    "faithfulness",
    "answer_relevance",
    "citation_correctness",
    "context_relevance",
]


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def summarize_answer_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scores: dict[str, list[float]] = {dimension: [] for dimension in ANSWER_DIMENSIONS}
    for row in rows:
        answer_eval = row.get("answer_eval", {})
        for dimension in ANSWER_DIMENSIONS:
            value = answer_eval.get(dimension)
            if isinstance(value, (int, float)):
                scores[dimension].append(float(value))

    return {
        dimension: {
            "count": len(values),
            "mean": mean(values) if values else None,
        }
        for dimension, values in scores.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize manually judged answer-quality scores.")
    parser.add_argument("--judged", type=Path, default=Path("eval/questions_template.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("output/eval/answer_metrics.json"))
    args = parser.parse_args()

    rows = load_rows(args.judged)
    summary = summarize_answer_scores(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
