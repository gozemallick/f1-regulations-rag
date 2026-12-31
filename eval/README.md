# Evaluation Setup

Create 50 to 70 manually labeled questions in `eval/questions.jsonl`. Start from `questions_template.jsonl`, then expand to roughly:

- Section A: 8 to 10 questions
- Section B: 12 to 15 questions
- Section C: 12 to 15 questions
- Section D: 8 to 10 questions
- Section E: 6 to 8 questions
- Section F: 6 to 8 questions

Each row should include:

```json
{
  "id": "B-001",
  "section_filter": "B",
  "question": "When is an F1 car deemed to be in parc ferme?",
  "expected": {
    "sections": ["B"],
    "articles": ["B3"],
    "sub_articles": ["B3.5"],
    "parent_ids": [],
    "chunk_ids": [],
    "relevant_count": 1
  },
  "reference_answer": "Short human-written answer if available.",
  "answer_eval": {
    "faithfulness": null,
    "answer_relevance": null,
    "citation_correctness": null,
    "context_relevance": null
  }
}
```

Retrieval metrics:

- Hit Rate@k: at least one relevant result in top k.
- Precision@k: fraction of top k results that are relevant.
- Recall@k: fraction of known relevant items recovered.
- MRR@k: reciprocal rank of the first relevant result.

Run:

```powershell
python scripts/evaluate_rag.py --questions eval/questions.jsonl --retrieval-mode hybrid --k 5,8,10
```

Answer-quality metrics should be judged on a 1 to 5 scale:

- Faithfulness: answer is fully supported by retrieved context.
- Answer relevance: answer directly addresses the question.
- Citation correctness: cited section/article/page/source actually support the answer.
- Context relevance: retrieved context is appropriate for the question.

After manually filling `answer_eval`, summarize:

```powershell
python scripts/evaluate_answers.py --judged eval/questions.jsonl
```
