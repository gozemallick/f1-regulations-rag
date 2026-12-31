# Formula 1 Regulations Research Assistant

Search the 2026 FIA Formula 1 regulations and inspect the articles behind each answer. For example, ask when parc fermé conditions begin, filter to Section B, and compare the passages returned by keyword and semantic search.

The Streamlit app combines BM25 keyword search with FAISS vector retrieval using BGE embeddings. Reciprocal rank fusion merges the results. The assistant retrieves short passages and gives the language model their parent articles so that surrounding conditions stay visible.

![Ingestion, retrieval and answer generation](docs/architecture.png)

## Retrieval results

The [saved evaluation](eval/retrieval_metrics.json) covers six starter questions, one per section. Hybrid search retrieved a relevant passage among the first five results for five of the six questions. Mean reciprocal rank at five was 0.70. The parc fermé question missed the top five. These figures describe retrieval on a small sample. Answer quality requires separate human review.

## Prepare the documents

Create a `dataset/` directory and add the six 2026 FIA Formula 1 regulation PDFs for sections A through F. Keep the section, issue and date in each filename. The PDFs and generated indexes are excluded from this repository. The original run processed 536 pages into 985 parent documents and 1,364 child passages.

The snapshot used these filenames.

- `FIA 2026 F1 Regulations - Section B [Sporting] - Iss 06 - 2026-04-28.pdf`
- `FIA 2026 F1 Regulations - Section C [Technical] - Iss 17 - 2026-04-28.pdf`
- `FIA 2026 F1 Regulations - Section D [Financial - F1 Teams] - Iss 06 - 2026-04-28.pdf`
- `FIA 2026 F1 Regulations - Section E [Financial - PU Manufacturers] - Iss 04 - 2026-04-28.pdf`
- `FIA 2026 F1 Regulations - Section F [Operational] - Iss 07 - 2026-04-28.pdf`
- `fia_2026_f1_regulations_-_section_a_general_provisions_-_iss_02_-_2026-02-27.pdf`

Use Python 3.11 in a virtual environment. Follow the commands below in order. Retrieval works without an LLM API key once the embedding model has been downloaded.

## Architecture

A detailed architecture diagram and step-by-step explanation are available in [`docs/architecture.md`](docs/architecture.md). The diagram covers the full dataset, ingestion, chunking/indexing, hybrid retrieval, GPT answer generation, Streamlit UI, and evaluation flow.

## Loader Choice

Use `pymupdf4llm` as the primary loader. It is built on PyMuPDF, preserves reading order well for regulation-style PDFs, emits Markdown, and keeps tables as Markdown tables when possible. Plain `PyPDFLoader` is simpler but loses too much structure. `pdfplumber`, Camelot, or Tabula are useful table specialists, but they add a second extraction path and are best reserved for pages where table fidelity is proven poor. Docling is powerful, but heavier than needed for this fixed six-PDF corpus.

## Run

```powershell
pip install -r requirements.txt
python scripts/ingest_fia_regulations.py --input-dir dataset --output-dir output/processed --jsonl output/fia_2026_regulations_pages.jsonl
```

## Outputs

- `output/fia_2026_regulations_pages.jsonl`: one JSON object per page with `text` and `metadata`.
- `output/processed/*.clean.md`: readable cleaned Markdown with page metadata comments.

Metadata includes `section`, `section_title`, `issue`, `source_date`, `source_file`, `page_number`, `article`, `article_title`, and `sub_article`.

The cleaner removes repeated header/footer lines, standalone page numbers, image omission markers, and picture OCR boilerplate while preserving article headings, sub-article numbers, and Markdown tables.

## Phase 2: Chunking and Indexing

The Phase 2 builder creates structure-aware parent-child chunks:

- Parent documents: article/sub-article sized context blocks for final LLM grounding.
- Child chunks: smaller retrieval units with inherited regulatory metadata.
- FAISS: dense vector store only, using normalized BGE-small embeddings and `IndexFlatIP`.
- BM25: lexical index over the same child chunks.

With normalized embeddings, FAISS inner product is cosine similarity. In retrieval, embed the query with the same BGE model, normalize it, search FAISS for child ids, then expand selected hits to parent documents through `parent_store.json`.

```powershell
pip install -r requirements.txt
python scripts/build_rag_indexes.py --input-jsonl output/fia_2026_regulations_pages.jsonl --output-dir output/rag_index
```

Phase 2 outputs:

- `output/rag_index/parent_store.json`
- `output/rag_index/child_chunks.jsonl`
- `output/rag_index/faiss.index`
- `output/rag_index/faiss_mapping.json`
- `output/rag_index/bm25.pkl`
- `output/rag_index/manifest.json`

Indexes can be reloaded from Python:

```python
from pathlib import Path
from scripts.build_rag_indexes import DenseFaissRetriever, load_rag_indexes

bundle = load_rag_indexes(Path("output/rag_index"))
faiss_index = bundle["faiss_index"]
parent_store = bundle["parent_store"]

retriever = DenseFaissRetriever(Path("output/rag_index"))
child_hits = retriever.search_children("What are the parc ferme rules?", top_k=8)
parent_context = retriever.expand_to_parents(child_hits)
```

## Phase 3: Hybrid Retrieval and Ranking

Phase 3 loads the Phase 2 artifacts and runs:

1. Query normalization, with an optional external rewrite hook.
2. Section routing to likely regulation sections `A` to `F`.
3. BM25 lexical retrieval over child chunks, default `top_k=25`.
4. FAISS dense retrieval over normalized BGE-small vectors, default `top_k=25`.
5. Reciprocal Rank Fusion, default `top_k=15`.
6. Optional `BAAI/bge-reranker-base` reranking, default `top_k=8`.
7. MMR for broad queries.
8. Parent expansion, default final `top_k=6`.

```powershell
python scripts/hybrid_retrieval.py "What are the parc ferme rules?" --index-dir output/rag_index
```

Optional reranking:

```powershell
python scripts/hybrid_retrieval.py "What are the parc ferme rules?" --use-reranker --reranker-model BAAI/bge-reranker-base
```

Programmatic use:

```python
from pathlib import Path
from scripts.hybrid_retrieval import HybridRegulationRetriever

retriever = HybridRegulationRetriever(Path("output/rag_index"))
result = retriever.retrieve("What are the parc ferme rules?")

for parent in result["parent_context"]:
    print(parent["metadata"], parent["text"][:500])
```

## Phase 4: GPT Answering, Streamlit, and Evaluation

Phase 4 adds grounded answer generation with OpenAI GPT. The answer prompt instructs the model to use only retrieved context, cite context ids, and say that the answer was not found when the retrieved regulations do not contain the answer.

For OpenAI, copy `.env.example` to `.env` in the project root and fill in your key. Leave the base URL unset for the default OpenAI endpoint. For another OpenAI-compatible provider, use that provider’s own key, model name, base URL and supported API mode. Keep credentials out of version control. Answer generation sends the question and retrieved context to the selected provider.

CLI answer generation:

```powershell
python scripts/answer_generation.py "What are the parc ferme rules?" --section-filter B --retrieval-mode Hybrid
```

Streamlit UI:

```powershell
streamlit run streamlit_app.py
```

The UI lets you choose:

- Section filter: `A`, `B`, `C`, `D`, `E`, `F`, or `All`
- Retrieval mode: `BM25`, `Dense`, `Hybrid`, or `Hybrid + Reranker`
- Final parent chunk count
- Optional GPT query rewrite
- Retrieved chunks, citations, scores, and ranks

Evaluation files:

- `eval/questions_template.jsonl`: starter labels for manual eval creation
- `eval/README.md`: recommended 50 to 70 question design
- `scripts/evaluate_rag.py`: retrieval metrics
- `scripts/evaluate_answers.py`: manual answer-quality summary

Retrieval evaluation:

```powershell
python scripts/evaluate_rag.py --questions eval/questions_template.jsonl --retrieval-mode hybrid --k 5,8,10
```

Answer evaluation uses manual 1 to 5 labels for faithfulness, answer relevance, citation correctness, and context relevance:

```powershell
python scripts/evaluate_answers.py --judged eval/questions_template.jsonl
```
