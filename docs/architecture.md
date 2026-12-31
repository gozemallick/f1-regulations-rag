# Architecture: A Structure-Aware Hybrid RAG System for Question Answering over 2026 FIA Formula 1 Regulations

![Architecture diagram](architecture.svg)

Rendered files: [`architecture.svg`](architecture.svg), [`architecture.png`](architecture.png), and editable Mermaid source [`architecture.mmd`](architecture.mmd).

```mermaid
flowchart TB
    %% Professional layered architecture diagram for the FIA 2026 F1 Regulations RAG system.

    subgraph L1["1. Dataset Layer"]
        A1["Section A PDF<br/>General Regulatory Provisions"]
        A2["Section B PDF<br/>Sporting Regulations"]
        A3["Section C PDF<br/>Technical Regulations"]
        A4["Section D PDF<br/>Financial Regulations for F1 Teams"]
        A5["Section E PDF<br/>Financial Regulations for Power Unit Manufacturers"]
        A6["Section F PDF<br/>Operational Regulations"]
        A7[/"PDF Metadata<br/>section, section title, issue,<br/>source date, source file, source path"/]
    end

    subgraph L2["2. Document Ingestion Pipeline"]
        B1["PDF Loading<br/>PyMuPDF / pymupdf4llm"]
        B2["PDF-to-Markdown<br/>Layout-aware extraction"]
        B3["Table Extraction<br/>Markdown table preservation"]
        B4["Text Cleaning<br/>OCR/image noise removal<br/>whitespace normalization"]
        B5["Header/Footer Removal<br/>repeated line detection<br/>page number removal"]
        B6["Article Metadata Extraction<br/>section, article, article title,<br/>sub-article, page number"]
        B7[/"Clean Markdown Files<br/>output/processed/*.clean.md"/]
        B8[/"Page JSONL Store<br/>output/fia_2026_regulations_pages.jsonl"/]
    end

    subgraph L3["3. Chunking and Indexing Pipeline"]
        C1["Structure-Aware Chunking<br/>article/sub-article/page hierarchy"]
        C2["Parent-Child Chunking<br/>parent = regulation context block<br/>child = retrieval unit"]
        C3[/"Document Store<br/>parent_store.json"/]
        C4[/"Metadata Store<br/>child_chunks.jsonl<br/>faiss_mapping.json<br/>manifest.json"/]
        C5["BGE-small Embeddings<br/>BAAI/bge-small-en-v1.5"]
        C6["Embedding Normalization<br/>unit vectors for cosine search"]
        C7[/"FAISS Vector Index<br/>IndexFlatIP<br/>faiss.index"/]
        C8[/"BM25 Lexical Index<br/>rank_bm25<br/>bm25.pkl"/]
    end

    subgraph L4["4. Retrieval Pipeline"]
        D1(["User Query"])
        D2["Query Normalization"]
        D3["Optional LLM Query Rewriting<br/>OpenAI GPT API"]
        D4["Section Routing / Section Filter<br/>A, B, C, D, E, F, or All"]
        D5["BM25 Retrieval<br/>keyword and regulation-number matching"]
        D6["FAISS Dense Retrieval<br/>semantic BGE query embedding"]
        D7["Reciprocal Rank Fusion<br/>hybrid sparse + dense ranking"]
        D8["Deduplication<br/>unique child and parent ids"]
        D9["Optional Reranking<br/>BAAI/bge-reranker-base"]
        D10["Optional MMR<br/>diverse context for broad queries"]
        D11[/"Final Top-k Parent Context<br/>default k = 6"/]
    end

    subgraph L5["5. LLM Answer Generation Pipeline"]
        E1["Grounded Prompt Construction<br/>question + [C1]...[Ck] contexts"]
        E2["Hallucination Control<br/>use only retrieved context<br/>no unsupported article/page claims"]
        E3["OpenAI GPT API<br/>configured answer model"]
        E4["Answer Generation<br/>regulation-style response"]
        E5["Citation Generation<br/>inline [C1] citations<br/>section, article, pages, source file"]
    end

    subgraph L6["6. Streamlit User Interface"]
        F1["Question Input"]
        F2["Section Filter"]
        F3["Retrieval Mode Selector<br/>BM25, Dense, Hybrid,<br/>Hybrid + Reranker"]
        F4["Answer Display"]
        F5["Citations"]
        F6["Retrieved Chunk Viewer"]
        F7["Debug View<br/>scores, ranks, routed sections,<br/>fused child hits"]
    end

    subgraph L7["7. Evaluation Layer"]
        G1["Retrieval Evaluation"]
        G2["Hit Rate@k"]
        G3["Precision@k"]
        G4["Recall@k"]
        G5["MRR"]
        G6["Answer Evaluation"]
        G7["Faithfulness"]
        G8["Answer Relevance"]
        G9["Citation Correctness"]
        G10["Context Relevance"]
        G11[/"Evaluation Outputs<br/>output/eval/retrieval_metrics.json<br/>output/eval/answer_metrics.json"/]
    end

    A1 --> B1
    A2 --> B1
    A3 --> B1
    A4 --> B1
    A5 --> B1
    A6 --> B1
    A7 --> B6

    B1 --> B2 --> B3 --> B4 --> B5 --> B6
    B6 --> B7
    B6 --> B8

    B8 --> C1 --> C2
    C2 --> C3
    C2 --> C4
    C2 --> C5 --> C6 --> C7
    C2 --> C8

    D1 --> D2 --> D3 --> D4
    D4 --> D5
    D4 --> D6
    C8 -. loaded by .-> D5
    C7 -. loaded by .-> D6
    C3 -. parent expansion .-> D11
    C4 -. chunk metadata .-> D8
    D5 --> D7
    D6 --> D7
    D7 --> D8 --> D9 --> D10 --> D11

    D11 --> E1 --> E2 --> E3 --> E4 --> E5

    F1 --> D1
    F2 --> D4
    F3 --> D5
    F3 --> D6
    E4 --> F4
    E5 --> F5
    D11 --> F6
    D7 --> F7

    D7 --> G1
    G1 --> G2
    G1 --> G3
    G1 --> G4
    G1 --> G5
    E4 --> G6
    E5 --> G6
    D11 --> G6
    G6 --> G7
    G6 --> G8
    G6 --> G9
    G6 --> G10
    G2 --> G11
    G3 --> G11
    G4 --> G11
    G5 --> G11
    G7 --> G11
    G8 --> G11
    G9 --> G11
    G10 --> G11

    classDef data fill:#eef6ff,stroke:#2b6cb0,stroke-width:1px,color:#102a43;
    classDef process fill:#f7fff1,stroke:#2f855a,stroke-width:1px,color:#123524;
    classDef index fill:#fff8e6,stroke:#b7791f,stroke-width:1px,color:#3d2c00;
    classDef retrieval fill:#f5f0ff,stroke:#6b46c1,stroke-width:1px,color:#24124d;
    classDef llm fill:#fff1f2,stroke:#c53030,stroke-width:1px,color:#4a1010;
    classDef ui fill:#edfdfd,stroke:#0f766e,stroke-width:1px,color:#073b3a;
    classDef eval fill:#f8fafc,stroke:#475569,stroke-width:1px,color:#1e293b;

    class A1,A2,A3,A4,A5,A6,A7 data;
    class B1,B2,B3,B4,B5,B6,B7,B8 process;
    class C1,C2,C3,C4,C5,C6,C7,C8 index;
    class D1,D2,D3,D4,D5,D6,D7,D8,D9,D10,D11 retrieval;
    class E1,E2,E3,E4,E5 llm;
    class F1,F2,F3,F4,F5,F6,F7 ui;
    class G1,G2,G3,G4,G5,G6,G7,G8,G9,G10,G11 eval;
```

## Step-by-Step Architecture Explanation

### 1. Dataset Layer

The system uses a fixed corpus of six FIA 2026 Formula 1 regulation PDFs. Each PDF represents one regulation section: Section A for General Regulatory Provisions, Section B for Sporting Regulations, Section C for Technical Regulations, Section D for Financial Regulations for F1 Teams, Section E for Financial Regulations for Power Unit Manufacturers, and Section F for Operational Regulations.

Each document is treated as a regulated source with explicit metadata. The metadata includes the section code, section title, issue number, source date, source filename, and source path. This metadata is carried through the entire pipeline so that retrieved answers can cite the correct regulation section, article, page, and PDF source.

### 2. Document Ingestion Pipeline

The ingestion pipeline converts the six PDFs into clean, metadata-rich text records. The project uses PyMuPDF and `pymupdf4llm` to load PDF pages and convert them into Markdown while preserving layout and table structure where possible.

After extraction, the text is cleaned. The cleaner removes image omission markers, picture OCR boilerplate, repeated page headers and footers, copyright/footer lines, standalone page numbers, and excess whitespace. This improves retrieval quality because recurring boilerplate does not pollute the lexical or dense indexes.

The ingestion step also detects regulation hierarchy. It extracts article headings, article titles, sub-article numbers, page numbers, section information, issue information, and source file information. The outputs are clean Markdown files in `output/processed/*.clean.md` and a page-level JSONL store at `output/fia_2026_regulations_pages.jsonl`.

### 3. Chunking and Indexing Pipeline

The chunking layer is structure-aware. Instead of splitting text only by character count, it groups regulation content by section, article, sub-article, and page context. This is important for legal and regulatory documents because the meaning of a clause often depends on its article hierarchy.

The system uses parent-child chunking. Parent documents are larger article or sub-article context blocks used for final answer grounding. Child chunks are smaller retrieval units optimized for search. Each child chunk inherits metadata from its parent, including section, article, sub-article, page numbers, issue, and source file.

Two indexes are built over the child chunks. Dense retrieval uses `BAAI/bge-small-en-v1.5` embeddings. The vectors are normalized and stored in a FAISS `IndexFlatIP` index, so inner product search behaves like cosine similarity. Lexical retrieval uses BM25 through `rank_bm25`, which helps capture exact regulation numbers, section names, and domain-specific phrases.

The indexing outputs are stored in `output/rag_index`: `parent_store.json`, `child_chunks.jsonl`, `faiss.index`, `faiss_mapping.json`, `bm25.pkl`, and `manifest.json`.

### 4. Retrieval Pipeline

When a user asks a question, the query is normalized and can optionally be rewritten by an OpenAI GPT model to improve retrieval phrasing while preserving the original intent. The system can also route the query to likely regulation sections using section hints, or it can obey an explicit section filter selected by the user.

Retrieval then runs through BM25 and/or FAISS depending on the selected mode. BM25 retrieves chunks with strong keyword overlap, while FAISS retrieves semantically similar chunks using the BGE query embedding. In hybrid mode, Reciprocal Rank Fusion combines the sparse and dense rankings into one fused list.

The system deduplicates retrieved chunks and parent ids, can optionally apply a cross-encoder reranker, and can optionally apply Maximal Marginal Relevance for broad queries that benefit from diverse context. The final output of retrieval is a top-k set of parent context blocks, typically six, which are passed to the answer generation pipeline.

### 5. LLM Answer Generation Pipeline

The answer generation pipeline constructs a grounded prompt containing the user question and the retrieved parent contexts labeled as `[C1]`, `[C2]`, and so on. The system instructions require the model to answer only from the provided context, avoid outside knowledge, avoid invented article or page references, and say that the answer was not found when the retrieved context does not contain the answer.

The OpenAI GPT API generates the final answer. The response is expected to include inline citations such as `[C1]` or `[C2]`. Citation labels are derived from stored metadata and include section, article, sub-article when available, page numbers, and source file.

### 6. Streamlit User Interface

The Streamlit application provides the user-facing QA interface. It includes a question input box, a section filter for Sections A to F or All, a retrieval mode selector for BM25, Dense, Hybrid, and Hybrid + Reranker, and a slider for the number of final parent chunks.

The UI displays the generated answer, citations, retrieval summary, routed sections, retrieved parent chunks, source files, page numbers, scores, ranks, and fused child hits. This makes the system usable both as a regulation QA tool and as a debugging environment for retrieval experiments.

### 7. Evaluation Layer

The evaluation layer measures both retrieval quality and answer quality. Retrieval evaluation uses manually labeled questions and computes Hit Rate@k, Precision@k, Recall@k, and MRR. These metrics show whether the retriever is finding the correct regulation sections, articles, sub-articles, chunks, or parent documents.

Answer evaluation summarizes manual quality judgments for faithfulness, answer relevance, citation correctness, and context relevance. These dimensions check whether the generated answer is grounded in the retrieved context, addresses the question, cites the right sources, and uses relevant retrieved material. Evaluation results are written to `output/eval/retrieval_metrics.json` and `output/eval/answer_metrics.json`.
