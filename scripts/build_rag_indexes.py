from __future__ import annotations

import argparse
import json
import pickle
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


ARTICLE_HEADING_RE = re.compile(r"^\s*(?:#{1,6}\s*)?\**ARTICLE\s+([A-F]\d+[A-Z]?)\s*:?\s*(.*?)\**\s*$", re.I)
SUBARTICLE_HEADING_RE = re.compile(r"^\s*(?:#{1,6}\s*)?\**([A-F]\d+(?:\.\d+)+[a-z]?)\**(?:\s+|$)(.*)", re.I)
APPENDIX_HEADING_RE = re.compile(r"^\s*(?:#{1,6}\s*)?\**APPENDIX\s+([A-F]\d+)\s*:?\s*(.*?)\**\s*$", re.I)
CLAUSE_RE = re.compile(r"^\s*(?:[-*]\s*)?(?:\*\*)?([a-z]|\d+)\.(?:\*\*)?\s+")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", re.I)


@dataclass
class ParentDocument:
    parent_id: str
    text: str
    metadata: dict[str, Any]


@dataclass
class ChildChunk:
    chunk_id: str
    parent_id: str
    text: str
    metadata: dict[str, Any]


def load_page_documents(path: Path) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                pages.append(json.loads(line))
    return pages


def year_from_metadata(metadata: dict[str, Any]) -> int | None:
    source_date = metadata.get("source_date") or ""
    if re.match(r"20\d{2}", source_date):
        return int(source_date[:4])
    source_file = metadata.get("source_file") or ""
    match = re.search(r"\b(20\d{2})\b", source_file)
    return int(match.group(1)) if match else None


def base_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "section_code": metadata.get("section"),
        "section_name": metadata.get("section_title"),
        "article_number": metadata.get("article"),
        "article_title": metadata.get("article_title"),
        "sub_article_number": metadata.get("sub_article"),
        "page_number": metadata.get("page_number"),
        "issue": metadata.get("issue"),
        "year": year_from_metadata(metadata),
        "source_file": metadata.get("source_file"),
        "source_path": metadata.get("source_path"),
    }


def strip_md_emphasis(text: str) -> str:
    return re.sub(r"[*_`]+", "", text).strip()


def split_page_into_units(page: dict[str, Any]) -> list[dict[str, Any]]:
    text = page["text"]
    meta = page["metadata"]
    units: list[dict[str, Any]] = []
    current_lines: list[str] = []
    current_meta = base_metadata(meta)
    current_title = current_meta.get("article_title")

    def flush() -> None:
        nonlocal current_lines
        body = "\n".join(current_lines).strip()
        if not body:
            current_lines = []
            return
        unit_meta = dict(current_meta)
        unit_meta["title"] = current_title or unit_meta.get("article_title")
        units.append({"text": body, "metadata": unit_meta})
        current_lines = []

    for line in text.splitlines():
        clean = strip_md_emphasis(line)
        article = ARTICLE_HEADING_RE.match(clean)
        appendix = APPENDIX_HEADING_RE.match(clean)
        subarticle = SUBARTICLE_HEADING_RE.match(clean)

        if article or appendix or subarticle:
            flush()
            if article:
                current_meta["article_number"] = article.group(1).upper()
                current_meta["article_title"] = article.group(2).strip() or current_meta.get("article_title")
                current_meta["sub_article_number"] = None
                current_title = current_meta["article_title"]
            elif appendix:
                current_meta["article_number"] = f"APPENDIX {appendix.group(1).upper()}"
                current_meta["article_title"] = appendix.group(2).strip() or None
                current_meta["sub_article_number"] = None
                current_title = current_meta["article_title"]
            else:
                current_meta["sub_article_number"] = subarticle.group(1).upper()
                current_title = subarticle.group(2).strip() or current_title

        current_lines.append(line)

    flush()
    return units


def build_parent_documents(pages: list[dict[str, Any]], max_parent_chars: int = 7000) -> list[ParentDocument]:
    parents: list[ParentDocument] = []
    buffers: dict[tuple[Any, Any, Any], list[dict[str, Any]]] = {}

    for page in pages:
        if page["metadata"].get("document_part") == "contents":
            continue
        for unit in split_page_into_units(page):
            meta = unit["metadata"]
            key = (meta.get("source_file"), meta.get("article_number"), meta.get("sub_article_number"))
            buffers.setdefault(key, []).append(unit)

    for index, (_, units) in enumerate(buffers.items()):
        part = 1
        current_text: list[str] = []
        current_pages: list[int] = []
        current_meta = dict(units[0]["metadata"])

        def flush_parent() -> None:
            nonlocal part, current_text, current_pages
            text = "\n\n".join(current_text).strip()
            if not text:
                return
            parent_id = make_parent_id(current_meta, index, part)
            meta = dict(current_meta)
            meta["page_numbers"] = sorted(set(current_pages))
            meta["parent_part"] = part
            parents.append(ParentDocument(parent_id=parent_id, text=text, metadata=meta))
            part += 1
            current_text = []
            current_pages = []

        for unit in units:
            projected = "\n\n".join(current_text + [unit["text"]])
            if current_text and len(projected) > max_parent_chars:
                flush_parent()
            current_text.append(unit["text"])
            if unit["metadata"].get("page_number") is not None:
                current_pages.append(unit["metadata"]["page_number"])

        flush_parent()

    return parents


def make_parent_id(metadata: dict[str, Any], index: int, part: int) -> str:
    section = metadata.get("section_code") or "X"
    article = metadata.get("article_number") or "NOARTICLE"
    sub = metadata.get("sub_article_number") or "ROOT"
    return f"parent:{section}:{article}:{sub}:{index:04d}:{part:02d}".replace(" ", "_")


def split_blocks(text: str) -> list[str]:
    blocks: list[str] = []
    table: list[str] = []
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph
        if paragraph:
            blocks.append("\n".join(paragraph).strip())
            paragraph = []

    def flush_table() -> None:
        nonlocal table
        if table:
            blocks.append("\n".join(table).strip())
            table = []

    for line in text.splitlines():
        if line.strip().startswith("|") and line.strip().endswith("|"):
            flush_paragraph()
            table.append(line)
        elif not line.strip():
            flush_table()
            flush_paragraph()
        else:
            flush_table()
            paragraph.append(line)

    flush_table()
    flush_paragraph()
    return [block for block in blocks if block]


def token_count(text: str) -> int:
    return len(TOKEN_RE.findall(text))


def make_child_text(metadata: dict[str, Any], body: str) -> str:
    heading_parts = [
        f"Section {metadata.get('section_code')}: {metadata.get('section_name')}",
        metadata.get("article_number"),
        metadata.get("sub_article_number"),
        metadata.get("title") or metadata.get("article_title"),
    ]
    heading = " | ".join(str(part) for part in heading_parts if part)
    return f"{heading}\n\n{body}".strip()


def build_child_chunks(
    parents: list[ParentDocument],
    target_tokens: int = 260,
    max_tokens: int = 380,
    overlap_blocks: int = 1,
) -> list[ChildChunk]:
    children: list[ChildChunk] = []
    for parent in parents:
        blocks = split_blocks(parent.text)
        window: list[str] = []
        child_index = 0

        def flush_child() -> None:
            nonlocal child_index, window
            body = "\n\n".join(window).strip()
            if not body:
                return
            child_index += 1
            metadata = dict(parent.metadata)
            metadata["parent_id"] = parent.parent_id
            metadata["chunk_index"] = child_index
            metadata["token_count"] = token_count(body)
            chunk_id = f"{parent.parent_id}:child:{child_index:03d}"
            children.append(ChildChunk(chunk_id=chunk_id, parent_id=parent.parent_id, text=make_child_text(metadata, body), metadata=metadata))
            window = window[-overlap_blocks:] if overlap_blocks else []

        for block in blocks:
            block_tokens = token_count(block)
            current_tokens = token_count("\n\n".join(window))
            if window and (current_tokens + block_tokens > max_tokens or current_tokens >= target_tokens):
                flush_child()
            window.append(block)
            if block_tokens > max_tokens:
                flush_child()

        flush_child()

    return children


def embed_texts(model_name: str, texts: list[str], batch_size: int) -> np.ndarray:
    model = SentenceTransformer(model_name)
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return np.asarray(vectors, dtype="float32")


def tokenize_for_bm25(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_indexes(args: argparse.Namespace) -> None:
    pages = load_page_documents(args.input_jsonl)
    parents = build_parent_documents(pages, max_parent_chars=args.max_parent_chars)
    children = build_child_chunks(parents, target_tokens=args.child_target_tokens, max_tokens=args.child_max_tokens)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    parent_store = {parent.parent_id: {"text": parent.text, "metadata": parent.metadata} for parent in parents}
    write_json(args.output_dir / "parent_store.json", parent_store)
    write_jsonl(
        args.output_dir / "child_chunks.jsonl",
        [{"chunk_id": child.chunk_id, "parent_id": child.parent_id, "text": child.text, "metadata": child.metadata} for child in children],
    )

    embeddings = embed_texts(args.model_name, [child.text for child in children], args.batch_size)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(args.output_dir / "faiss.index"))

    vector_mapping = [{"faiss_id": idx, "chunk_id": child.chunk_id, "parent_id": child.parent_id} for idx, child in enumerate(children)]
    write_json(args.output_dir / "faiss_mapping.json", vector_mapping)

    tokenized = [tokenize_for_bm25(child.text) for child in children]
    bm25 = BM25Okapi(tokenized)
    with (args.output_dir / "bm25.pkl").open("wb") as fh:
        pickle.dump({"bm25": bm25, "chunk_ids": [child.chunk_id for child in children]}, fh)

    manifest = {
        "model_name": args.model_name,
        "embedding_normalized": True,
        "faiss_index_type": "IndexFlatIP",
        "similarity": "cosine via normalized embeddings + inner product",
        "parent_count": len(parents),
        "child_count": len(children),
        "files": {
            "parent_store": "parent_store.json",
            "child_chunks": "child_chunks.jsonl",
            "faiss_index": "faiss.index",
            "faiss_mapping": "faiss_mapping.json",
            "bm25_index": "bm25.pkl",
        },
    }
    write_json(args.output_dir / "manifest.json", manifest)
    print(f"Wrote {len(parents)} parent documents and {len(children)} child chunks to {args.output_dir}")


def load_rag_indexes(index_dir: Path) -> dict[str, Any]:
    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    parent_store = json.loads((index_dir / manifest["files"]["parent_store"]).read_text(encoding="utf-8"))
    child_chunks = [json.loads(line) for line in (index_dir / manifest["files"]["child_chunks"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    faiss_index = faiss.read_index(str(index_dir / manifest["files"]["faiss_index"]))
    faiss_mapping = json.loads((index_dir / manifest["files"]["faiss_mapping"]).read_text(encoding="utf-8"))
    with (index_dir / manifest["files"]["bm25_index"]).open("rb") as fh:
        bm25_bundle = pickle.load(fh)
    return {
        "manifest": manifest,
        "parent_store": parent_store,
        "child_chunks": child_chunks,
        "faiss_index": faiss_index,
        "faiss_mapping": faiss_mapping,
        "bm25": bm25_bundle["bm25"],
        "bm25_chunk_ids": bm25_bundle["chunk_ids"],
    }


class DenseFaissRetriever:
    """Small retriever wrapper: BGE embeds the query, FAISS stores/searches vectors."""

    def __init__(self, index_dir: Path):
        self.bundle = load_rag_indexes(index_dir)
        self.model = SentenceTransformer(self.bundle["manifest"]["model_name"])
        self.children_by_id = {chunk["chunk_id"]: chunk for chunk in self.bundle["child_chunks"]}

    def search_children(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        query_vector = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        scores, ids = self.bundle["faiss_index"].search(query_vector, top_k)

        hits: list[dict[str, Any]] = []
        for score, faiss_id in zip(scores[0], ids[0]):
            if faiss_id < 0:
                continue
            mapping = self.bundle["faiss_mapping"][int(faiss_id)]
            chunk = self.children_by_id[mapping["chunk_id"]]
            hits.append(
                {
                    "score": float(score),
                    "chunk_id": mapping["chunk_id"],
                    "parent_id": mapping["parent_id"],
                    "text": chunk["text"],
                    "metadata": chunk["metadata"],
                }
            )
        return hits

    def expand_to_parents(self, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        parents: list[dict[str, Any]] = []
        for hit in hits:
            parent_id = hit["parent_id"]
            if parent_id in seen:
                continue
            seen.add(parent_id)
            parent = self.bundle["parent_store"][parent_id]
            parents.append({"parent_id": parent_id, "text": parent["text"], "metadata": parent["metadata"], "best_child_score": hit["score"]})
        return parents


def main() -> None:
    parser = argparse.ArgumentParser(description="Build parent-child chunks plus FAISS and BM25 indexes for FIA regulation RAG.")
    parser.add_argument("--input-jsonl", type=Path, default=Path("output/fia_2026_regulations_pages.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/rag_index"))
    parser.add_argument("--model-name", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-parent-chars", type=int, default=7000)
    parser.add_argument("--child-target-tokens", type=int, default=260)
    parser.add_argument("--child-max-tokens", type=int, default=380)
    args = parser.parse_args()
    build_indexes(args)


if __name__ == "__main__":
    main()
