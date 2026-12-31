from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

try:
    from openai import OpenAI
except ImportError:  # Streamlit can show a friendlier message if the package is missing.
    OpenAI = None

try:
    from hybrid_retrieval import HybridRegulationRetriever
except ImportError:
    from scripts.hybrid_retrieval import HybridRegulationRetriever


ANSWER_INSTRUCTIONS = """You answer questions about the 2026 FIA Formula 1 Regulations.

Use only the retrieved context supplied by the application.
Do not use outside knowledge.
If the answer is not present in the context, say: "The answer was not found in the provided regulations."
When answering, cite the relevant context ids inline, for example [C1] or [C2].
Prefer concise, regulation-style answers.
Mention section, article, page number, and source file when available.
Do not invent article numbers, page numbers, definitions, or penalties.
"""


load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=True)


def openai_client() -> Any:
    if OpenAI is None:
        raise RuntimeError("The openai package is not installed. Run: pip install -r requirements.txt")

    base_url = os.getenv("OPENAI_BASE_URL")
    api_key = clean_api_key(os.getenv("OPENAI_API_KEY"))
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Add it to the project .env file.")

    if base_url:
        return OpenAI(api_key=api_key, base_url=base_url)
    return OpenAI(api_key=api_key)


def clean_api_key(api_key: str | None) -> str | None:
    if not api_key:
        return api_key
    api_key = api_key.strip().strip('"').strip("'")
    if api_key.startswith("OPENAI_API_KEY="):
        api_key = api_key.split("=", 1)[1].strip()
    if api_key.lower().startswith("bearer "):
        api_key = api_key[7:].strip()
    return api_key


def citation_label(metadata: dict[str, Any]) -> str:
    section = metadata.get("section_code") or "?"
    article = metadata.get("article_number") or "?"
    sub_article = metadata.get("sub_article_number")
    pages = metadata.get("page_numbers") or metadata.get("page_number")
    if isinstance(pages, list):
        page_text = ", ".join(str(page) for page in pages)
    else:
        page_text = str(pages) if pages is not None else "?"
    source = metadata.get("source_file") or "unknown source"

    article_text = article if not sub_article else f"{article} / {sub_article}"
    return f"Section {section}, Article {article_text}, page(s) {page_text}, {source}"


def format_context(parent_context: list[dict[str, Any]], max_chars: int = 22000) -> str:
    blocks: list[str] = []
    used = 0
    for idx, parent in enumerate(parent_context, start=1):
        metadata = parent.get("metadata", {})
        citation = citation_label(metadata)
        text = parent.get("text", "").strip()
        block = f"[C{idx}] {citation}\n{text}"
        if used + len(block) > max_chars:
            remaining = max_chars - used
            if remaining > 1000:
                blocks.append(block[:remaining].rstrip())
            break
        blocks.append(block)
        used += len(block)
    return "\n\n---\n\n".join(blocks)


def build_answer_prompt(question: str, parent_context: list[dict[str, Any]]) -> str:
    context = format_context(parent_context)
    return f"""Question:
{question}

Retrieved context:
{context}

Answer using only the retrieved context. Include citations such as [C1]."""


def extract_response_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if output_text:
        return output_text.strip()

    parts: list[str] = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            text = getattr(content, "text", None)
            if text:
                parts.append(text)
    return "\n".join(parts).strip()


def extract_chat_completion_text(response: Any) -> str:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return ""
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    return content.strip() if content else ""


def api_mode() -> str:
    return os.getenv("OPENAI_API_MODE", "responses").strip().lower()


def generate_answer(
    question: str,
    parent_context: list[dict[str, Any]],
    model: str | None = None,
    temperature: float = 0.0,
) -> dict[str, Any]:
    if not parent_context:
        return {
            "answer": "The answer was not found in the provided regulations.",
            "model": model,
            "context": "",
        }
    if OpenAI is None:
        raise RuntimeError("The openai package is not installed. Run: pip install -r requirements.txt")

    client = openai_client()
    selected_model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    prompt = build_answer_prompt(question, parent_context)
    if api_mode() == "chat":
        response = client.chat.completions.create(
            model=selected_model,
            messages=[
                {"role": "system", "content": ANSWER_INSTRUCTIONS},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
        )
        answer = extract_chat_completion_text(response)
    else:
        response = client.responses.create(
            model=selected_model,
            instructions=ANSWER_INSTRUCTIONS,
            input=prompt,
            temperature=temperature,
        )
        answer = extract_response_text(response)
    return {
        "answer": answer,
        "model": selected_model,
        "context": format_context(parent_context),
    }


def rewrite_query_with_openai(query: str, model: str | None = None) -> str:
    if OpenAI is None:
        return query
    client = openai_client()
    selected_model = model or os.getenv("OPENAI_QUERY_MODEL", os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    instructions = (
        "Rewrite the query for retrieving FIA Formula 1 regulation text. "
        "Preserve intent exactly. Do not answer the query. Return only the rewritten query."
    )
    if api_mode() == "chat":
        response = client.chat.completions.create(
            model=selected_model,
            messages=[
                {"role": "system", "content": instructions},
                {"role": "user", "content": query},
            ],
            temperature=0,
        )
        rewritten = extract_chat_completion_text(response).strip().strip('"')
    else:
        response = client.responses.create(
            model=selected_model,
            instructions=instructions,
            input=query,
            temperature=0,
        )
        rewritten = extract_response_text(response).strip().strip('"')
    return rewritten or query


def answer_question(
    question: str,
    index_dir: Path = Path("output/rag_index"),
    section_filter: str = "All",
    retrieval_mode: str = "Hybrid",
    final_top_k: int = 6,
    show_debug: bool = False,
    use_query_rewrite: bool = False,
    answer_model: str | None = None,
    reranker_model: str = "BAAI/bge-reranker-base",
) -> dict[str, Any]:
    mode = retrieval_mode.lower()
    use_reranker = mode == "hybrid + reranker"
    rewrite_fn = rewrite_query_with_openai if use_query_rewrite else None
    retriever = HybridRegulationRetriever(
        index_dir,
        rewrite_fn=rewrite_fn,
        reranker_model=reranker_model if use_reranker else None,
    )
    retrieval = retriever.retrieve(
        question,
        retrieval_mode=mode,
        section_filter=section_filter,
        route_sections=section_filter == "All",
        use_query_rewrite=use_query_rewrite,
        use_reranker=use_reranker,
        final_top_k=final_top_k,
    )
    generation = generate_answer(question, retrieval["parent_context"], model=answer_model)
    result = {**retrieval, **generation}
    if not show_debug:
        result.pop("context", None)
    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Retrieve context and generate a grounded GPT answer.")
    parser.add_argument("question")
    parser.add_argument("--index-dir", type=Path, default=Path("output/rag_index"))
    parser.add_argument("--section-filter", default="All")
    parser.add_argument("--retrieval-mode", default="Hybrid", choices=["BM25", "Dense", "Hybrid", "Hybrid + Reranker"])
    parser.add_argument("--final-top-k", type=int, default=6)
    parser.add_argument("--model", default=None)
    parser.add_argument("--show-debug", action="store_true")
    parser.add_argument("--rewrite", action="store_true")
    args = parser.parse_args()

    result = answer_question(
        args.question,
        index_dir=args.index_dir,
        section_filter=args.section_filter,
        retrieval_mode=args.retrieval_mode,
        final_top_k=args.final_top_k,
        answer_model=args.model,
        show_debug=args.show_debug,
        use_query_rewrite=args.rewrite,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
