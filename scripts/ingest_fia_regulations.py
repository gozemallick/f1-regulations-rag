from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fitz
import pymupdf4llm


SECTION_RE = re.compile(r"section[_\s-]+([a-f])(?:\s*\[([^\]]+)\]|[_\s-]+(.+?))?(?:[_\s-]+iss|$)", re.I)
ISSUE_RE = re.compile(r"\biss(?:ue)?[_\s-]*(\d+)\b", re.I)
DATE_RE = re.compile(r"\b(20\d{2})[-_](\d{2})[-_](\d{2})\b")
ARTICLE_HEADING_RE = re.compile(r"^\s*(?:#{1,6}\s*)?\**ARTICLE\s+([A-F]\d+[A-Z]?)\s*:?\s*(.*?)\**\s*$", re.I)
SUBARTICLE_RE = re.compile(r"^\s*(?:[-*]\s*)?\**(([A-F]\d+(?:\.\d+)+[a-z]?)|(?:\d+(?:\.\d+)+))\**(?:\s+|$)(.*)", re.I)
IMAGE_NOISE_RE = re.compile(r"^\s*(?:\*\*)?(?:==>\s*)?(?:picture|image)\b.*(?:omitted|<==).*$", re.I)
PICTURE_TEXT_RE = re.compile(r"^\s*(?:\*\*)?-{2,}\s*(?:Start|End) of picture text\s*-{2,}(?:\*\*)?(?:<br>)?\s*$", re.I)
PAGE_NUM_RE = re.compile(r"^\s*(?:page\s*)?\d{1,4}\s*(?:/\s*\d{1,4})?\s*$", re.I)
LOGO_OCR_RE = re.compile(r"^\s*(?:[A-F]\s+0|0\s+[A-F])\s*$", re.I)
COPYRIGHT_RE = re.compile(r"(formula 1:|f[ée]d[ée]ration|automobile|copyright|©|Š2026)", re.I)
DATE_FOOTER_RE = re.compile(r"^\s*\d{1,2}\s+[A-Za-z]+\s+20\d{2}\s+(?:[A-F]?\d+\s+)?Issue\s+\d+\s*$", re.I)
SPLIT_FOOTER_RE = re.compile(r"^\s*(?:[A-F]\d+\s+)?Issue\s+\d+\s*$", re.I)


SECTION_TITLES = {
    "A": "General Regulatory Provisions",
    "B": "Sporting Regulations",
    "C": "Technical Regulations",
    "D": "Financial Regulations for F1 Teams",
    "E": "Financial Regulations for Power Unit Manufacturers",
    "F": "Operational Regulations",
}


@dataclass
class PageRecord:
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def parse_pdf_metadata(path: Path) -> dict[str, Any]:
    stem = path.stem.replace("_", " ")
    section_match = SECTION_RE.search(stem)
    issue_match = ISSUE_RE.search(stem)
    date_match = DATE_RE.search(stem)

    section_code = section_match.group(1).upper() if section_match else None
    section_title = SECTION_TITLES.get(section_code or "")
    if section_match and not section_title:
        section_title = (section_match.group(2) or section_match.group(3) or "").strip(" -")

    issue = f"Iss {int(issue_match.group(1)):02d}" if issue_match else None
    source_date = "-".join(date_match.groups()) if date_match else None

    return {
        "section": section_code,
        "section_title": section_title,
        "issue": issue,
        "source_date": source_date,
        "source_file": path.name,
        "source_path": str(path),
    }


def normalize_line(line: str) -> str:
    line = re.sub(r"<br\s*/?>", " ", line, flags=re.I)
    line = re.sub(r"\s+", " ", line)
    return line.strip()


def line_signature(line: str) -> str:
    line = normalize_line(line).lower()
    line = re.sub(r"\d{1,2}/\d{1,2}/\d{2,4}", "<date>", line)
    line = re.sub(r"\b20\d{2}[-/]\d{2}[-/]\d{2}\b", "<date>", line)
    line = re.sub(r"\biss(?:ue)?\s*\d+\b", "iss <n>", line)
    line = re.sub(r"\bpage\s+\d+(?:\s*/\s*\d+)?\b", "page <n>", line)
    line = re.sub(r"\b\d{1,4}\s*/\s*\d{1,4}\b", "<page>", line)
    return line.strip("*_ ")


def extract_raw_page_lines(path: Path) -> list[list[str]]:
    pages: list[list[str]] = []
    with fitz.open(path) as doc:
        for page in doc:
            blocks = page.get_text("blocks", sort=True)
            lines: list[str] = []
            for block in blocks:
                text = block[4]
                for line in text.splitlines():
                    clean = normalize_line(line)
                    if clean:
                        lines.append(clean)
            pages.append(lines)
    return pages


def repeated_headers_footers(path: Path, band_size: int = 5, min_ratio: float = 0.35) -> set[str]:
    pages = extract_raw_page_lines(path)
    if len(pages) < 4:
        return set()

    candidates: Counter[str] = Counter()
    for lines in pages:
        band = lines[:band_size] + lines[-band_size:]
        candidates.update({line_signature(line) for line in band if len(line_signature(line)) > 4})

    threshold = max(3, int(len(pages) * min_ratio))
    return {sig for sig, count in candidates.items() if count >= threshold}


def clean_markdown(text: str, repeated: set[str]) -> str:
    cleaned: list[str] = []
    in_picture_text = False
    for raw_line in text.splitlines():
        line = normalize_line(raw_line)
        line = re.sub(r"^>\s*", "", line).strip()
        if not line:
            if cleaned and cleaned[-1] != "":
                cleaned.append("")
            continue

        if re.fullmatch(r"\d{1,2}", line) and cleaned and re.search(r"\bIssue\s+\d+\s*$", cleaned[-1], re.I):
            cleaned.pop()
            continue
        if PICTURE_TEXT_RE.match(line):
            in_picture_text = "Start" in line
            continue
        if in_picture_text:
            continue
        if IMAGE_NOISE_RE.match(line) or PAGE_NUM_RE.match(line) or LOGO_OCR_RE.match(line):
            continue
        if COPYRIGHT_RE.search(line) or DATE_FOOTER_RE.match(line) or SPLIT_FOOTER_RE.match(line):
            continue
        if line_signature(line) in repeated:
            continue

        line = re.sub(r"^\*\*(.*?)\*\*$", r"\1", line).strip()
        line = re.sub(r"\s+([,.;:])", r"\1", line)
        cleaned.append(line)

    text = "\n".join(cleaned)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(path: Path) -> list[str]:
    chunks = pymupdf4llm.to_markdown(str(path), page_chunks=True)
    return [chunk.get("text", "") for chunk in chunks]


def detect_hierarchy(
    text: str,
    section: str | None,
    current: dict[str, str | None],
) -> tuple[dict[str, str | None], list[str], list[str]]:
    articles_on_page: list[str] = []
    sub_articles_on_page: list[str] = []
    for line in text.splitlines():
        article = ARTICLE_HEADING_RE.match(line)
        if article:
            current["article"] = article.group(1).upper()
            current["article_title"] = article.group(2).strip(" *") or None
            current["sub_article"] = None
            articles_on_page.append(current["article"] or "")
            continue

        subarticle = SUBARTICLE_RE.match(line)
        if subarticle:
            number = subarticle.group(1).upper()
            if section and not number.startswith(section):
                number = f"{section}{number}"
            current["sub_article"] = number
            sub_articles_on_page.append(number)
    return current, articles_on_page, sub_articles_on_page


def ingest_pdf(path: Path) -> list[PageRecord]:
    base_meta = parse_pdf_metadata(path)
    repeated = repeated_headers_footers(path)
    raw_pages = extract_pages(path)
    hierarchy: dict[str, str | None] = {"article": None, "article_title": None, "sub_article": None}

    records: list[PageRecord] = []
    for idx, raw_text in enumerate(raw_pages, start=1):
        text = clean_markdown(raw_text, repeated)
        if not text:
            continue
        hierarchy, articles_on_page, sub_articles_on_page = detect_hierarchy(text, base_meta.get("section"), hierarchy.copy())
        metadata = {
            **base_meta,
            "page_number": idx,
            "article": hierarchy.get("article"),
            "article_title": hierarchy.get("article_title"),
            "sub_article": hierarchy.get("sub_article"),
            "articles_on_page": articles_on_page,
            "sub_articles_on_page": sub_articles_on_page,
            "first_sub_article_on_page": sub_articles_on_page[0] if sub_articles_on_page else None,
            "document_part": "contents" if "CONTENTS" in text[:2000].upper() else "body",
        }
        records.append(PageRecord(text=text, metadata=metadata))
    return records


def write_jsonl(records: list[PageRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps({"text": record.text, "metadata": record.metadata}, ensure_ascii=False) + "\n")


def write_markdown(records: list[PageRecord], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[PageRecord]] = {}
    for record in records:
        grouped.setdefault(record.metadata["source_file"], []).append(record)

    for source_file, source_records in grouped.items():
        md_path = output_dir / f"{Path(source_file).stem}.clean.md"
        lines: list[str] = []
        for record in source_records:
            meta = record.metadata
            lines.append(f"<!-- page={meta['page_number']} section={meta.get('section')} article={meta.get('article')} sub_article={meta.get('sub_article')} issue={meta.get('issue')} source={source_file} -->")
            lines.append(record.text)
            lines.append("")
        md_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest FIA 2026 F1 regulation PDFs into clean, metadata-rich text.")
    parser.add_argument("--input-dir", type=Path, default=Path("dataset"), help="Directory containing the six FIA PDF files.")
    parser.add_argument("--output-dir", type=Path, default=Path("output/processed"), help="Directory for clean Markdown files.")
    parser.add_argument("--jsonl", type=Path, default=Path("output/fia_2026_regulations_pages.jsonl"), help="JSONL output path.")
    args = parser.parse_args()

    pdfs = sorted(args.input_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {args.input_dir}")

    all_records: list[PageRecord] = []
    for pdf in pdfs:
        print(f"Ingesting {pdf.name}...")
        all_records.extend(ingest_pdf(pdf))

    write_jsonl(all_records, args.jsonl)
    write_markdown(all_records, args.output_dir)
    print(f"Wrote {len(all_records)} page documents to {args.jsonl}")
    print(f"Wrote clean Markdown files to {args.output_dir}")


if __name__ == "__main__":
    main()
