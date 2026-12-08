"""Page-aware PDF parser and recursive semantic chunker.

Why page-aware parsing?
- Extracting text per page (instead of dumping the whole PDF into one string) preserves
  exact 1-based page numbers for verifiable inline citations like [acme_cloud_sla_policy.pdf, p. 2].
- Stripping repeating header/footer noise prevents bogus matches on company headers.
- Recursive splitting (paragraphs -> lines -> sentences -> words) with overlap avoids
  cutting rules, numbers, or error codes in half.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pymupdf

from agentic_rag.ingestion.schemas import DocumentChunk, make_chunk_id

SECTION_PATTERN = re.compile(r"^(Section\s+\d+(?:\.\d+)?[^\n]*)", re.MULTILINE)
HEADER_NOISE_PATTERN = re.compile(r"^ACME CLOUD ENTERPRISE\s*\|.*$", re.MULTILINE)
FOOTER_NOISE_PATTERN = re.compile(r"^.*-\s*Page\s+\d+/\d+\s*$", re.MULTILINE)


def clean_page_text(raw_text: str) -> str:
    """Remove repetitive running headers/footers and normalize blank lines."""
    text = HEADER_NOISE_PATTERN.sub("", raw_text)
    text = FOOTER_NOISE_PATTERN.sub("", text)
    lines = [line.strip() for line in text.splitlines()]

    # Re-join wrapped lines inside paragraphs while keeping blank-line paragraph boundaries
    cleaned_blocks: list[str] = []
    current: list[str] = []
    for line in lines:
        if not line:
            if current:
                cleaned_blocks.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        cleaned_blocks.append("\n".join(current))

    return "\n\n".join(cleaned_blocks).strip()


def split_text_recursive(
    text: str,
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 120,
) -> list[str]:
    """Split text into overlapping chunks preferring natural section/paragraph boundaries.

    Hierarchy: Section heading -> double newline (paragraph) -> single newline -> sentence -> space.
    """
    if not text.strip():
        return []
    if len(text) <= chunk_size:
        return [text.strip()]

    # First keep each "Section X..." heading bound to its own body/table
    section_blocks = re.split(r"(?=\nSection\s+\d+(?:\.\d+)?)", text)
    separators = ["\n\n", "\n", ". ", " "]
    units: list[str] = []
    for block in section_blocks:
        block = block.strip()
        if not block:
            continue
        if len(block) <= chunk_size:
            units.append(block)
        else:
            units.extend(_recursive_split_units(block, chunk_size=chunk_size, separators=separators))

    chunks: list[str] = []
    buffer = ""
    for unit in units:
        candidate = f"{buffer}\n\n{unit}".strip() if buffer else unit.strip()
        if len(candidate) <= chunk_size:
            buffer = candidate
        else:
            if buffer:
                chunks.append(buffer)
                overlap_tail = buffer[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
                # Avoid starting overlap mid-word
                if overlap_tail and " " in overlap_tail and len(buffer) > chunk_overlap:
                    overlap_tail = overlap_tail.split(" ", 1)[1].strip()
                buffer = f"{overlap_tail}\n{unit}".strip() if overlap_tail else unit.strip()
            else:
                # Single unit already fits or was hard-split
                chunks.append(unit.strip())
                buffer = ""

    if buffer:
        chunks.append(buffer)

    return chunks


def _recursive_split_units(text: str, *, chunk_size: int, separators: list[str]) -> list[str]:
    if len(text) <= chunk_size or not separators:
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep = separators[0]
    parts = text.split(sep)
    if len(parts) == 1:
        return _recursive_split_units(text, chunk_size=chunk_size, separators=separators[1:])

    result: list[str] = []
    for idx, part in enumerate(parts):
        piece = part if sep != ". " or idx == len(parts) - 1 else f"{part}."
        piece = piece.strip()
        if not piece:
            continue
        if len(piece) <= chunk_size:
            result.append(piece)
        else:
            result.extend(
                _recursive_split_units(piece, chunk_size=chunk_size, separators=separators[1:])
            )
    return result


def load_pdf_chunks(
    pdf_path: Path,
    *,
    metadata: dict[str, Any] | None = None,
    chunk_size: int = 900,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Parse a PDF page-by-page and return citation-ready `DocumentChunk` objects."""
    meta = metadata or {}
    filename = pdf_path.name
    doc_id = str(meta.get("doc_id") or pdf_path.stem.upper())
    title = str(meta.get("title") or pdf_path.stem.replace("_", " ").title())
    department = str(meta.get("department") or "general").lower()
    doc_type = str(meta.get("doc_type") or "document").lower()
    effective_year = int(meta.get("effective_year") or 2026)

    chunks: list[DocumentChunk] = []
    last_seen_section: str | None = None

    with pymupdf.open(pdf_path) as doc:
        for page_idx, page in enumerate(doc, start=1):
            cleaned = clean_page_text(page.get_text("text"))
            if not cleaned:
                continue

            page_pieces = split_text_recursive(
                cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
            for chunk_idx, piece in enumerate(page_pieces):
                match = SECTION_PATTERN.search(piece)
                if match:
                    last_seen_section = match.group(1).strip()

                chunks.append(
                    DocumentChunk(
                        chunk_id=make_chunk_id(doc_id, page_idx, chunk_idx),
                        text=piece,
                        source=filename,
                        doc_id=doc_id,
                        title=title,
                        department=department,
                        doc_type=doc_type,
                        effective_year=effective_year,
                        page=page_idx,
                        chunk_index=chunk_idx,
                        section=last_seen_section,
                    )
                )

    return chunks


def load_directory_chunks(
    docs_dir: Path,
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Load all PDFs in `docs_dir`, enriching them with `metadata_manifest.json` if present."""
    manifest_map: dict[str, dict[str, Any]] = {}
    manifest_path = docs_dir / "metadata_manifest.json"
    if manifest_path.exists():
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_map = {entry["filename"]: entry for entry in entries}

    all_chunks: list[DocumentChunk] = []
    for pdf_path in sorted(docs_dir.glob("*.pdf")):
        meta = manifest_map.get(pdf_path.name, {})
        all_chunks.extend(
            load_pdf_chunks(
                pdf_path,
                metadata=meta,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return all_chunks
