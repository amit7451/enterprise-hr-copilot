"""Document ingestion: extract text -> chunk -> embed -> store in ChromaDB."""
from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from database.constants import ACCESS_ALL, ACCESS_LEVELS
from rag.vector_store import Chunk, PolicyVectorStore
from utils.logging_config import get_logger, log_event
from utils.security import detect_prompt_injection

logger = get_logger("ingestion")

ALLOWED_EXTENSIONS = {".pdf", ".txt"}
MIN_CHUNK_CHARS = 20


class IngestionError(ValueError):
    """User-facing problem while ingesting a document."""


@dataclass
class IngestResult:
    source: str
    pages: int
    chunks_indexed: int
    chunks_skipped: int  # dropped because they looked like prompt-injection


def safe_filename(name: str) -> str:
    base = Path(name or "").name
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip(" .")
    if not base:
        raise IngestionError("Invalid file name.")
    return base[:100]


def extract_pdf_pages(data: bytes) -> list[tuple[int, str]]:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise IngestionError("Encrypted PDFs are not supported.")
        pages = [(i, (page.extract_text() or "").strip()) for i, page in enumerate(reader.pages, 1)]
    except (PdfReadError, ValueError, OSError) as exc:
        raise IngestionError("The PDF could not be read - is the file corrupted?") from exc
    pages = [(n, t) for n, t in pages if t]
    if not pages:
        raise IngestionError("No extractable text found (scanned PDFs need OCR, which is not supported).")
    return pages


def extract_txt_pages(data: bytes) -> list[tuple[int, str]]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    text = text.strip()
    if not text:
        raise IngestionError("The text file is empty.")
    return [(0, text)]  # page 0 = "no page numbers"


def split_pages(pages: list[tuple[int, str]], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Chunk] = []
    index = 0
    for page_number, text in pages:
        text = re.sub(r"\n{3,}", "\n\n", text)
        for piece in splitter.split_text(text):
            piece = piece.strip()
            if len(piece) >= MIN_CHUNK_CHARS:
                chunks.append(Chunk(text=piece, page=page_number, index=index))
                index += 1
    return chunks


def ingest_document(
    store: PolicyVectorStore,
    filename: str,
    data: bytes,
    access_level: str = ACCESS_ALL,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    max_bytes: int = 10 * 1024 * 1024,
) -> IngestResult:
    source = safe_filename(filename)
    extension = Path(source).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise IngestionError("Only PDF and TXT files are supported.")
    if access_level not in ACCESS_LEVELS:
        raise IngestionError("Invalid access level.")
    if not data:
        raise IngestionError("The file is empty.")
    if len(data) > max_bytes:
        raise IngestionError(f"The file is larger than {max_bytes // (1024 * 1024)} MB.")

    pages = extract_pdf_pages(data) if extension == ".pdf" else extract_txt_pages(data)
    chunks = split_pages(pages, chunk_size, chunk_overlap)

    # Documents are untrusted: never index text that tries to instruct the model.
    clean = [c for c in chunks if not detect_prompt_injection(c.text)]
    skipped = len(chunks) - len(clean)
    if skipped:
        log_event(logger, "ingest_chunks_skipped", source=source, skipped=skipped)
    if not clean:
        raise IngestionError("No usable text could be extracted from this document.")

    indexed = store.add_document(source, clean, access_level)
    log_event(logger, "document_ingested", source=source, pages=len(pages), chunks=indexed, access=access_level)
    return IngestResult(source=source, pages=len(pages), chunks_indexed=indexed, chunks_skipped=skipped)


def ingest_sample_documents(store: PolicyVectorStore, sample_dir: Path, **kwargs) -> list[IngestResult]:
    """Ingest the bundled sample policies (access levels come from manifest.json)."""
    manifest_path = sample_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    results = []
    for path in sorted(sample_dir.iterdir()):
        if path.suffix.lower() in ALLOWED_EXTENSIONS:
            results.append(
                ingest_document(store, path.name, path.read_bytes(), manifest.get(path.name, ACCESS_ALL), **kwargs)
            )
    return results


def ingest_missing_sample_documents(store: PolicyVectorStore, sample_dir: Path, **kwargs) -> list[IngestResult]:
    """Ingest only bundled sample policies that are not yet indexed in ``store``."""
    existing = {d["source"] for d in store.list_documents()}
    manifest_path = sample_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    results = []
    for path in sorted(sample_dir.iterdir()):
        if path.suffix.lower() in ALLOWED_EXTENSIONS and safe_filename(path.name) not in existing:
            results.append(
                ingest_document(store, path.name, path.read_bytes(), manifest.get(path.name, ACCESS_ALL), **kwargs)
            )
    return results
