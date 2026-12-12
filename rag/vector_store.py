"""Persistent ChromaDB store for HR policy chunks.

Embeddings are computed by our own ``Embedder`` and passed to Chroma explicitly,
so Chroma never tries to download a default embedding model.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from database.constants import ACCESS_ALL, ROLE_HR_ADMIN
from rag.embeddings import Embedder

COLLECTION_NAME = "hr_policies"


@dataclass
class Chunk:
    text: str
    page: int  # 1-based page number; 0 when the source has no pages (TXT)
    index: int


class PolicyVectorStore:
    def __init__(self, persist_dir: str | Path, embedder: Embedder):
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(persist_dir), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self._embedder = embedder
        self._collection = self._client.get_or_create_collection(
            COLLECTION_NAME, embedding_function=None, metadata={"hnsw:space": "cosine"}
        )

    # ---------------------------------------------------------------- writing
    @staticmethod
    def _chunk_id(source: str, page: int, index: int) -> str:
        digest = hashlib.sha1(source.encode("utf-8")).hexdigest()[:10]
        return f"{digest}-p{page}-c{index}"

    def add_document(self, source: str, chunks: list[Chunk], access_level: str) -> int:
        """Index a document. An existing document with the same name is replaced."""
        self.delete_document(source)
        if not chunks:
            return 0
        embeddings = self._embedder.embed_documents([c.text for c in chunks])
        self._collection.add(
            ids=[self._chunk_id(source, c.page, c.index) for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=embeddings,
            metadatas=[
                {"source": source, "page": c.page, "chunk": c.index, "access_level": access_level}
                for c in chunks
            ],
        )
        return len(chunks)

    def delete_document(self, source: str) -> None:
        self._collection.delete(where={"source": source})

    # ---------------------------------------------------------------- reading
    def is_empty(self) -> bool:
        return self._collection.count() == 0

    def list_documents(self) -> list[dict]:
        data = self._collection.get(include=["metadatas"])
        docs: dict[str, dict] = {}
        for meta in data["metadatas"] or []:
            entry = docs.setdefault(
                meta["source"],
                {"source": meta["source"], "access_level": meta["access_level"], "chunks": 0, "pages": 0},
            )
            entry["chunks"] += 1
            entry["pages"] = max(entry["pages"], int(meta.get("page", 0)))
        return sorted(docs.values(), key=lambda d: d["source"].lower())

    def count_documents(self) -> int:
        return len(self.list_documents())

    def search(self, query: str, role: str, k: int = 4, min_relevance: float = 0.25) -> list[dict]:
        """Semantic search with role-based filtering.

        Employees can only retrieve ``access_level == "all"`` documents; only HR
        Admin may retrieve HR-only documents. Unknown roles get employee access.
        """
        total = self._collection.count()
        if total == 0 or not query.strip():
            return []
        where = None if role == ROLE_HR_ADMIN else {"access_level": ACCESS_ALL}
        result = self._collection.query(
            query_embeddings=[self._embedder.embed_query(query)],
            n_results=min(k, total),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            score = 1.0 - float(distance)  # cosine distance -> similarity
            if score >= min_relevance:
                hits.append(
                    {
                        "text": text,
                        "source": meta["source"],
                        "page": int(meta.get("page", 0)),
                        "score": round(score, 4),
                        "access_level": meta["access_level"],
                    }
                )
        return sorted(hits, key=lambda h: h["score"], reverse=True)
