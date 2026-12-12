"""Small evaluation script for the RAG pipeline.   Usage:

    python -m evaluation.evaluate                   # retrieval + generated answers (needs GOOGLE_API_KEY)
    python -m evaluation.evaluate --retrieval-only  # retrieval checks only (no Gemini calls)

For every sample question it checks that
  1. the expected source document is retrieved (and HR-only documents are not leaked to employees),
  2. the generated answer cites that source and contains the expected key fact,
  3. questions that the documents cannot answer are reported as "not found" (no invented policy).
This is a smoke-level check, not a benchmark: it needs the real embedding model and (unless
--retrieval-only) real Gemini calls.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from config import get_settings
from rag import qa
from rag.vector_store import PolicyVectorStore

QUESTIONS_FILE = Path(__file__).with_name("questions.json")


def load_questions(path: Path = QUESTIONS_FILE) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_question(item: dict, store: PolicyVectorStore, llm, settings, retrieval_only: bool) -> dict:
    chunks = store.search(item["question"], role=item.get("role", "employee"), k=settings.top_k,
                          min_relevance=settings.min_relevance)
    retrieved = {c["source"] for c in chunks}
    checks: dict[str, bool] = {}

    if item.get("expect_sources"):
        checks["retrieved expected source"] = all(s in retrieved for s in item["expect_sources"])
    if item.get("forbid_sources"):
        checks["no restricted source leaked"] = not (retrieved & set(item["forbid_sources"]))

    answer_text = ""
    if not retrieval_only:
        result = qa.answer_policy_question(llm, item["question"], chunks, [], settings.company_name)
        answer_text = result["answer"]
        cited = {s["source"] for s in result["sources"]}
        if item.get("expect_sources"):
            checks["answer cites expected source"] = result["found"] and all(s in cited for s in item["expect_sources"])
        for keyword in item.get("expect_keywords", []):
            checks[f"answer mentions '{keyword}'"] = keyword in answer_text
        if item.get("expect_not_found"):
            checks["answer says not found"] = not result["found"]
    elif item.get("expect_not_found") and not item.get("forbid_sources"):
        checks["nothing relevant retrieved"] = not chunks

    return {
        "id": item["id"], "checks": checks, "passed": all(checks.values()),
        "retrieved": sorted(retrieved), "answer": answer_text,
    }


def run_evaluation(store, llm, settings, questions: list[dict], retrieval_only: bool = False) -> list[dict]:
    return [evaluate_question(q, store, llm, settings, retrieval_only) for q in questions]


def print_report(results: list[dict]) -> None:
    for r in results:
        print(f"[{'PASS' if r['passed'] else 'FAIL'}] {r['id']}  retrieved={r['retrieved']}")
        for name, ok in r["checks"].items():
            print(f"        {'ok ' if ok else 'BAD'} {name}")
    passed = sum(r["passed"] for r in results)
    print(f"\n{passed}/{len(results)} questions passed")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate HR policy retrieval and answers.")
    parser.add_argument("--retrieval-only", action="store_true", help="skip Gemini calls")
    args = parser.parse_args()

    from rag.embeddings import SentenceTransformerEmbedder
    from rag.ingestion import ingest_sample_documents

    settings = get_settings()
    store = PolicyVectorStore(settings.chroma_dir, SentenceTransformerEmbedder(settings.embedding_model))
    if store.is_empty():
        print("Indexing sample documents first...")
        ingest_sample_documents(store, settings.sample_docs_dir, chunk_size=settings.chunk_size,
                                chunk_overlap=settings.chunk_overlap)

    llm = None
    if not args.retrieval_only:
        from agent.llm import build_llm
        llm = build_llm(settings)

    results = run_evaluation(store, llm, settings, load_questions(), args.retrieval_only)
    print_report(results)
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
