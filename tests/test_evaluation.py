"""The evaluation harness itself must work (checked with test doubles)."""
import dataclasses

from config import get_settings
from evaluation.evaluate import load_questions, run_evaluation
from rag.qa import PolicyAnswer
from tests.conftest import FakeLLM


def test_questions_file_is_well_formed():
    questions = load_questions()
    assert len(questions) >= 10
    assert len({q["id"] for q in questions}) == len(questions)
    assert all("question" in q for q in questions)


def test_retrieval_only_evaluation_on_sample_docs(store):
    settings = dataclasses.replace(get_settings(), min_relevance=0.05)
    results = run_evaluation(store, None, settings, load_questions(), retrieval_only=True)
    by_id = {r["id"]: r for r in results}
    for qid in ("annual-entitlement", "carry-forward", "office-days", "learning-allowance",
                "hr-only-visible-to-admin"):
        assert by_id[qid]["passed"], by_id[qid]
    assert by_id["hr-only-hidden-from-employee"]["passed"]  # restricted document is never retrieved for employees


def test_full_evaluation_checks_citations_and_not_found(store):
    settings = dataclasses.replace(get_settings(), min_relevance=0.05)
    answer = PolicyAnswer(found=True, answer="You get 18 days of annual leave.", used_excerpts=[1, 2, 3, 4])
    questions = [q for q in load_questions() if q["id"] == "annual-entitlement"]
    results = run_evaluation(store, FakeLLM({"PolicyAnswer": answer}), settings, questions)
    assert results[0]["passed"] and "answer cites expected source" in results[0]["checks"]

    unanswerable = FakeLLM({"PolicyAnswer": PolicyAnswer(found=False, answer="", used_excerpts=[])})
    q = [{"id": "x", "question": "stock option vesting schedule", "expect_not_found": True}]
    assert run_evaluation(store, unanswerable, settings, q)[0]["passed"]
