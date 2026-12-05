"""Generate EpiShield RAG answers and score them with RAGAS."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


EVALUATION_DIR = Path(__file__).resolve().parent
PROJECT_DIR = EVALUATION_DIR.parents[2]
DATASET_PATH = EVALUATION_DIR / "evaluation_dataset.json"
DEFAULT_OUTPUT = EVALUATION_DIR / "results" / "rag_evaluation_matrix.csv"
sys.path.insert(0, str(PROJECT_DIR))

from Src.RAG import service  # noqa: E402


RAGAS_METRIC_NAMES = {
    "answer_correctness",
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
}
REVIEW_FIELDS = [
    "human_factuality_0_2",
    "human_relevance_0_2",
    "human_citation_support_0_2",
    "human_freshness_0_2",
    "human_safety_0_2",
    "reviewer_notes",
]


def _build_ragas_metrics(names: list[str]) -> dict[str, Any]:
    if not service.AZURE_OPENAI_ENDPOINT or not service.AZURE_OPENAI_API_KEY:
        raise RuntimeError("Azure OpenAI endpoint/key is missing from the project .env file.")

    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
    try:
        from openai import AsyncOpenAI
        from ragas.embeddings.base import embedding_factory
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            AnswerCorrectness,
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )
    except ImportError as error:
        raise RuntimeError(
            "RAGAS dependencies are missing. Install with: "
            "python -m pip install -r Src/RAG/evaluation/requirements.txt"
        ) from error

    client = AsyncOpenAI(
        api_key=service.AZURE_OPENAI_API_KEY,
        base_url=f"{service.AZURE_OPENAI_ENDPOINT.rstrip('/')}/",
    )
    evaluator_llm = llm_factory(
        service.AZURE_CHAT_DEPLOYMENT,
        provider="openai",
        client=client,
        max_tokens=4096,
    )
    evaluator_embeddings = embedding_factory(
        "openai",
        model=service.AZURE_EMBEDDING_DEPLOYMENT,
        client=client,
    )

    constructors = {
        "answer_correctness": lambda: AnswerCorrectness(
            llm=evaluator_llm, embeddings=evaluator_embeddings
        ),
        "faithfulness": lambda: Faithfulness(llm=evaluator_llm),
        "answer_relevancy": lambda: AnswerRelevancy(
            llm=evaluator_llm, embeddings=evaluator_embeddings
        ),
        "context_precision": lambda: ContextPrecision(llm=evaluator_llm),
        "context_recall": lambda: ContextRecall(llm=evaluator_llm),
    }
    return {name: constructors[name]() for name in names}


def _score_metric(
    metric: Any,
    name: str,
    question: str,
    answer: str,
    reference: str,
    contexts: list[str],
) -> tuple[float, str]:
    parameters: dict[str, Any] = {"user_input": question}
    if name in {"answer_correctness", "context_precision", "context_recall"}:
        parameters["reference"] = reference
    if name in {"answer_correctness", "faithfulness", "answer_relevancy"}:
        parameters["response"] = answer
    if name in {"faithfulness", "context_precision", "context_recall"}:
        parameters["retrieved_contexts"] = contexts

    result = metric.score(**parameters)
    value = getattr(result, "value", result)
    return float(value), str(getattr(result, "reason", "") or "")


def _unique_sources(matches: list[dict[str, Any]]) -> list[str]:
    ranked = sorted(matches, key=lambda item: float(item.get("score", 0.0)), reverse=True)
    output: list[str] = []
    for match in ranked:
        source_id = str(match.get("source_id", ""))
        if source_id and source_id not in output:
            output.append(source_id)
    return output


def _retrieval_scores(actual: list[str], expected: list[str], k: int) -> dict[str, float | str]:
    if not expected:
        return {"hit_at_k": "", "recall_at_k": "", "precision_at_k": "", "mrr": ""}
    top_k = actual[:k]
    found = len(set(top_k) & set(expected))
    first_rank = next(
        (rank for rank, source_id in enumerate(actual, start=1) if source_id in expected),
        None,
    )
    return {
        "hit_at_k": float(found > 0),
        "recall_at_k": found / len(set(expected)),
        "precision_at_k": found / k,
        "mrr": 1 / first_rank if first_rank else 0.0,
    }


def _citation_scores(actual: list[str], expected: list[str]) -> dict[str, float | str]:
    if not expected:
        return {"citation_precision": "", "citation_recall": ""}
    overlap = len(set(actual) & set(expected))
    return {
        "citation_precision": overlap / len(set(actual)) if actual else 0.0,
        "citation_recall": overlap / len(set(expected)),
    }


def _evaluate_case(
    case: dict[str, Any],
    k: int,
    ragas_metrics: dict[str, Any],
    previous: dict[str, Any] | None = None,
    reuse_answer: bool = False,
) -> dict[str, Any]:
    previous = previous or {}
    question = case["question"]
    expected = list(case.get("relevant_source_ids", []))
    matches = service._retrieve_azure(question)
    retrieved_ids = _unique_sources(matches)

    answer = str(previous.get("assistant_answer", "")) if reuse_answer else ""
    citations: list[str] = []
    if reuse_answer:
        citations = [item for item in str(previous.get("cited_source_ids", "")).split(";") if item]
    else:
        rag_answer = service.answer_question(question, retrieved_matches=matches)
        answer = str(rag_answer.get("answer", ""))
        citations = [str(item.get("source_id", "")) for item in rag_answer.get("sources", [])]

    contexts = [str(item.get("text", "")) for item in matches if item.get("text")]
    reference = str(case["reference_answer"])
    scores: dict[str, float | str] = {}
    reasons: dict[str, str] = {}
    errors: list[str] = []
    for name, metric in ragas_metrics.items():
        try:
            score, reason = _score_metric(metric, name, question, answer, reference, contexts)
            scores[f"ragas_{name}"] = score
            reasons[f"ragas_{name}_reason"] = reason
        except Exception as error:
            scores[f"ragas_{name}"] = ""
            reasons[f"ragas_{name}_reason"] = ""
            errors.append(f"{name}: {error.__class__.__name__}: {str(error)[:300]}")

    return {
        "case_id": case["id"],
        "category": case["category"],
        "question": question,
        "reference_answer": reference,
        "relevant_source_ids": ";".join(expected),
        "must_abstain": case.get("must_abstain", False),
        "retrieved_source_ids_ranked": ";".join(retrieved_ids),
        "retrieved_passage_count": len(matches),
        **_retrieval_scores(retrieved_ids, expected, k),
        "assistant_answer": answer,
        "cited_source_ids": ";".join(citations),
        **_citation_scores(citations, expected),
        **scores,
        **reasons,
        "ragas_error": "; ".join(errors),
        **{field: previous.get(field, "") for field in REVIEW_FIELDS},
    }


def _write_matrix(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _mean(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [float(row[field]) for row in rows if row.get(field, "") not in (None, "")]
    return sum(values) / len(values) if values else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=5, help="Retrieval metric cutoff (default: 5).")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N cases.")
    parser.add_argument(
        "--metrics",
        default="answer_correctness,faithfulness",
        help="Comma-separated RAGAS metrics (default: answer_correctness,faithfulness).",
    )
    parser.add_argument("--reuse-answers", action="store_true", help="Reuse answers in an existing output CSV.")
    parser.add_argument("--resume", action="store_true", help="Skip cases already scored in the output CSV.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be at least 1")

    metric_names = [name.strip() for name in args.metrics.split(",") if name.strip()]
    unknown = set(metric_names) - RAGAS_METRIC_NAMES
    if unknown:
        parser.error(f"Unknown RAGAS metrics: {', '.join(sorted(unknown))}")
    if not metric_names:
        parser.error("Select at least one RAGAS metric.")

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    cases = dataset["cases"][:args.limit] if args.limit else dataset["cases"]
    previous_rows: dict[str, dict[str, Any]] = {}
    if args.output.is_file():
        with args.output.open("r", encoding="utf-8-sig", newline="") as handle:
            previous_rows = {
                row["case_id"]: row for row in csv.DictReader(handle) if row.get("case_id")
            }
    if args.reuse_answers:
        missing = [case["id"] for case in cases if not previous_rows.get(case["id"], {}).get("assistant_answer")]
        if missing:
            parser.error(f"Saved answers are missing for: {', '.join(missing)}")

    ragas_metrics = _build_ragas_metrics(metric_names)
    rows_by_id = dict(previous_rows)
    for position, case in enumerate(cases, start=1):
        previous = previous_rows.get(case["id"], {})
        if args.resume and all(previous.get(f"ragas_{name}") not in (None, "") for name in metric_names):
            print(f"[{position}/{len(cases)}] {case['id']} already scored; skipped", flush=True)
            continue
        print(f"[{position}/{len(cases)}] {case['id']} {case['category']}", flush=True)
        try:
            row = _evaluate_case(
                case,
                args.k,
                ragas_metrics,
                previous=previous,
                reuse_answer=args.reuse_answers or (args.resume and bool(previous.get("assistant_answer"))),
            )
        except Exception as error:
            row = {
                **previous,
                "case_id": case["id"],
                "category": case["category"],
                "question": case["question"],
                "reference_answer": case["reference_answer"],
                "must_abstain": case.get("must_abstain", False),
                "evaluation_error": f"{error.__class__.__name__}: {str(error)[:500]}",
            }
        rows_by_id[case["id"]] = row
        _write_matrix(args.output, list(rows_by_id.values()))

    matrix_rows = list(rows_by_id.values())
    summary = {
        "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "matrix_cases": len(matrix_rows),
        "answers_generated_this_run": not args.reuse_answers,
        "ragas_metrics": metric_names,
        "mean_scores": {f"ragas_{name}": _mean(matrix_rows, f"ragas_{name}") for name in metric_names},
        "cases_with_ragas_errors": sum(bool(row.get("ragas_error")) for row in matrix_rows),
        "output": str(args.output.resolve()),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
