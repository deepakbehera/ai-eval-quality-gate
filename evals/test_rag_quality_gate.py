"""Build-blocking DeepEval and RAGAS checks for the BFSI golden dataset."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pytest
from datasets import Dataset
from langchain_core.embeddings import Embeddings

from evals.rag_runner import DeepEvalJudge, RagRunner, RunnerConfig

FAITHFULNESS_THRESHOLD = 0.85
ANSWER_RELEVANCY_THRESHOLD = 0.80
DATASET_PATH = Path(__file__).with_name("bfsi_golden_dataset.json")
EXPECTED_FIELDS = {"question", "context", "expected_answer", "policy_rule"}
EXPECTED_RECORD_COUNT = 18


@dataclass(frozen=True)
class GoldenRecord:
    question: str
    context: str
    expected_answer: str
    policy_rule: str


@dataclass(frozen=True)
class RecordScores:
    deepeval_faithfulness: float
    deepeval_answer_relevancy: float
    ragas_faithfulness: float
    ragas_answer_relevancy: float


@dataclass(frozen=True)
class EvaluatedRecord:
    record: GoldenRecord
    scores: RecordScores


class LocalLexicalEmbeddings(Embeddings):
    """Deterministic local embeddings for RAGAS relevance scoring.

    Groq's chat-compatible endpoint does not provide embeddings. Stable hashed
    token vectors let RAGAS calculate its relevance metric without another
    credential or an unrequested embedding service.
    """

    dimensions = 512

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    @classmethod
    def _embed(cls, text: str) -> list[float]:
        vector = [0.0] * cls.dimensions
        for token, count in Counter(re.findall(r"[a-z0-9]+", text.lower())).items():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % cls.dimensions
            vector[index] += 1.0 + math.log(count)
        return vector


def load_golden_dataset() -> list[GoldenRecord]:
    with DATASET_PATH.open(encoding="utf-8") as dataset_file:
        raw_records = json.load(dataset_file)
    if not isinstance(raw_records, list) or len(raw_records) != EXPECTED_RECORD_COUNT:
        raise ValueError(
            f"{DATASET_PATH.name} must contain exactly {EXPECTED_RECORD_COUNT} records."
        )

    records: list[GoldenRecord] = []
    for index, raw_record in enumerate(raw_records, start=1):
        if not isinstance(raw_record, dict) or set(raw_record) != EXPECTED_FIELDS:
            raise ValueError(
                f"Record {index} must contain exactly these fields: "
                f"{', '.join(sorted(EXPECTED_FIELDS))}."
            )
        if not all(isinstance(value, str) for value in raw_record.values()):
            raise ValueError(f"Every field in record {index} must be a string.")
        records.append(GoldenRecord(**raw_record))
    return records


def _configured_threshold(variable: str, default: float) -> float:
    raw_value = os.getenv(variable)
    if raw_value is None:
        return default
    try:
        threshold = float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{variable} must be a number between 0 and 1.") from exc
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"{variable} must be a number between 0 and 1.")
    return threshold


def _mock_scores(answer: str, expected_answer: str) -> RecordScores:
    """Return labeled mock scores only when the deterministic answer is the gold."""
    if answer != expected_answer:
        raise AssertionError("The DRY_RUN answer must match its golden answer.")
    return RecordScores(1.0, 1.0, 1.0, 1.0)


def _live_scores(
    records: list[GoldenRecord], answers: list[str], runner: RagRunner
) -> list[RecordScores]:
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.test_case import LLMTestCase
    from langchain_openai import ChatOpenAI
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.metrics import AnswerRelevancy, Faithfulness

    judge = DeepEvalJudge(runner).model
    deepeval_scores: list[tuple[float, float]] = []
    for record, answer in zip(records, answers, strict=True):
        test_case = LLMTestCase(
            input=record.question,
            actual_output=answer,
            expected_output=record.expected_answer,
            retrieval_context=[record.context],
        )
        faithfulness = FaithfulnessMetric(
            threshold=0.0,
            model=judge,
            include_reason=False,
            async_mode=False,
            verbose_mode=False,
        )
        answer_relevancy = AnswerRelevancyMetric(
            threshold=0.0,
            model=judge,
            include_reason=False,
            async_mode=False,
            verbose_mode=False,
        )
        deepeval_scores.append(
            (
                float(
                    faithfulness.measure(
                        test_case, _show_indicator=False, _log_metric_to_confident=False
                    )
                ),
                float(
                    answer_relevancy.measure(
                        test_case, _show_indicator=False, _log_metric_to_confident=False
                    )
                ),
            )
        )

    ragas_dataset = Dataset.from_list(
        [
            {
                "user_input": record.question,
                "response": answer,
                "retrieved_contexts": [record.context],
            }
            for record, answer in zip(records, answers, strict=True)
        ]
    )
    ragas_llm = ChatOpenAI(
        model=runner.config.model,
        api_key=runner.config.api_key,
        base_url=runner.config.base_url,
        temperature=0,
        timeout=60,
        max_retries=2,
    )
    ragas_result = evaluate(
        ragas_dataset,
        metrics=[Faithfulness(), AnswerRelevancy()],
        llm=ragas_llm,
        embeddings=LangchainEmbeddingsWrapper(LocalLexicalEmbeddings()),
        raise_exceptions=True,
        show_progress=False,
    )
    ragas_faithfulness = ragas_result["faithfulness"]
    ragas_relevancy = ragas_result["answer_relevancy"]
    return [
        RecordScores(
            deepeval_faithfulness=deepeval_pair[0],
            deepeval_answer_relevancy=deepeval_pair[1],
            ragas_faithfulness=float(ragas_faithfulness[index]),
            ragas_answer_relevancy=float(ragas_relevancy[index]),
        )
        for index, deepeval_pair in enumerate(deepeval_scores)
    ]


@pytest.fixture(scope="session")
def evaluated_records() -> list[EvaluatedRecord]:
    records = load_golden_dataset()
    runner = RagRunner()
    answers = [
        runner.generate_answer(
            record.question,
            record.context,
            expected_answer=record.expected_answer,
        )
        for record in records
    ]
    if runner.config.dry_run:
        scores = [
            _mock_scores(answer, record.expected_answer)
            for record, answer in zip(records, answers, strict=True)
        ]
    else:
        scores = _live_scores(records, answers, runner)
    return [
        EvaluatedRecord(record=record, scores=score)
        for record, score in zip(records, scores, strict=True)
    ]


def test_rag_quality_thresholds(evaluated_records: list[EvaluatedRecord]) -> None:
    faithfulness_threshold = _configured_threshold(
        "FAITHFULNESS_THRESHOLD", FAITHFULNESS_THRESHOLD
    )
    relevancy_threshold = _configured_threshold(
        "ANSWER_RELEVANCY_THRESHOLD", ANSWER_RELEVANCY_THRESHOLD
    )
    failures: list[str] = []
    for index, result in enumerate(evaluated_records, start=1):
        failed_metrics = []
        for name, score, threshold in (
            (
                "DeepEval faithfulness",
                result.scores.deepeval_faithfulness,
                faithfulness_threshold,
            ),
            (
                "DeepEval answer_relevancy",
                result.scores.deepeval_answer_relevancy,
                relevancy_threshold,
            ),
            (
                "RAGAS faithfulness",
                result.scores.ragas_faithfulness,
                faithfulness_threshold,
            ),
            (
                "RAGAS answer_relevancy",
                result.scores.ragas_answer_relevancy,
                relevancy_threshold,
            ),
        ):
            if not math.isfinite(score) or score < threshold:
                failed_metrics.append(
                    f"{name}={score!r} (required >= {threshold:.2f})"
                )
        if failed_metrics:
            failures.append(
                f"record {index} [{result.record.policy_rule}]: "
                + "; ".join(failed_metrics)
            )

    if failures:
        pytest.fail(
            "RAG quality gate failed. Scores below the configured thresholds:\n"
            + "\n".join(f"  - {failure}" for failure in failures),
            pytrace=False,
        )
