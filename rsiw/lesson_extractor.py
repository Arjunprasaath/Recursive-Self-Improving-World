"""LLM-driven lesson extraction with rule-based fallback."""

from __future__ import annotations

import logging
from typing import Any

from .llm.client import LLMClient
from .llm import prompts as P
from .llm.parsers import parse_lessons
from .memory import build_lessons
from .models import EvaluationReport, Lesson, ValidationReport

log = logging.getLogger(__name__)


class LessonExtractor:
    def __init__(self, llm_client: LLMClient | None = None):
        self._llm = llm_client

    def extract(
        self,
        template_id: str,
        evaluation: EvaluationReport,
        validation: ValidationReport,
        curriculum_action: str,
        difficulty_level: int,
    ) -> list[Lesson]:
        if self._llm is not None:
            try:
                return self._llm_extract(template_id, evaluation, validation, curriculum_action, difficulty_level)
            except Exception as exc:
                log.warning("LLM lesson extraction failed (%s); using rule-based fallback", exc)
        return self._rule_based_extract(template_id, evaluation, validation)

    def _llm_extract(
        self,
        template_id: str,
        evaluation: EvaluationReport,
        validation: ValidationReport,
        curriculum_action: str,
        difficulty_level: int,
    ) -> list[Lesson]:
        eval_summary: dict[str, Any] = {
            "success_rate": evaluation.success_rate,
            "metrics": evaluation.metrics,
            "failure_modes": evaluation.failure_modes,
            "gemini_visual_summary": evaluation.gemini_visual_summary,
        }
        prompt = P.lesson_extraction(
            template_id=template_id,
            eval_summary=eval_summary,
            validation_errors=validation.errors,
            curriculum_action=curriculum_action,
            difficulty_level=difficulty_level,
        )
        raw_list = self._llm.generate_json(prompt)
        if isinstance(raw_list, dict):
            raw_list = raw_list.get("lessons", [raw_list])
        return parse_lessons(raw_list, template_id)

    @staticmethod
    def _rule_based_extract(
        template_id: str,
        evaluation: EvaluationReport,
        validation: ValidationReport,
    ) -> list[Lesson]:
        return build_lessons(
            template_id=template_id,
            evaluation=evaluation.metrics | {"success_rate": evaluation.success_rate},
            validation_errors=validation.errors,
        )


# Backward-compat shim used by old orchestrator tests
def extract_lessons(
    template_id: str,
    evaluation: EvaluationReport,
    validation: ValidationReport,
) -> list[Lesson]:
    return LessonExtractor().extract(
        template_id=template_id,
        evaluation=evaluation,
        validation=validation,
        curriculum_action="unknown",
        difficulty_level=0,
    )
