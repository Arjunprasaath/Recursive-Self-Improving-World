"""Parse and validate raw Gemini JSON output into internal models."""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import ValidationError

from ..models import (
    ArtifactSpec,
    EvaluationReport,
    Lesson,
    RewardSpec,
    WorldSpec,
    new_id,
    utc_now,
)
from ..schemas import (
    LessonSchema,
    PickupEvalSchema,
    WalkingEvalSchema,
    WorldSpecSchema,
)

log = logging.getLogger(__name__)


def parse_world_spec(raw: dict[str, Any], world_version: int) -> WorldSpec:
    raw = dict(raw)
    raw["world_version"] = world_version
    validated = WorldSpecSchema.model_validate(raw)
    return WorldSpec(
        template_id=validated.template_id,
        world_version=validated.world_version,
        difficulty_level=validated.difficulty_level,
        curriculum_goal=validated.curriculum_goal,
        artifacts=[
            ArtifactSpec(type=a.type, params=a.params, purpose=a.purpose)
            for a in validated.artifacts
        ],
        success_criteria=validated.success_criteria,
        rationale=validated.rationale,
    )


def parse_reward_spec(raw: dict[str, Any], reward_version: int) -> RewardSpec:
    code = str(raw.get("code", ""))
    allowed = list(raw.get("allowed_inputs", []))
    rationale = str(raw.get("rationale", ""))
    if not code.strip().startswith("def compute_reward"):
        code = _extract_function(code)
    return RewardSpec(
        reward_version=reward_version,
        code=code,
        allowed_inputs=allowed,
        rationale=rationale,
    )


def parse_evaluation(
    gemini_raw: dict[str, Any],
    scalar_metrics: dict[str, Any],
    template_id: str,
    world_version: int,
    reward_version: int,
) -> EvaluationReport:
    """
    Scalar metrics (success_rate, fall_rate, etc.) come exclusively from the real
    rollout measurements in scalar_metrics — Gemini hallucinating numbers cannot
    override them.  Only qualitative fields (visual_summary, promotion_recommendation,
    failure_modes, confidence) are taken from Gemini's JSON.
    """
    # Pull qualitative fields from Gemini
    visual_summary = str(gemini_raw.get("gemini_visual_summary", ""))
    recommendation = str(gemini_raw.get("promotion_recommendation", "hold"))
    if recommendation not in ("promote", "hold", "rollback"):
        recommendation = "hold"
    confidence = float(gemini_raw.get("confidence", 0.7))
    failure_modes: list[str] = list(gemini_raw.get("failure_modes", []))

    # For walking: Gemini's is_walking verdict can block promotion
    is_walking = gemini_raw.get("is_walking", True)
    if template_id == "walking" and is_walking is False and recommendation == "promote":
        recommendation = "hold"
        log.info("Blocked promotion: Gemini determined agent is not walking (toppled/stationary)")
        if "toppled or stationary — not walking" not in failure_modes:
            failure_modes.append("toppled or stationary — not walking")

    # Also block promotion if the best episode ended in a fall
    best_fell = scalar_metrics.get("best_episode_fell", False)
    if template_id == "walking" and best_fell and recommendation == "promote":
        recommendation = "hold"
        log.info("Blocked promotion: best episode ended in a fall")
        if "best episode fell" not in failure_modes:
            failure_modes.append("best episode fell")

    # All numbers come from the actual rollout scalars
    success_rate = float(scalar_metrics.get("success_rate", 0.0))
    if template_id == "walking":
        metrics: dict[str, float] = {
            "stability_score": float(scalar_metrics.get("stability_score", 0.0)),
            "fall_rate": float(scalar_metrics.get("fall_rate", 0.0)),
            "forward_distance": float(scalar_metrics.get("forward_distance", 0.0)),
            "mean_reward": float(scalar_metrics.get("mean_reward", 0.0)),
            "best_episode_reward": float(scalar_metrics.get("best_episode_reward", 0.0)),
            "best_episode_distance": float(scalar_metrics.get("best_episode_distance", 0.0)),
        }
    else:
        metrics = {
            "grasp_rate": float(scalar_metrics.get("grasp_rate", 0.0)),
            "placement_accuracy": float(scalar_metrics.get("placement_accuracy", 0.0)),
            "mean_reward": float(scalar_metrics.get("mean_reward", 0.0)),
        }

    return EvaluationReport(
        template_id=template_id,
        world_version=world_version,
        reward_version=reward_version,
        success_rate=success_rate,
        metrics=metrics,
        failure_modes=failure_modes,
        gemini_visual_summary=visual_summary,
        promotion_recommendation=recommendation,
        confidence=confidence,
    )


def parse_lessons(raw_list: list[dict[str, Any]], template_id: str) -> list[Lesson]:
    lessons: list[Lesson] = []
    for item in raw_list:
        try:
            ls = LessonSchema.model_validate(item)
            lessons.append(
                Lesson(
                    lesson_type=ls.lesson_type,
                    lesson_text=ls.lesson_text,
                    confidence=ls.confidence,
                    template_id=template_id,
                )
            )
        except ValidationError as exc:
            log.warning("Skipping malformed lesson: %s", exc)
    return lessons


def _extract_function(code: str) -> str:
    """Pull the first `def compute_reward(...)` block from a mixed string."""
    lines = code.splitlines()
    in_fn = False
    fn_lines: list[str] = []
    for line in lines:
        if line.strip().startswith("def compute_reward"):
            in_fn = True
        if in_fn:
            fn_lines.append(line)
    return "\n".join(fn_lines) if fn_lines else code
