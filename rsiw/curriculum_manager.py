from __future__ import annotations

from .models import CurriculumDecision, EvaluationReport, Lesson, ValidationReport
from .templates import TaskTemplate


def _check_scalar_thresholds(evaluation: EvaluationReport, template: TaskTemplate) -> bool:
    """Check if scalar metrics meet promotion thresholds for the given template."""
    thresholds = template.promotion_thresholds
    metrics = evaluation.metrics

    if template.template_id == "pickup":
        success_ok = evaluation.success_rate >= thresholds.get("min_success_rate", 0.5)
        grasp_ok = metrics.get("grasp_rate", 0.0) >= thresholds.get("min_grasp_rate", 0.4)
        mean_reward_ok = metrics.get("mean_reward", 0.0) > 0.0
        return success_ok and grasp_ok and mean_reward_ok

    # walking / default
    success_ok = evaluation.success_rate >= thresholds.get("min_success_rate", 0.5)
    stability_ok = metrics.get("stability_score", 0.0) >= thresholds.get("min_stability_score", 0.5)
    fall_ok = metrics.get("fall_rate", 1.0) <= thresholds.get("max_fall_rate", 0.5)
    forward_ok = metrics.get("forward_distance", 0.0) >= 0.5
    mean_reward_ok = metrics.get("mean_reward", 0.0) > 0.5
    best_ep_ok = not metrics.get("best_episode_fell", False)
    return success_ok and stability_ok and fall_ok and forward_ok and mean_reward_ok and best_ep_ok


def _is_bad_performance(evaluation: EvaluationReport, template: TaskTemplate) -> bool:
    """Bad run heuristic based on template-specific metrics."""
    m = evaluation.metrics

    if template.template_id == "pickup":
        grasp_rate = m.get("grasp_rate", 0.0)
        mean_reward = m.get("mean_reward", 0.0)
        if evaluation.promotion_recommendation == "rollback":
            return True
        # No grasping at all and negative reward → clearly stuck
        if grasp_rate < 0.05 and mean_reward < -1.0:
            return True
        if evaluation.success_rate < 0.05 and mean_reward < 0.0:
            return True
        return False

    # walking / default
    forward_distance = m.get("forward_distance", 0.0)
    mean_reward = m.get("mean_reward", 0.0)
    fall_rate = m.get("fall_rate", 0.0)
    if evaluation.promotion_recommendation == "rollback":
        return True
    if fall_rate > 0.85:
        return True
    if forward_distance < 0.3 and mean_reward <= 0.0:
        return True
    if evaluation.success_rate < 0.2 and mean_reward < 0.0:
        return True
    return False


def decide_next_step(
    template: TaskTemplate,
    evaluation: EvaluationReport,
    validation: ValidationReport,
    current_difficulty: int,
    lessons: list[Lesson] | None = None,
) -> CurriculumDecision:
    applied_lessons = [lesson.lesson_text for lesson in lessons or []][:2]

    if not validation.is_valid:
        return CurriculumDecision(
            action="repair_world",
            reason="latest world was invalid",
            target_difficulty=max(0, current_difficulty - 1),
            applied_lessons=applied_lessons,
        )

    gemini_rec = evaluation.promotion_recommendation  # "promote" | "hold" | "rollback"

    # Check if scalar metrics meet promotion thresholds
    scalars_meet_thresholds = _check_scalar_thresholds(evaluation, template)

    # Gemini says promote → always trust it
    if gemini_rec == "promote":
        return CurriculumDecision(
            action="promote_complexity",
            reason="Gemini visual evaluation confirmed agent meets promotion thresholds",
            target_difficulty=current_difficulty + 1,
            applied_lessons=applied_lessons,
        )

    # SCALAR OVERRIDE: promote even if Gemini says "hold" when metrics clearly pass
    if scalars_meet_thresholds and gemini_rec != "rollback":
        m = evaluation.metrics
        if template.template_id == "pickup":
            reason = (
                f"Scalar metrics meet thresholds "
                f"(success={evaluation.success_rate:.2f}, grasp={m.get('grasp_rate', 0):.2f}, "
                f"mean_reward={m.get('mean_reward', 0):.2f})"
            )
        else:
            reason = (
                f"Scalar metrics meet thresholds "
                f"(dist={m.get('forward_distance', 0):.1f}m, "
                f"stability={m.get('stability_score', 0):.2f}, "
                f"fall_rate={m.get('fall_rate', 0):.2f})"
            )
        return CurriculumDecision(
            action="promote_complexity",
            reason=reason,
            target_difficulty=current_difficulty + 1,
            applied_lessons=applied_lessons,
        )

    # Gemini says rollback AND we are above difficulty 0 → trust Gemini
    if gemini_rec == "rollback" and current_difficulty > 0:
        return CurriculumDecision(
            action="rollback_or_simplify",
            reason="Gemini visual evaluation: agent cannot handle this difficulty",
            target_difficulty=current_difficulty - 1,
            applied_lessons=applied_lessons,
        )

    # Scalar/video fallback: clearly bad run at difficulty > 0 → roll back
    if _is_bad_performance(evaluation, template) and current_difficulty > 0:
        return CurriculumDecision(
            action="rollback_or_simplify",
            reason="evaluation indicates the agent is failing this difficulty",
            target_difficulty=current_difficulty - 1,
            applied_lessons=applied_lessons,
        )

    # Everything else → hold and retry
    return CurriculumDecision(
        action="retry_reward_or_more_training",
        reason="agent is partially succeeding — refining reward or training more",
        target_difficulty=current_difficulty,
        applied_lessons=applied_lessons,
    )
