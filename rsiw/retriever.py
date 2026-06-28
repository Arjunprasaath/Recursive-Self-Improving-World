"""Layered memory retrieval: current run → best prior → similar failures."""

from __future__ import annotations

import json
from typing import Any

from .memory import MemoryStore
from .templates import TaskTemplate


class MemoryRetriever:
    def __init__(self, store: MemoryStore):
        self.store = store

    def build_memory_context(
        self,
        task_run_id: str,
        template: TaskTemplate,
        latest_issue: str | None = None,
        failure_type: str | None = None,
    ) -> str:
        # Layer 1: current run evals
        current_run = self.store.recent("evaluations", limit=3, task_run_id=task_run_id)

        # Layer 2: best same-template runs across history
        best_prior = self.store.best(
            "evaluations",
            sort_key="success_rate",
            limit=3,
            template_id=template.template_id,
        )

        # Layer 3: lessons and similar failures
        lessons = self.store.recent("lessons", limit=5, template_id=template.template_id)
        failure_lessons: list[dict[str, Any]] = []
        if failure_type:
            failure_lessons = self.store.recent("lessons", limit=3, template_id=template.template_id, lesson_type=failure_type)

        # Layer 4: recent world validation failures (to avoid repeating them)
        recent_invalid_worlds = [
            r for r in self.store.recent("world_versions", limit=5, template_id=template.template_id)
            if not r.get("validation_status", True)
        ]

        parts: list[str] = [f"template={template.template_id}"]
        if latest_issue:
            parts.append(f"latest_issue={latest_issue}")

        if current_run:
            parts.append("=== Current run evaluations ===")
            for r in current_run:
                parts.append(_short_eval(r))

        if best_prior:
            parts.append("=== Best prior runs (same template) ===")
            for r in best_prior:
                parts.append(_short_eval(r))

        if lessons:
            parts.append("=== Extracted lessons ===")
            for r in lessons:
                parts.append(f"[{r.get('lesson_type', '?')}] {r.get('lesson_text', '')}")

        if failure_lessons:
            parts.append("=== Failure-type specific lessons ===")
            for r in failure_lessons:
                parts.append(f"[{r.get('lesson_type', '?')}] {r.get('lesson_text', '')}")

        if recent_invalid_worlds:
            parts.append("=== Recent invalid world errors (avoid repeating) ===")
            for r in recent_invalid_worlds:
                report = r.get("validation_report", {})
                for err in report.get("errors", [])[:2]:
                    parts.append(f"  - {err}")

        return "\n".join(parts)

    def get_prior_reward_code(self, template_id: str) -> str:
        """Return the reward code from the best prior training run for this template."""
        best_rewards = self.store.best(
            "reward_versions",
            sort_key="reward_version",
            limit=1,
            template_id=template_id,
        )
        if best_rewards:
            spec = best_rewards[0].get("reward_spec", {})
            return spec.get("code", "")
        return ""


def _short_eval(record: dict) -> str:
    return (
        f"world={record.get('world_version')} reward={record.get('reward_version')} "
        f"success={record.get('success_rate')} "
        f"metrics={json.dumps({k: round(v, 2) for k, v in record.get('metrics', {}).items()})}"
    )
