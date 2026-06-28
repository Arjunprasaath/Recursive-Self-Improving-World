from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RewardPhase:
    """A distinct stage in the reward curriculum for a template."""
    name: str                    # e.g. "stand", "walk", "smooth_walk"
    goal: str                    # one-sentence description for Gemini
    reward_hint: str             # what the reward function MUST focus on
    world_hint: str              # what world complexity suits this phase
    advancement_metric: str      # which scalar metric to check
    advancement_threshold: float # value that metric must exceed to advance


@dataclass(frozen=True)
class TaskTemplate:
    template_id: str
    description: str
    task_family: str
    world_artifact_types: list[str]
    reward_inputs: list[str]
    success_metrics: list[str]
    promotion_thresholds: dict[str, float]
    validation_rules: dict[str, float | int | bool] = field(default_factory=dict)
    base_asset_path: str = ""
    artifact_bounds: dict[str, dict[str, tuple[float, float]]] = field(default_factory=dict)
    allowed_reward_inputs: list[str] = field(default_factory=list)
    # Ordered reward phases the curriculum progresses through
    reward_phases: list[RewardPhase] = field(default_factory=list)

    def is_checkpoint_compatible(self, previous_template_id: str | None) -> bool:
        return previous_template_id == self.template_id

    def get_phase(self, idx: int) -> RewardPhase | None:
        if not self.reward_phases or idx >= len(self.reward_phases):
            return None
        return self.reward_phases[idx]
