from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
import uuid


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


@dataclass
class ArtifactSpec:
    type: str
    params: dict[str, Any]
    purpose: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorldSpec:
    template_id: str
    world_version: int
    difficulty_level: int
    curriculum_goal: str
    artifacts: list[ArtifactSpec]
    success_criteria: dict[str, float]
    validation_hints: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["artifacts"] = [artifact.to_dict() for artifact in self.artifacts]
        return data


@dataclass
class ValidationReport:
    is_valid: bool
    stage: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    repair_suggestions: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RewardSpec:
    reward_version: int
    code: str
    allowed_inputs: list[str]
    rationale: str
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingResult:
    training_run_id: str
    checkpoint_in: str | None
    checkpoint_out: str
    timesteps: int
    metrics: dict[str, float]
    backend: str
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvaluationReport:
    template_id: str
    world_version: int
    reward_version: int
    success_rate: float
    metrics: dict[str, float]
    failure_modes: list[str]
    gemini_visual_summary: str
    promotion_recommendation: str
    confidence: float
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CurriculumDecision:
    action: str
    reason: str
    target_difficulty: int
    applied_lessons: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Lesson:
    lesson_type: str
    lesson_text: str
    confidence: float
    template_id: str
    supporting_runs: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskRun:
    task_run_id: str
    task_request: str
    template_id: str
    status: str = "running"
    started_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
