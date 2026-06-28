"""Pydantic schemas used to validate LLM JSON outputs before they become internal models."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Any


class ArtifactSpecSchema(BaseModel):
    type: str
    params: dict[str, Any]
    purpose: str


class WorldSpecSchema(BaseModel):
    template_id: str
    world_version: int = Field(ge=0)
    difficulty_level: int = Field(ge=0)
    curriculum_goal: str
    artifacts: list[ArtifactSpecSchema]
    success_criteria: dict[str, float] = {}
    rationale: str = ""

    @model_validator(mode="after")
    def at_least_one_artifact(self) -> "WorldSpecSchema":
        # Walking difficulty-0 legitimately has no terrain artifacts — the
        # default MuJoCo floor provides the flat surface.
        is_flat_walking = (
            self.template_id == "walking" and self.difficulty_level == 0
        )
        if not self.artifacts and not is_flat_walking:
            raise ValueError("world spec must include at least one artifact")
        return self


class WalkingEvalSchema(BaseModel):
    success_rate: float = Field(ge=0.0, le=1.0)
    stability_score: float = Field(ge=0.0, le=1.0)
    fall_rate: float = Field(ge=0.0, le=1.0)
    forward_distance: float = Field(ge=0.0)
    failure_modes: list[str] = []
    gemini_visual_summary: str = ""
    promotion_recommendation: str = "hold"
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)


class PickupEvalSchema(BaseModel):
    success_rate: float = Field(ge=0.0, le=1.0)
    grasp_rate: float = Field(ge=0.0, le=1.0)
    placement_accuracy: float = Field(ge=0.0, le=1.0)
    mean_reward: float = 0.0
    failure_modes: list[str] = []
    gemini_visual_summary: str = ""
    promotion_recommendation: str = "hold"
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)


class LessonSchema(BaseModel):
    lesson_type: str
    lesson_text: str
    confidence: float = Field(ge=0.0, le=1.0)
