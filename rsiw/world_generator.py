"""LLM-driven world generation with heuristic fallback."""

from __future__ import annotations

import json
import logging

from .llm.client import LLMClient
from .llm import prompts as P
from .llm.parsers import parse_world_spec
from .models import ArtifactSpec, WorldSpec
from .templates import TaskTemplate

log = logging.getLogger(__name__)


class WorldGenerator:
    def __init__(self, llm_client: LLMClient | None = None):
        self._llm = llm_client

    def generate(
        self,
        task_request: str,
        template: TaskTemplate,
        difficulty_level: int,
        world_version: int = 0,
        memory_context: str = "",
        repair_feedback: str = "",
        reward_phase_name: str = "",
        world_phase_hint: str = "",
    ) -> WorldSpec:
        if self._llm is not None:
            try:
                return self._llm_generate(
                    template, difficulty_level, world_version, memory_context,
                    repair_feedback, reward_phase_name, world_phase_hint,
                )
            except Exception as exc:
                log.warning("LLM world generation failed (%s); using heuristic fallback", exc)
        return self._heuristic_generate(template, difficulty_level, world_version)

    def _llm_generate(
        self,
        template: TaskTemplate,
        difficulty_level: int,
        world_version: int,
        memory_context: str,
        repair_feedback: str,
        reward_phase_name: str,
        world_phase_hint: str,
    ) -> WorldSpec:
        prompt = P.world_design(
            template_id=template.template_id,
            difficulty_level=difficulty_level,
            world_version=world_version,
            curriculum_goal=self._goal_for(template.template_id, difficulty_level),
            promotion_thresholds=template.promotion_thresholds,
            memory_context=memory_context,
            repair_feedback=repair_feedback,
            reward_phase_name=reward_phase_name,
            world_phase_hint=world_phase_hint,
        )
        raw = self._llm.generate_json(prompt)
        spec = parse_world_spec(raw, world_version)
        return self._enforce_progressive_artifacts(spec)

    def _heuristic_generate(
        self, template: TaskTemplate, difficulty_level: int, world_version: int
    ) -> WorldSpec:
        if template.template_id == "pickup":
            artifacts = self._pickup_artifacts(difficulty_level)
        else:
            artifacts = self._walking_artifacts(difficulty_level)
        return WorldSpec(
            template_id=template.template_id,
            world_version=world_version,
            difficulty_level=difficulty_level,
            curriculum_goal=self._goal_for(template.template_id, difficulty_level),
            artifacts=artifacts,
            success_criteria=template.promotion_thresholds.copy(),
            validation_hints={"source": "heuristic_generator"},
            rationale="Heuristic fallback (LLM unavailable).",
        )

    @staticmethod
    def _enforce_progressive_artifacts(spec: WorldSpec) -> WorldSpec:
        """Guarantee correct terrain for each difficulty level in walking worlds."""
        if spec.template_id != "walking":
            return spec

        diff = spec.difficulty_level
        has_bumpy = any(a.type == "bumpy_patch" for a in spec.artifacts)
        has_ramp = any(a.type == "ramp" for a in spec.artifacts)

        if diff == 1 and not has_bumpy:
            spec.artifacts.append(
                ArtifactSpec("bumpy_patch", {"length": 10.0, "amplitude": 0.03},
                             "stones on the forward path")
            )
        elif diff >= 2 and not has_ramp:
            spec.artifacts.append(
                ArtifactSpec("ramp", {"length": 3.0, "height": 0.20},
                             "slope on the forward path")
            )

        return spec

    @staticmethod
    def _goal_for(template_id: str, difficulty_level: int) -> str:
        if template_id == "pickup":
            goals = [
                "grasp a centered red cube and place it at the target",
                "grasp a blue cube at varied positions and place it accurately",
                "grasp a green cylinder at varied positions and place it at a tighter target",
                "grasp a small yellow sphere at varied positions and hit a tight target",
                "grasp a small purple sphere accurately to a very tight target",
            ]
        else:
            goals = [
                "run forward on flat terrain",
                "navigate through stones/bumps without toppling",
                "walk up and down slopes while staying upright",
            ]
        return goals[min(difficulty_level, len(goals) - 1)]

    @staticmethod
    def _walking_artifacts(difficulty_level: int) -> list[ArtifactSpec]:
        levels = [
            # Level 0: flat terrain — learn basic forward gait
            # No artifacts needed; MuJoCo's default floor provides the flat surface.
            [],
            # Level 1: stones/bumps — navigate uneven terrain
            [
                ArtifactSpec("flat_patch", {"length": 2.0}, "short lead-in before stones"),
                ArtifactSpec("bumpy_patch", {"length": 10.0, "amplitude": 0.03}, "stones on the path"),
            ],
            # Level 2: slopes/ramps — climb and descend inclines
            [
                ArtifactSpec("flat_patch", {"length": 2.0}, "short lead-in"),
                ArtifactSpec("ramp", {"length": 3.0, "height": 0.20}, "uphill slope"),
                ArtifactSpec("ramp", {"length": 3.0, "height": 0.15}, "second slope"),
            ],
        ]
        return levels[min(difficulty_level, len(levels) - 1)]

    @staticmethod
    def _pickup_artifacts(difficulty_level: int) -> list[ArtifactSpec]:
        """Progression: position → color → shape → size, each visually distinct from the prior level."""
        levels = [
            # 0: red cube, centered, large target — easiest possible scene
            [
                ArtifactSpec("table_scene", {"size": "medium"}, "base scene"),
                ArtifactSpec(
                    "object_set",
                    {"count": 1, "shape": "cube", "color": "red", "size": "medium", "position_mode": "center"},
                    "centered red cube",
                ),
                ArtifactSpec("target_zone", {"radius": 0.18}, "large target zone"),
            ],
            # 1: blue cube, varied positions — same shape, different colour + harder spawn
            [
                ArtifactSpec("table_scene", {"size": "medium"}, "base scene"),
                ArtifactSpec(
                    "object_set",
                    {"count": 1, "shape": "cube", "color": "blue", "size": "medium", "position_mode": "varied"},
                    "blue cube at varied positions",
                ),
                ArtifactSpec("target_zone", {"radius": 0.12}, "medium target"),
            ],
            # 2: green cylinder, varied — different shape + colour, tighter target
            [
                ArtifactSpec("table_scene", {"size": "medium"}, "base scene"),
                ArtifactSpec(
                    "object_set",
                    {"count": 1, "shape": "cylinder", "color": "green", "size": "medium", "position_mode": "varied"},
                    "green cylinder at varied positions",
                ),
                ArtifactSpec("target_zone", {"radius": 0.09}, "tighter target"),
            ],
            # 3: yellow sphere, small size — harder to grasp, tighter target
            [
                ArtifactSpec("table_scene", {"size": "medium"}, "base scene"),
                ArtifactSpec(
                    "object_set",
                    {"count": 1, "shape": "sphere", "color": "yellow", "size": "small", "position_mode": "varied"},
                    "small yellow sphere",
                ),
                ArtifactSpec("target_zone", {"radius": 0.07}, "tight target"),
            ],
            # 4: purple sphere, small, most precise target
            [
                ArtifactSpec("table_scene", {"size": "medium"}, "base scene"),
                ArtifactSpec(
                    "object_set",
                    {"count": 1, "shape": "sphere", "color": "purple", "size": "small", "position_mode": "varied"},
                    "small purple sphere",
                ),
                ArtifactSpec("target_zone", {"radius": 0.05}, "very tight target"),
            ],
        ]
        return levels[min(difficulty_level, len(levels) - 1)]
