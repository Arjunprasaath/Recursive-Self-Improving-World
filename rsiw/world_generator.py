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
        """Guarantee visible world evolution for walking worlds.

        Enforces significant, central-path terrain changes (not tiny corner edits).
        If Gemini output is too weak/flat, auto-upgrades artifacts to meaningful
        progression profiles.
        """
        if spec.template_id != "walking":
            return spec
        if spec.world_version <= 0:
            return spec

        stage = min(max(spec.difficulty_level, spec.world_version), 4)

        def _ensure_bumpy(length: float, amplitude: float) -> None:
            for art in spec.artifacts:
                if art.type == "bumpy_patch":
                    art.params["length"] = max(length, float(art.params.get("length", 0.0)))
                    art.params["amplitude"] = max(amplitude, float(art.params.get("amplitude", 0.0)))
                    return
            spec.artifacts.append(
                ArtifactSpec(
                    type="bumpy_patch",
                    params={"length": length, "amplitude": amplitude},
                    purpose="Global unevenness along main traversal path.",
                )
            )

        def _ensure_ramp(length: float, height: float) -> None:
            for art in spec.artifacts:
                if art.type == "ramp":
                    art.params["length"] = max(length, float(art.params.get("length", 0.0)))
                    art.params["height"] = max(height, float(art.params.get("height", 0.0)))
                    return
            spec.artifacts.append(
                ArtifactSpec(
                    type="ramp",
                    params={"length": length, "height": height},
                    purpose="Large central incline affecting primary trajectory.",
                )
            )

        def _ensure_stairs(count: int, step_height: float, step_depth: float) -> None:
            for art in spec.artifacts:
                if art.type == "stairs":
                    art.params["count"] = max(count, int(art.params.get("count", 0)))
                    art.params["step_height"] = max(step_height, float(art.params.get("step_height", 0.0)))
                    art.params["step_depth"] = max(step_depth, float(art.params.get("step_depth", 0.0)))
                    return
            spec.artifacts.append(
                ArtifactSpec(
                    type="stairs",
                    params={"count": count, "step_height": step_height, "step_depth": step_depth},
                    purpose="Repeated elevation changes across the central route.",
                )
            )

        # Stage profiles force meaningful, visible differences generation-to-generation.
        if stage == 1:
            _ensure_bumpy(length=10.0, amplitude=0.025)
        elif stage == 2:
            _ensure_bumpy(length=10.0, amplitude=0.03)
            _ensure_ramp(length=3.0, height=0.16)
        elif stage == 3:
            _ensure_bumpy(length=12.0, amplitude=0.035)
            _ensure_ramp(length=3.0, height=0.20)
            _ensure_stairs(count=3, step_height=0.03, step_depth=0.40)
        else:
            _ensure_bumpy(length=12.0, amplitude=0.04)
            _ensure_ramp(length=3.5, height=0.22)
            _ensure_stairs(count=4, step_height=0.035, step_depth=0.40)

        if spec.rationale:
            spec.rationale += " Auto-adjusted to enforce significant terrain progression."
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
                "move stably on flat terrain",
                "handle mild unevenness",
                "handle ramps and steps",
                "handle narrow passages",
                "handle mixed traversal",
            ]
        return goals[min(difficulty_level, len(goals) - 1)]

    @staticmethod
    def _walking_artifacts(difficulty_level: int) -> list[ArtifactSpec]:
        levels = [
            [ArtifactSpec("flat_patch", {"length": 8.0}, "base terrain")],
            [ArtifactSpec("bumpy_patch", {"length": 6.0, "amplitude": 0.02}, "mild terrain")],
            [
                ArtifactSpec("ramp", {"length": 2.0, "height": 0.2}, "incline"),
                ArtifactSpec("step", {"height": 0.04, "x_pos": 8.0}, "elevation change"),
            ],
            [
                ArtifactSpec("stairs", {"count": 3, "step_height": 0.04, "step_depth": 0.4}, "multi-step"),
                ArtifactSpec("narrow_passage", {"width": 0.9, "length": 2.0}, "precision walking"),
            ],
            [
                ArtifactSpec("gap", {"width": 0.25}, "gap traversal"),
                ArtifactSpec("bumpy_patch", {"length": 5.0, "amplitude": 0.03}, "mixed terrain"),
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
