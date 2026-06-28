"""LLM-driven reward generation with heuristic fallback."""

from __future__ import annotations

import logging

from .llm.client import LLMClient
from .llm import prompts as P
from .llm.parsers import parse_reward_spec
from .models import RewardSpec, WorldSpec
from .templates import TaskTemplate

log = logging.getLogger(__name__)

_WALKING_REWARD_V0 = """\
def compute_reward(obs, info):
    forward_vel = float(obs.get('x_velocity', obs.get('forward_reward', 0.0)))
    z_height = float(obs.get('z_height', 0.5))
    healthy = max(0.0, min(1.0, (z_height - 0.2) / 0.6))
    raw = obs.get('obs', np.zeros(27))
    raw = np.asarray(raw)
    ctrl_cost = 0.5 * float(np.sum(np.square(raw[16:24]))) if len(raw) >= 24 else 0.0
    return forward_vel - ctrl_cost + 0.5 * healthy
"""

_PICKUP_REWARD_V0 = """\
def compute_reward(obs, info):
    # RewardWrapper sees Dict obs from FetchPickAndPlace before FlattenObservation:
    # 'observation' (25-dim), 'achieved_goal' (3-dim object xyz), 'desired_goal' (3-dim target xyz)
    o = np.asarray(obs.get('observation', np.zeros(25)))
    gripper_pos = o[:3] if len(o) >= 3 else np.zeros(3)
    object_pos = np.asarray(obs.get('achieved_goal', o[3:6] if len(o) >= 6 else np.zeros(3)))
    target_pos = np.asarray(obs.get('desired_goal', np.zeros(3)))
    reach_reward = -float(np.linalg.norm(gripper_pos - object_pos))
    place_reward = -float(np.linalg.norm(object_pos - target_pos))
    lift_reward = max(0.0, float(object_pos[2]) - 0.42) * 5.0
    total_reward = reach_reward + place_reward + lift_reward
    return float(total_reward)
"""


class RewardGenerator:
    def __init__(self, llm_client: LLMClient | None = None):
        self._llm = llm_client

    def generate(
        self,
        template: TaskTemplate,
        world_spec: WorldSpec,
        reward_version: int,
        difficulty_level: int,
        memory_context: str = "",
        prior_reward_code: str = "",
        repair_feedback: str = "",
        reward_phase_idx: int = 0,
    ) -> RewardSpec:
        if self._llm is not None:
            try:
                return self._llm_generate(
                    template, world_spec, reward_version, difficulty_level,
                    memory_context, prior_reward_code, repair_feedback, reward_phase_idx,
                )
            except Exception as exc:
                log.warning("LLM reward generation failed (%s); using heuristic fallback", exc)
        return self._heuristic_generate(template, reward_version)

    def _llm_generate(
        self,
        template: TaskTemplate,
        world_spec: WorldSpec,
        reward_version: int,
        difficulty_level: int,
        memory_context: str,
        prior_reward_code: str,
        repair_feedback: str,
        reward_phase_idx: int,
    ) -> RewardSpec:
        import json as _json
        phase = template.get_phase(reward_phase_idx)
        prompt = P.reward_design(
            template_id=template.template_id,
            world_spec_json=_json.dumps(world_spec.to_dict()),
            allowed_inputs=template.allowed_reward_inputs,
            difficulty_level=difficulty_level,
            memory_context=memory_context,
            prior_reward_code=prior_reward_code,
            reward_phase_name=phase.name if phase else "",
            reward_phase_goal=phase.goal if phase else "",
            reward_phase_hint=phase.reward_hint if phase else "",
        )
        raw = self._llm.generate_json(prompt)
        return parse_reward_spec(raw, reward_version)

    def _heuristic_generate(self, template: TaskTemplate, reward_version: int) -> RewardSpec:
        if template.template_id == "walking":
            code = _WALKING_REWARD_V0
        else:
            code = _PICKUP_REWARD_V0
        return RewardSpec(
            reward_version=reward_version,
            code=code.strip(),
            allowed_inputs=template.allowed_reward_inputs,
            rationale="Heuristic fallback reward (LLM unavailable).",
        )
