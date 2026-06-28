"""All Gemini prompt templates. Each returns a str prompt ready to send."""

from __future__ import annotations

import json
from typing import Any


WORLD_ARTIFACT_GRAMMAR = {
    "walking": {
        "allowed_types": ["flat_patch", "bumpy_patch", "ramp"],
        "type_params": {
            "flat_patch": {"length": "float 2-20"},
            "bumpy_patch": {"length": "float 2-15", "amplitude": "float 0.01-0.06"},
            "ramp": {"length": "float 1-5", "height": "float 0.05-0.30"},
        },
    },
    "pickup": {
        "allowed_types": ["table_scene", "object_set", "target_zone", "clutter_objects", "distractor_objects"],
        "type_params": {
            "table_scene": {"size": "str: small|medium|large"},
            "object_set": {
                "count": "int 1-3",
                "shape": "str: cube|cylinder|sphere",
                "color": "str: red|blue|green|yellow|purple|orange",
                "size": "str: small|medium|large",
                "position_mode": "str: center|varied|random",
            },
            "target_zone": {"radius": "float 0.05-0.20"},
            "clutter_objects": {"count": "int 1-4"},
            "distractor_objects": {"count": "int 1-3"},
        },
    },
}


def world_design(
    template_id: str,
    difficulty_level: int,
    world_version: int,
    curriculum_goal: str,
    promotion_thresholds: dict[str, float],
    memory_context: str,
    repair_feedback: str = "",
    reward_phase_name: str = "",
    world_phase_hint: str = "",
) -> str:
    grammar = json.dumps(WORLD_ARTIFACT_GRAMMAR.get(template_id, {}), indent=2)
    repair_section = (
        f"\nPrevious world had validation errors — avoid repeating them:\n{repair_feedback}"
        if repair_feedback
        else ""
    )
    phase_section = (
        f"\nCurrent reward phase: \"{reward_phase_name}\"\nWorld complexity guideline for this phase: {world_phase_hint}\n"
        if reward_phase_name
        else ""
    )
    max_diff = 2 if template_id == "walking" else 4
    return f"""You are a reinforcement-learning world designer.
Design a MuJoCo-compatible world for the '{template_id}' task template.

Difficulty level: {difficulty_level} / {max_diff}  (0=easiest, {max_diff}=hardest)
World version: {world_version}
Curriculum goal: {curriculum_goal}
Promotion thresholds: {json.dumps(promotion_thresholds)}
{phase_section}{repair_section}

Relevant past memory:
{memory_context or "(none yet)"}

Artifact grammar (use ONLY these types and params):
{grammar}

Return a single JSON object matching this schema exactly:
{{
  "template_id": "{template_id}",
  "world_version": {world_version},
  "difficulty_level": {difficulty_level},
  "curriculum_goal": "<one sentence>",
  "artifacts": [
    {{"type": "<type>", "params": {{...}}, "purpose": "<short reason>"}}
  ],
  "success_criteria": {{"<metric>": <threshold>, ...}},
  "rationale": "<why this world design advances the curriculum>"
}}

Rules:
- Match difficulty to the curriculum goal.
- For walking: there are exactly 3 levels (0/1/2):
  * Level 0: no artifacts — the default flat floor is sufficient.
  * Level 1: bumpy_patch (stones) — length >= 8, amplitude 0.02-0.04, placed on forward path near spawn.
  * Level 2: ramp (slopes) — one or two ramps, height 0.15-0.25, placed close to spawn on forward path.
- For walking: place terrain artifacts close to spawn (starting x in [0.5, 2.0]).
- For walking: keep artifacts on the main path near y=0.
- For pickup: always include table_scene AND object_set AND target_zone.
- For pickup: the object_set MUST specify shape, color, size, and position_mode.
- For pickup: vary object appearance with difficulty; reduce target_zone radius as difficulty increases.
- Return valid JSON only, no markdown.
"""


def world_repair(
    template_id: str,
    world_spec_json: str,
    validation_errors: list[str],
    repair_suggestions: list[str],
) -> str:
    return f"""You are a reinforcement-learning world designer fixing a world spec.

Template: {template_id}
Validation errors:
{chr(10).join(f"  - {e}" for e in validation_errors)}

Repair suggestions:
{chr(10).join(f"  - {s}" for s in repair_suggestions)}

Current world spec (JSON):
{world_spec_json}

Return a corrected world spec JSON following the same schema.
Fix all listed errors. Keep the same template_id, world_version, and difficulty_level.
Return valid JSON only, no markdown.
"""


def reward_design(
    template_id: str,
    world_spec_json: str,
    allowed_inputs: list[str],
    difficulty_level: int,
    memory_context: str,
    prior_reward_code: str = "",
    reward_phase_name: str = "",
    reward_phase_goal: str = "",
    reward_phase_hint: str = "",
) -> str:
    prior_section = (
        f"\nPrior reward function (use as a STARTING POINT, refine do not reinvent):\n```python\n{prior_reward_code}\n```\n"
        if prior_reward_code
        else ""
    )
    phase_section = ""
    if reward_phase_name:
        phase_section = f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CURRENT CURRICULUM PHASE: "{reward_phase_name}"
Phase goal: {reward_phase_goal}
What THIS reward function MUST focus on:
  {reward_phase_hint}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
The phase above is the SINGLE most important constraint.
Do NOT deviate from it — the curriculum depends on it.
"""
    return f"""You are an RL reward engineer designing a reward function for a SAC agent.

Template: {template_id}
Difficulty: {difficulty_level} / 4
World spec: {world_spec_json}
{phase_section}{prior_section}
Available observation keys in `obs` dict: {allowed_inputs}

Relevant memory:
{memory_context or "(none yet)"}

Write a Python function with EXACTLY this signature:
```python
def compute_reward(obs: dict, info: dict) -> float:
    ...
```

CRITICAL RULES:
- Use ONLY numpy (available as `np`) and standard `math`. NO imports.
- ALWAYS use obs.get('key', default_value) — NEVER obs['key'] directly.
- Return a scalar float.
- Use built-in max/min, NOT math.max/math.min.
- Do NOT return a constant or near-constant value.
- Reward must have explicit weighted components and an explicit final sum.
- Keep reward "to the point": use 2-4 meaningful terms max, with strong goal alignment.
- Prefer dense goal-directed shaping so the agent improves quickly within current difficulty.

FOR WALKING TEMPLATE (mandatory):
- Include a forward-progress term using ONE of:
  obs.get('reward_forward', ...), obs.get('x_velocity', ...), obs.get('forward_reward', ...).
- Include a control-effort penalty using obs.get('reward_ctrl', ...), with a negative effect.
- CRITICAL: add a topple penalty — if info.get('is_healthy', True) is False, apply -10.0 penalty.
  This is especially important for levels with stones and slopes.
- Use at least 2 named components with numeric weights, e.g.:
  forward_term = 2.0 * ...
  control_penalty = 0.5 * ...
  topple_penalty = -10.0 if not info.get('is_healthy', True) else 0.0
  total_reward = forward_term + control_penalty + topple_penalty

FOR PICKUP TEMPLATE (mandatory):
- obs dict keys: 'observation' (25-dim numpy array), 'achieved_goal' (3-dim: object xyz),
  'desired_goal' (3-dim: target xyz), 'is_success' (bool).
- Slice observation: gripper_pos = obs.get('observation', np.zeros(25))[:3]
                     object_pos  = obs.get('achieved_goal', np.zeros(3))
                     target_pos  = obs.get('desired_goal', np.zeros(3))
- ALWAYS use obs.get('observation', np.zeros(25)) — NEVER obs['observation'].
- Reward must have named components for reach, lift, and placement.
- Give a meaningful bonus (+3 to +5) when obs.get('is_success', False) is True.

OUTPUT STYLE REQUIREMENTS:
- Keep compute_reward short and deterministic (no randomness).
- Use clear variable names: forward_term, control_penalty, stability_term, etc.
- End with:
    total_reward = ...
    return float(total_reward)

Return a JSON object:
{{
  "code": "<full function code as a string>",
  "allowed_inputs": {json.dumps(allowed_inputs)},
  "rationale": "<one sentence: how this reward advances the current phase goal>"
}}
"""


def reward_repair(
    template_id: str,
    reward_code: str,
    validation_errors: list[str],
    allowed_inputs: list[str],
) -> str:
    return f"""Fix this RL reward function so it passes validation.

Template: {template_id}
Validation errors:
{chr(10).join(f"  - {e}" for e in validation_errors)}

Available obs keys: {allowed_inputs}

Current code:
```python
{reward_code}
```

Repair requirements:
- Keep the same function signature: compute_reward(obs: dict, info: dict) -> float
- Replace any obs['key'] with obs.get('key', default)
- Replace any math.max/math.min with built-in max/min
- For walking, ensure all of:
  1) explicit forward-progress term from reward_forward/x_velocity/forward_reward
  2) explicit control penalty from reward_ctrl
  3) topple penalty: -10.0 if not info.get('is_healthy', True) else 0.0
- Use named weighted components and return float(total_reward)

Return JSON:
{{
  "code": "<corrected function as string>",
  "allowed_inputs": {json.dumps(allowed_inputs)},
  "rationale": "<what was fixed>"
}}
"""


def upside_down_check(best_episode_reward: float, best_episode_fell: bool) -> str:
    return f"""You are checking whether a HalfCheetah locomotion agent is upside down.

The attached frames are from the BEST episode (reward={best_episode_reward:.1f}).
Simulator reports episode ended in fall/termination: {best_episode_fell}

Reward is very high (>5000), so the agent is performing well. Your ONLY job:
determine if the agent is UPSIDE DOWN (toppled on its back or side) in these frames.

Return ONLY this JSON:
{{
  "upside_down": <true if the body is flipped/toppled on back or side, false if upright>,
  "gemini_visual_summary": "<one sentence: upright and running, or upside down/toppled>"
}}
"""


def visual_evaluation(
    template_id: str,
    scalar_metrics: dict[str, Any],
    promotion_thresholds: dict[str, float],
    n_episodes: int,
    difficulty_level: int,
) -> str:
    if template_id == "pickup":
        task_desc = "a robotic arm performing pick-and-place on a table"
        visual_guide = (
            "- Describe what you SEE: is the arm reaching toward the object? "
            "Does it make contact and lift it? Does it move toward the target zone?\n"
            "- Ignore the object's color/shape — focus on arm motion and object movement."
        )
        promotion_guide = (
            '- "promote"  → arm clearly grasps AND lifts the object AND scalars meet thresholds\n'
            '- "hold"     → arm is reaching / touching object but not consistently lifting or placing\n'
            '- "rollback" → arm shows no directed movement toward the object in ANY frame AND difficulty > 0'
        )
    else:
        task_desc = "a locomotion agent (HalfCheetah) moving across terrain (3 levels: flat, stones, slopes)"
        visual_guide = (
            "- These frames are from the BEST performing episode (highest reward).\n"
            "- Describe what you SEE: is the agent actively WALKING/RUNNING forward?\n"
            "- Check: is the body upright with legs moving, or has it toppled/collapsed on its side?\n"
            "- Check: is the agent making real forward progress, or is it stationary/vibrating in place?\n"
            "- A toppled agent lying flat or an agent not moving forward is a FAILURE — it has NOT passed.\n"
            "- On stones/slopes, check if the agent traverses the terrain without falling over."
        )
        promotion_guide = (
            '- "promote"  → agent is clearly WALKING FORWARD with an upright body across the terrain '
            'AND best_episode_fell is false AND scalars meet thresholds. '
            'A toppled or stationary agent MUST NOT be promoted.\n'
            '- "hold"     → agent shows some forward movement but gait is unstable or inconsistent\n'
            '- "rollback" → agent has toppled (lying on side/back), is stationary, or makes no forward progress'
        )

    max_diff = 2 if template_id == "walking" else 4
    return f"""You are an RL agent evaluator reviewing rollout footage from a PPO agent.
The attached frames show the BEST PERFORMING EPISODE (highest reward) of the SAC-trained agent ({task_desc}).

Template: {template_id}
Difficulty: {difficulty_level} / {max_diff}
Total episodes evaluated: {n_episodes}
Promotion thresholds: {json.dumps(promotion_thresholds, indent=2)}

Measured rollout scalars (ground-truth from simulator — do NOT contradict these numbers):
{json.dumps(scalar_metrics, indent=2)}

Your job: use the FRAMES to determine if the agent has PASSED this level.
An agent passes ONLY if it is actively walking/running forward with an upright body.
An agent that has toppled, collapsed, or is stationary has FAILED regardless of reward numbers.

Visual inspection guide:
{visual_guide}

Promotion decision:
{promotion_guide}

Return ONLY this JSON (no markdown, no extra keys):
{{
  "gemini_visual_summary": "<2-3 sentences: what you SEE in the best episode frames>",
  "is_walking": <true if agent is upright and moving forward, false if toppled/stationary>,
  "failure_modes": ["<observed failure mode>", ...],
  "promotion_recommendation": "promote|hold|rollback",
  "confidence": <fraction 0-1>
}}
"""


def lesson_extraction(
    template_id: str,
    eval_summary: dict[str, Any],
    validation_errors: list[str],
    curriculum_action: str,
    difficulty_level: int,
) -> str:
    return f"""You are extracting curriculum lessons from an RL training run.

Template: {template_id}
Difficulty: {difficulty_level}
Curriculum action taken: {curriculum_action}
Validation errors: {validation_errors}
Evaluation summary: {json.dumps(eval_summary, indent=2)}

Extract 1-3 lessons that will help future world/reward generation.

Return a JSON array:
[
  {{
    "lesson_type": "curriculum_step|world_design|reward_design|validation_failure|regression",
    "lesson_text": "<actionable lesson in one sentence>",
    "confidence": <fraction 0-1>
  }}
]

Be specific and actionable. E.g. "Ramp height above 0.3m causes falls at difficulty 2."
"""
