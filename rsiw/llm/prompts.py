"""All Gemini prompt templates. Each returns a str prompt ready to send."""

from __future__ import annotations

import json
from typing import Any


WORLD_ARTIFACT_GRAMMAR = {
    "walking": {
        "allowed_types": ["flat_patch", "bumpy_patch", "ramp", "step", "stairs", "narrow_passage", "gap"],
        "type_params": {
            "flat_patch": {"length": "float 2-20"},
            "bumpy_patch": {"length": "float 2-15", "amplitude": "float 0.01-0.08"},
            "ramp": {"length": "float 1-4", "height": "float 0.1-0.4"},
            "step": {"height": "float 0.02-0.12", "x_pos": "float 2-20"},
            "stairs": {"count": "int 2-6", "step_height": "float 0.02-0.08", "step_depth": "float 0.3-0.6"},
            "narrow_passage": {"width": "float 0.5-1.2", "length": "float 1-4"},
            "gap": {"width": "float 0.15-0.35"},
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
    return f"""You are a reinforcement-learning world designer.
Design a MuJoCo-compatible world for the '{template_id}' task template.

Difficulty level: {difficulty_level} / 4  (0=easiest, 4=hardest)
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
- Match difficulty to the curriculum goal (difficulty 0 = very easy, difficulty 4 = very hard).
- For walking: place the FIRST non-flat terrain artifact very close to spawn
  (x in [0.5, 2.0]). Do NOT start challenges far away.
- For walking: keep artifacts on the main path near y=0, and increase x gradually.
- For walking: if world_version > 0, you MUST include at least one non-flat artifact
  (bumpy_patch/ramp/step/stairs/narrow_passage/gap). Flat-only worlds are invalid.
- For walking: terrain changes must be significant and on the main path, not tiny corner tweaks.
  Example minimums: bumpy_patch length>=8 and amplitude>=0.02 OR ramp height>=0.12.
- For pickup: always include table_scene AND object_set AND target_zone.
- For pickup: the object_set MUST specify shape (cube|cylinder|sphere), color (red|blue|green|yellow|purple|orange),
  size (small|medium|large), and position_mode (center|varied|random).
- For pickup: vary the object appearance with difficulty (e.g. difficulty 0 → red cube medium,
  difficulty 1 → blue cube, difficulty 2 → green cylinder, difficulty 3-4 → small sphere).
- For pickup: reduce target_zone radius as difficulty increases (0.18 at diff 0, down to 0.05 at diff 4).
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
    return f"""You are an RL reward engineer designing a reward function for a PPO agent.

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
- Use at least 2 named components with numeric weights, e.g.:
  forward_term = 2.0 * ...
  control_penalty = 0.5 * ...
  total_reward = forward_term + control_penalty + ...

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
- For walking, ensure both:
  1) explicit forward-progress term from reward_forward/x_velocity/forward_reward
  2) explicit control penalty from reward_ctrl
- Use named weighted components and return float(total_reward)

Return JSON:
{{
  "code": "<corrected function as string>",
  "allowed_inputs": {json.dumps(allowed_inputs)},
  "rationale": "<what was fixed>"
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
        task_desc = "a locomotion agent (HalfCheetah) moving across terrain"
        visual_guide = (
            "- Describe what you SEE: posture, forward movement, gait quality, falls.\n"
            "- Note whether the body is upright and moving forward or collapsed on the ground."
        )
        promotion_guide = (
            '- "promote"  → agent visually walks forward with an upright body AND scalars meet thresholds\n'
            '- "hold"     → agent is upright / partially moving / gait improving — continue training\n'
            '- "rollback" → agent\'s torso is flat on the ground in EVERY frame AND difficulty > 0'
        )

    return f"""You are an RL agent evaluator reviewing rollout footage from a PPO agent.
The attached frames show the agent ({task_desc}) during evaluation episodes.

Template: {template_id}
Difficulty: {difficulty_level} / 4
Episodes: {n_episodes}
Promotion thresholds: {json.dumps(promotion_thresholds, indent=2)}

Measured rollout scalars (ground-truth from simulator — do NOT contradict these numbers):
{json.dumps(scalar_metrics, indent=2)}

Your job: use the FRAMES to provide a qualitative description and a promotion recommendation.
Do NOT output numbers — the simulator already measured those accurately.

Visual inspection guide:
{visual_guide}

Promotion guide:
{promotion_guide}

Return ONLY this JSON (no markdown, no extra keys):
{{
  "gemini_visual_summary": "<2-3 sentences describing what you SEE>",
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
