"""Full staged validation pipeline for world specs and reward functions."""

from __future__ import annotations

import ast
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from .models import RewardSpec, ValidationReport, WorldSpec
from .templates import TaskTemplate

log = logging.getLogger(__name__)

# ── Reward validation ──────────────────────────────────────────────────────────

_FORBIDDEN_NODES = {ast.Import, ast.ImportFrom, ast.Delete, ast.Global, ast.Nonlocal}
_REQUIRED_SIGNALS = {
    "walking": {"obs", "info"},
    "pickup": {"obs", "info"},
}


def validate_reward(template: TaskTemplate, reward_spec: RewardSpec) -> ValidationReport:
    errors: list[str] = []
    warnings: list[str] = []
    suggestions: list[str] = []

    # 1. Syntax check
    try:
        tree = ast.parse(reward_spec.code)
    except SyntaxError as exc:
        return ValidationReport(
            is_valid=False,
            stage="reward_syntax",
            errors=[f"SyntaxError: {exc}"],
            repair_suggestions=["Fix the Python syntax error in compute_reward."],
        )

    # 2. Forbidden constructs
    for node in ast.walk(tree):
        if type(node) in _FORBIDDEN_NODES:
            errors.append(f"Forbidden AST node: {type(node).__name__}")
            suggestions.append(f"Remove {type(node).__name__} from reward function.")

    # 3. Signature check
    fn_defs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "compute_reward"]
    if not fn_defs:
        errors.append("compute_reward function not found")
        suggestions.append("Define a function named `compute_reward(obs, info) -> float`.")
    else:
        args = [a.arg for a in fn_defs[0].args.args]
        if "obs" not in args or "info" not in args:
            warnings.append(f"Expected args (obs, info), got {args}")

    # 4. Return check — must have at least one return statement
    if fn_defs:
        has_return = any(isinstance(n, ast.Return) for n in ast.walk(fn_defs[0]))
        if not has_return:
            errors.append("compute_reward has no return statement")
            suggestions.append("Add `return <float>` to compute_reward.")

    # 5. Dangerous calls (exec, eval, open, __import__)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("exec", "eval", "open", "__import__", "compile"):
                errors.append(f"Dangerous call: {node.func.id}()")
                suggestions.append(f"Remove {node.func.id}() from reward function.")

    # 6. Semantic checks for reward quality (template-specific)
    code_lower = reward_spec.code.lower()
    if ".get(" not in code_lower:
        errors.append("Reward function must use obs.get(...) for safe key access")
        suggestions.append("Replace direct dictionary indexing with obs.get('key', default).")

    if template.template_id == "walking":
        has_forward_term = any(
            token in code_lower for token in ("reward_forward", "x_velocity", "forward_reward")
        )
        if not has_forward_term:
            errors.append("Walking reward missing explicit forward-progress term")
            suggestions.append("Add forward term from reward_forward/x_velocity/forward_reward.")

        has_control_term = any(
            token in code_lower for token in ("reward_ctrl", "ctrl_cost", "control_penalty", "control_cost")
        )
        if not has_control_term:
            errors.append("Walking reward missing control-effort penalty term")
            suggestions.append("Add control penalty term using reward_ctrl.")

        has_topple_penalty = "is_healthy" in code_lower or "topple" in code_lower
        if not has_topple_penalty:
            warnings.append("Walking reward should include a topple penalty via info.get('is_healthy')")
            suggestions.append("Add: topple_penalty = -10.0 if not info.get('is_healthy', True) else 0.0")

        has_named_total = "total_reward" in code_lower
        if not has_named_total:
            warnings.append("Reward function does not define an explicit total_reward component")
            suggestions.append("Use named weighted components and a final total_reward sum.")

    is_valid = len(errors) == 0
    return ValidationReport(
        is_valid=is_valid,
        stage="reward_code" if is_valid else "reward_syntax",
        errors=errors,
        warnings=warnings,
        repair_suggestions=suggestions,
    )


# ── World validation ────────────────────────────────────────────────────────────

def validate_world(template: TaskTemplate, world_spec: WorldSpec, built_path: str | None = None) -> ValidationReport:
    """Staged world validation: schema → bounds → compile → smoke → template checks."""
    errors: list[str] = []
    warnings: list[str] = []
    suggestions: list[str] = []

    # Stage 1: schema
    # Walking difficulty-0 uses only MuJoCo's built-in floor — no artifacts needed.
    is_flat_walking = (
        world_spec.template_id == "walking" and world_spec.difficulty_level == 0
    )
    if not world_spec.artifacts and not is_flat_walking:
        errors.append("World spec has no artifacts")
        suggestions.append("Add at least one artifact to the world spec.")
        return _report("world_schema", errors, warnings, suggestions)

    if world_spec.template_id != template.template_id:
        errors.append(f"template_id mismatch: spec={world_spec.template_id} vs template={template.template_id}")
        suggestions.append("Ensure template_id in world spec matches the task template.")

    if errors:
        return _report("world_schema", errors, warnings, suggestions)

    # Stage 2: parameter bounds
    _check_artifact_bounds(template, world_spec.artifacts, errors, warnings, suggestions)
    if errors:
        return _report("world_bounds", errors, warnings, suggestions)

    # Stage 3: compile / load validation
    if built_path:
        stage, errs, suggs = _validate_built_artifact(template.template_id, built_path)
        errors.extend(errs)
        suggestions.extend(suggs)
        if errors:
            return _report(stage, errors, warnings, suggestions)

        # Stage 4: MuJoCo smoke test (walking only)
        if template.template_id == "walking":
            smoke_errs, smoke_suggs = _smoke_test_walking(built_path)
            errors.extend(smoke_errs)
            suggestions.extend(smoke_suggs)
            if errors:
                return _report("world_smoke", errors, warnings, suggestions)

    # Stage 5: template-specific feasibility
    if template.template_id == "walking":
        _check_walking_feasibility(world_spec, errors, warnings, suggestions)
    else:
        _check_pickup_feasibility(world_spec, errors, warnings, suggestions)

    stage = "world_feasibility" if errors else "world_valid"
    return _report(stage, errors, warnings, suggestions)


def _check_artifact_bounds(
    template: TaskTemplate,
    artifacts: list[Any],
    errors: list[str],
    warnings: list[str],
    suggestions: list[str],
) -> None:
    bounds = template.artifact_bounds
    for art in artifacts:
        art_bounds = bounds.get(art.type, {})
        for param, (lo, hi) in art_bounds.items():
            val = art.params.get(param)
            if val is None:
                continue
            if isinstance(val, (int, float)):
                if val < lo:
                    errors.append(f"{art.type}.{param}={val} below minimum {lo}")
                    suggestions.append(f"Increase {art.type}.{param} to at least {lo}.")
                elif val > hi:
                    errors.append(f"{art.type}.{param}={val} above maximum {hi}")
                    suggestions.append(f"Decrease {art.type}.{param} to at most {hi}.")


def _validate_built_artifact(template_id: str, built_path: str) -> tuple[str, list[str], list[str]]:
    path = Path(built_path)
    if not path.exists():
        return "world_compile", [f"Built artifact not found: {built_path}"], ["Rerun world_builder.build_world()."]

    if template_id == "walking":
        # Try parsing as XML
        try:
            import xml.etree.ElementTree as ET
            ET.parse(built_path)
        except Exception as exc:
            return "world_compile", [f"XML parse error: {exc}"], ["Fix the MJCF XML structure."]
    else:
        # Try parsing as JSON
        try:
            json.loads(path.read_text())
        except Exception as exc:
            return "world_compile", [f"JSON parse error: {exc}"], ["Fix the pickup config JSON."]

    return "world_compile", [], []


def _smoke_test_walking(xml_path: str) -> tuple[list[str], list[str]]:
    """Load the MJCF in MuJoCo and run 10 random steps."""
    try:
        import mujoco  # noqa: PLC0415
        model = mujoco.MjModel.from_xml_path(xml_path)
        data = mujoco.MjData(model)
        mujoco.mj_resetData(model, data)
        rng = np.random.default_rng(0)
        for _ in range(10):
            data.ctrl[:] = rng.uniform(-0.5, 0.5, model.nu)
            mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all():
            return ["Simulation diverged during smoke test"], ["Reduce terrain heights or complexity."]
    except Exception as exc:
        return [f"MuJoCo load/smoke failed: {exc}"], [
            "Check MJCF XML for invalid elements or parameters."
        ]
    return [], []


def _check_walking_feasibility(
    world_spec: WorldSpec,
    errors: list[str],
    warnings: list[str],
    suggestions: list[str],
) -> None:
    diff = world_spec.difficulty_level

    # Level 1 must have bumpy_patch (stones)
    if diff == 1 and not any(a.type == "bumpy_patch" for a in world_spec.artifacts):
        errors.append("Level 1 (stones) requires at least one bumpy_patch artifact")
        suggestions.append("Add a bumpy_patch with length >= 8 and amplitude 0.02-0.04.")

    # Level 2 must have ramp (slopes)
    if diff >= 2 and not any(a.type == "ramp" for a in world_spec.artifacts):
        errors.append("Level 2 (slopes) requires at least one ramp artifact")
        suggestions.append("Add a ramp with length 2-4 and height 0.15-0.25.")

    for art in world_spec.artifacts:
        if art.type == "ramp":
            height = float(art.params.get("height", 0.2))
            length = float(art.params.get("length", 2.0))
            if length > 0 and height / length > 0.25:
                errors.append(f"Ramp grade {height / length:.2f} > 0.25 — too steep")
                suggestions.append(f"Reduce ramp height to {length * 0.25:.2f} or increase length.")


def _check_pickup_feasibility(
    world_spec: WorldSpec,
    errors: list[str],
    warnings: list[str],
    suggestions: list[str],
) -> None:
    has_table = any(a.type == "table_scene" for a in world_spec.artifacts)
    has_object = any(a.type == "object_set" for a in world_spec.artifacts)
    has_target = any(a.type == "target_zone" for a in world_spec.artifacts)

    if not has_table:
        warnings.append("No table_scene artifact — using default table")
    if not has_object:
        errors.append("No object_set artifact — nothing to pick up")
        suggestions.append("Add an object_set artifact.")
    if not has_target:
        errors.append("No target_zone artifact — no placement goal")
        suggestions.append("Add a target_zone artifact.")

    for art in world_spec.artifacts:
        if art.type == "target_zone":
            r = art.params.get("radius", 0.05)
            if r < 0.03:
                errors.append(f"target_zone radius {r} < 0.03 — unachievable precision")
                suggestions.append("Increase target_zone radius to >= 0.03.")


def _report(
    stage: str,
    errors: list[str],
    warnings: list[str],
    suggestions: list[str],
) -> ValidationReport:
    return ValidationReport(
        is_valid=len(errors) == 0,
        stage=stage,
        errors=errors,
        warnings=warnings,
        repair_suggestions=suggestions,
    )
