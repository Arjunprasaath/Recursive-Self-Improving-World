"""Main orchestration loop with real backends, repair loops, and curriculum gating."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .config import Settings, load_settings
from .curriculum_manager import decide_next_step
from .events import bus as _bus
from .lesson_extractor import LessonExtractor
from .memory import MemoryStore
from .models import RewardSpec, WorldSpec
from .retriever import MemoryRetriever
from .template_registry import select_template
from .templates import TaskTemplate
from .validator import validate_reward, validate_world
from .world_builder import build_world
from .world_generator import WorldGenerator
from ._console import banner, phase, substep, ok, warn, error, metric_row, decision_box

log = logging.getLogger(__name__)

_TOTAL_PHASES = 7  # per generation: world, world-validate, reward, reward-validate, train, eval, decide


def _make_llm_client(settings: Settings):
    try:
        from .llm.client import LLMClient  # noqa: PLC0415
        return LLMClient(settings)
    except Exception as exc:
        warn(f"LLM client unavailable ({exc}) — running in heuristic-only mode")
        return None


def _repair_world(
    generator: WorldGenerator,
    template: TaskTemplate,
    bad_spec: WorldSpec,
    validation: Any,
    world_version: int,
    memory_context: str,
    settings: Settings,
) -> tuple[WorldSpec, Any]:
    spec = bad_spec
    report = validation
    for attempt in range(settings.max_world_repair_attempts):
        substep(f"World repair attempt {attempt + 1}/{settings.max_world_repair_attempts}: {'; '.join(report.errors[:2])}")
        if generator._llm is not None:
            try:
                from .llm import prompts as P  # noqa: PLC0415
                from .llm.parsers import parse_world_spec  # noqa: PLC0415
                prompt = P.world_repair(
                    template_id=template.template_id,
                    world_spec_json=json.dumps(spec.to_dict()),
                    validation_errors=report.errors,
                    repair_suggestions=report.repair_suggestions,
                )
                raw = generator._llm.generate_json(prompt)
                spec = parse_world_spec(raw, world_version)
            except Exception as exc:
                warn(f"LLM world repair failed ({exc}); using heuristic fallback")
                spec = generator.generate("", template, max(0, spec.difficulty_level - 1), world_version, memory_context)
        else:
            spec = generator.generate("", template, max(0, spec.difficulty_level - 1), world_version, memory_context)
        built = build_world(spec, Path(settings.data_dir))
        report = validate_world(template, spec, built)
        if report.is_valid:
            ok("World repaired successfully")
            return spec, report
    return spec, report


def _repair_reward(
    template: TaskTemplate,
    bad_spec: RewardSpec,
    validation: Any,
    world_spec: WorldSpec,
    settings: Settings,
    llm_client: Any,
) -> tuple[RewardSpec, Any]:
    from .reward_generator import RewardGenerator  # noqa: PLC0415

    spec = bad_spec
    report = validation
    generator = RewardGenerator(llm_client)

    for attempt in range(settings.max_reward_repair_attempts):
        substep(f"Reward repair attempt {attempt + 1}/{settings.max_reward_repair_attempts}: {'; '.join(report.errors[:2])}")
        if llm_client is not None:
            try:
                from .llm import prompts as P  # noqa: PLC0415
                from .llm.parsers import parse_reward_spec  # noqa: PLC0415
                prompt = P.reward_repair(
                    template_id=template.template_id,
                    reward_code=spec.code,
                    validation_errors=report.errors,
                    allowed_inputs=template.allowed_reward_inputs,
                )
                raw = llm_client.generate_json(prompt)
                spec = parse_reward_spec(raw, spec.reward_version)
            except Exception as exc:
                warn(f"LLM reward repair failed ({exc}); using heuristic")
                spec = generator._heuristic_generate(template, spec.reward_version)
        else:
            spec = generator._heuristic_generate(template, spec.reward_version)
        report = validate_reward(template, spec)
        if report.is_valid:
            ok("Reward repaired successfully")
            return spec, report
    return spec, report


def run_task(task_request: str, project_root: Path | None = None) -> dict[str, Any]:
    import warnings  # noqa: PLC0415
    warnings.filterwarnings("ignore", message=".*quota project.*")
    warnings.filterwarnings("ignore", message=".*Monitor wrapper.*")
    warnings.filterwarnings("ignore", message=".*Overwriting existing videos.*")
    logging.basicConfig(
        level=logging.WARNING,  # suppress noisy library logs; we use print for our own output
        format="%(levelname)s %(name)s: %(message)s",
    )

    settings = load_settings(project_root)
    llm_client = _make_llm_client(settings)
    store = MemoryStore(settings)
    retriever = MemoryRetriever(store)

    from .reward_generator import RewardGenerator  # noqa: PLC0415
    from .trainer import train_policy  # noqa: PLC0415
    from .evaluator import evaluate_policy  # noqa: PLC0415

    generator = WorldGenerator(llm_client)
    reward_generator = RewardGenerator(llm_client)
    lesson_extractor = LessonExtractor(llm_client)

    template = select_template(task_request)
    task_run = store.start_task_run(task_request, template.template_id)

    llm_label = "vertex_ai" if (llm_client and settings.use_vertexai) else ("ai_studio" if llm_client else "heuristic")
    print(f"\n  Task      : {task_request}")
    print(f"  Template  : {template.template_id}")
    print(f"  LLM mode  : {llm_label}")
    print(f"  Memory    : {store.mode} ({settings.mongo_uri if store.mode == 'mongo' else settings.data_dir / 'memory'})")
    print(f"  Timesteps : {settings.ppo_total_timesteps:,} per training run")
    print(f"  SAC dev   : {settings.ppo_device}")
    print(f"  Run ID    : {task_run.task_run_id}")

    difficulty_level = 0
    reward_version = 1
    checkpoint_path: str | None = None
    world_version = 0
    latest_issue: str | None = None
    reward_phase_idx = 0  # index into template.reward_phases
    # Consecutive bad runs at same difficulty; repeated failures trigger rollback.
    bad_run_streak = 0
    prior_reward_code: str = retriever.get_prior_reward_code(template.template_id)
    iterations: list[dict[str, Any]] = []
    max_gens = settings.max_world_generations
    # Keep world fixed while difficulty is unchanged.
    active_world_spec: WorldSpec | None = None
    active_world_path: str | None = None
    active_world_difficulty: int | None = None

    current_phase_obj = template.get_phase(reward_phase_idx)
    if current_phase_obj:
        print(f"  Phase     : [{reward_phase_idx + 1}/{len(template.reward_phases)}] {current_phase_obj.name} — {current_phase_obj.goal}")

    max_difficulty = 2 if template.template_id == "walking" else 4

    # Emit run_start so the UI knows the pipeline has begun
    _bus.emit_run_start(
        task=task_request,
        template_id=template.template_id,
        llm_mode=llm_label,
        max_gens=max_gens,
        max_difficulty=max_difficulty,
    )

    for gen_num in range(max_gens):
        banner(gen_num + 1, max_gens, difficulty_level, max_difficulty, template.template_id)
        memory_context = retriever.build_memory_context(
            task_run.task_run_id, template, latest_issue=latest_issue
        )

        # ── Phase 1: World Design ─────────────────────────────────────────────
        phase(1, _TOTAL_PHASES, "🌍", "World Design")
        current_phase_obj = template.get_phase(reward_phase_idx)
        regenerate_world = (
            active_world_spec is None
            or active_world_path is None
            or active_world_difficulty != difficulty_level
        )
        if regenerate_world:
            substep(f"Asking Gemini to design world v{world_version} (difficulty {difficulty_level}/4)...")
            world_spec = generator.generate(
                task_request=task_request,
                template=template,
                difficulty_level=difficulty_level,
                world_version=world_version,
                memory_context=memory_context,
                reward_phase_name=current_phase_obj.name if current_phase_obj else "",
                world_phase_hint=current_phase_obj.world_hint if current_phase_obj else "",
            )
            world_version += 1
            ok(f"Goal: {world_spec.curriculum_goal}")
            substep(f"Artifacts: {', '.join(f'{a.type}({a.params})' for a in world_spec.artifacts)}")
            # Emit detailed world design data to the UI
            _bus.emit_phase_output(
                gen_num + 1, difficulty_level, 1, "World Design",
                world_spec=world_spec.to_dict(),
                reused=False,
            )
        else:
            world_spec = active_world_spec
            ok(f"Reusing world v{world_spec.world_version} at difficulty {difficulty_level} (no world changes within level)")
            substep(f"Artifacts: {', '.join(f'{a.type}({a.params})' for a in world_spec.artifacts)}")
            _bus.emit_phase_output(
                gen_num + 1, difficulty_level, 1, "World Design",
                world_spec=world_spec.to_dict(),
                reused=True,
            )

        # ── Phase 2: World Validation ─────────────────────────────────────────
        phase(2, _TOTAL_PHASES, "🔍", "World Validation")
        if regenerate_world:
            built_world_path = build_world(world_spec, settings.data_dir)
            world_validation = validate_world(template, world_spec, built_world_path)
        else:
            built_world_path = active_world_path
            world_validation = validate_world(template, world_spec, built_world_path)

        if not world_validation.is_valid:
            warn(f"World invalid at stage '{world_validation.stage}': {'; '.join(world_validation.errors)}")
            world_spec, world_validation = _repair_world(
                generator, template, world_spec, world_validation,
                world_version, memory_context, settings,
            )
            if not world_validation.is_valid:
                error("World still invalid after all repair attempts — skipping generation")
                _bus.emit_phase_complete(gen_num + 1, difficulty_level, 2, "World Validation",
                                         success=False, summary="Failed after all repair attempts")
                store.insert("world_versions", {
                    "task_run_id": task_run.task_run_id, "template_id": template.template_id,
                    "world_version": world_spec.world_version, "difficulty_level": world_spec.difficulty_level,
                    "world_spec": world_spec.to_dict(), "validation_status": False,
                    "validation_report": world_validation.to_dict(),
                })
                latest_issue = "world_validation_failed"
                difficulty_level = max(0, difficulty_level - 1)
                continue

        if regenerate_world:
            built_world_path = build_world(world_spec, settings.data_dir)
        ok(f"World valid  |  artifact: {built_world_path}")
        if world_validation.warnings:
            substep(f"Warnings: {'; '.join(world_validation.warnings)}")

        _bus.emit_phase_output(
            gen_num + 1, difficulty_level, 2, "World Validation",
            validation=world_validation.to_dict(),
            built_world_path=str(built_world_path),
        )
        _bus.emit_phase_complete(gen_num + 1, difficulty_level, 2, "World Validation",
                                  success=True, summary=f"Valid at stage '{world_validation.stage}'")

        if regenerate_world:
            store.insert("world_versions", {
                "task_run_id": task_run.task_run_id, "template_id": template.template_id,
                "world_version": world_spec.world_version, "difficulty_level": world_spec.difficulty_level,
                "built_world_path": built_world_path, "world_spec": world_spec.to_dict(),
                "validation_status": True, "validation_report": world_validation.to_dict(),
            })
            active_world_spec = world_spec
            active_world_path = built_world_path
            active_world_difficulty = difficulty_level

        # ── Phase 3: Reward Design ────────────────────────────────────────────
        phase(3, _TOTAL_PHASES, "🎯", "Reward Design")
        current_phase_obj = template.get_phase(reward_phase_idx)
        if current_phase_obj:
            substep(f"Phase [{reward_phase_idx + 1}/{len(template.reward_phases)}]: {current_phase_obj.name} — {current_phase_obj.goal}")
        substep("Asking Gemini to write reward function...")
        reward_spec = reward_generator.generate(
            template=template, world_spec=world_spec, reward_version=reward_version,
            difficulty_level=difficulty_level, memory_context=memory_context,
            prior_reward_code=prior_reward_code, reward_phase_idx=reward_phase_idx,
        )
        ok(f"Reward v{reward_spec.reward_version}  |  {reward_spec.rationale[:80]}")
        _bus.emit_phase_output(
            gen_num + 1, difficulty_level, 3, "Reward Design",
            reward_spec=reward_spec.to_dict(),
        )

        # ── Phase 4: Reward Validation ────────────────────────────────────────
        phase(4, _TOTAL_PHASES, "🔍", "Reward Validation")
        reward_validation = validate_reward(template, reward_spec)

        if not reward_validation.is_valid:
            warn(f"Reward invalid: {'; '.join(reward_validation.errors)}")
            reward_spec, reward_validation = _repair_reward(
                template, reward_spec, reward_validation, world_spec, settings, llm_client
            )

        store.insert("reward_versions", {
            "task_run_id": task_run.task_run_id, "template_id": template.template_id,
            "world_version": world_spec.world_version, "reward_version": reward_spec.reward_version,
            "reward_spec": reward_spec.to_dict(), "validation_status": reward_validation.is_valid,
            "validation_report": reward_validation.to_dict(),
        })

        if not reward_validation.is_valid:
            error("Reward still invalid after all repair attempts — skipping training this generation")
            _bus.emit_phase_complete(gen_num + 1, difficulty_level, 4, "Reward Validation",
                                      success=False, summary="Failed after all repair attempts")
            latest_issue = "reward_validation_failed"
            reward_version += 1
            continue

        ok("Reward passed validation")
        _bus.emit_phase_output(
            gen_num + 1, difficulty_level, 4, "Reward Validation",
            validation=reward_validation.to_dict(),
        )
        _bus.emit_phase_complete(gen_num + 1, difficulty_level, 4, "Reward Validation",
                                  success=True, summary="Passed all AST checks")

        # ── Phase 5: SAC Training ─────────────────────────────────────────────
        phase(5, _TOTAL_PHASES, "🏋", "SAC Training")
        checkpoint_label = f"resuming from {checkpoint_path}" if checkpoint_path else "fresh model"
        substep(
            f"{settings.ppo_total_timesteps:,} timesteps  |  1 env (SAC off-policy)  |  "
            f"device={settings.ppo_device}  |  {checkpoint_label}"
        )
        _bus.emit_phase_output(
            gen_num + 1, difficulty_level, 5, "SAC Training",
            total_timesteps=settings.ppo_total_timesteps,
            device=settings.ppo_device,
            checkpoint_label=checkpoint_label,
        )
        try:
            training_result = train_policy(
                template=template, world_spec=world_spec, reward_spec=reward_spec,
                built_world_path=built_world_path, settings=settings,
                checkpoint_in=checkpoint_path if template.is_checkpoint_compatible(template.template_id) else None,
                gen_num=gen_num + 1,
                difficulty_level=difficulty_level,
            )
        except Exception as exc:
            error(f"Training failed: {exc}")
            _bus.emit_phase_complete(gen_num + 1, difficulty_level, 5, "SAC Training",
                                      success=False, summary=str(exc))
            latest_issue = f"training_failed: {exc}"
            reward_version += 1
            continue

        ok(f"Training complete  |  mean_reward={training_result.metrics.get('mean_reward', 0):.2f}")
        substep(f"Checkpoint → {training_result.checkpoint_out}")
        _bus.emit_phase_complete(
            gen_num + 1, difficulty_level, 5, "SAC Training",
            success=True,
            summary=f"mean_reward={training_result.metrics.get('mean_reward', 0):.2f}  checkpoint={training_result.checkpoint_out}",
        )
        store.insert("training_runs", {
            "task_run_id": task_run.task_run_id, "template_id": template.template_id,
            "world_version": world_spec.world_version, "reward_version": reward_spec.reward_version,
            "built_world_path": built_world_path, **training_result.to_dict(),
        })

        # ── Phase 6: Evaluation ───────────────────────────────────────────────
        phase(6, _TOTAL_PHASES, "📊", "Evaluation")
        substep(f"Running {settings.eval_episodes} deterministic episodes + visual eval via Gemini...")
        try:
            evaluation = evaluate_policy(
                template=template, world_spec=world_spec, reward_spec=reward_spec,
                training_result=training_result, built_world_path=built_world_path,
                settings=settings, llm_client=llm_client,
                gen_num=gen_num + 1,
                difficulty_level=difficulty_level,
            )
        except Exception as exc:
            error(f"Evaluation failed: {exc}")
            _bus.emit_phase_complete(gen_num + 1, difficulty_level, 6, "Evaluation",
                                      success=False, summary=str(exc))
            latest_issue = f"evaluation_failed: {exc}"
            reward_version += 1
            continue

        metric_row(
            success_rate=evaluation.success_rate,
            **{k: round(v, 3) for k, v in evaluation.metrics.items()},
        )
        if evaluation.gemini_visual_summary:
            substep(f'Gemini: "{evaluation.gemini_visual_summary[:120]}"')

        _bus.emit_phase_output(
            gen_num + 1, difficulty_level, 6, "Evaluation",
            evaluation=evaluation.to_dict(),
        )
        _bus.emit_phase_complete(
            gen_num + 1, difficulty_level, 6, "Evaluation",
            success=True,
            summary=f"success_rate={evaluation.success_rate:.2f}  gemini={evaluation.gemini_visual_summary[:60]}",
        )

        store.insert("evaluations", {
            "task_run_id": task_run.task_run_id,
            "template_id": template.template_id,
            **evaluation.to_dict(),
        })

        # ── Phase 7: Lessons + Curriculum Decision ────────────────────────────
        phase(7, _TOTAL_PHASES, "📚", "Lessons & Curriculum Decision")

        # Check if the current reward phase's advancement metric is met.
        current_phase_obj = template.get_phase(reward_phase_idx)
        if current_phase_obj:
            adv_metric = current_phase_obj.advancement_metric
            adv_val = evaluation.metrics.get(adv_metric, evaluation.success_rate)
            phase_met = adv_val >= current_phase_obj.advancement_threshold
            if not phase_met and adv_metric == "stability_score" and template.template_id == "walking":
                # Walking only: also accept based on fall_rate (0 falls + upright = stable)
                phase_met = (evaluation.metrics.get("fall_rate", 1.0) == 0.0
                             and evaluation.metrics.get("forward_distance", 0.0) >= 0.2)
            next_phase_obj = template.get_phase(reward_phase_idx + 1)
            if phase_met and next_phase_obj is not None:
                ok(f"Phase '{current_phase_obj.name}' complete ({adv_metric}={adv_val:.2f} ≥ {current_phase_obj.advancement_threshold})")
                reward_phase_idx += 1
                substep(f"→ Advancing to phase [{reward_phase_idx + 1}/{len(template.reward_phases)}]: {next_phase_obj.name} — {next_phase_obj.goal}")
            elif phase_met and next_phase_obj is None:
                ok(f"All reward phases complete — ready to promote difficulty")

        decision = decide_next_step(template, evaluation, world_validation, difficulty_level)
        mean_reward = evaluation.metrics.get("mean_reward", 0.0)
        if template.template_id == "pickup":
            grasp_rate = evaluation.metrics.get("grasp_rate", 0.0)
            clearly_bad = (
                evaluation.promotion_recommendation == "rollback"
                or (grasp_rate < 0.05 and mean_reward < -1.0)
                or (evaluation.success_rate < 0.05 and mean_reward < 0.0)
            )
        else:
            forward_distance = evaluation.metrics.get("forward_distance", 0.0)
            clearly_bad = (
                evaluation.promotion_recommendation == "rollback"
                or evaluation.metrics.get("fall_rate", 0.0) > 0.85
                or (forward_distance < 0.3 and mean_reward <= 0.0)
            )
        if clearly_bad:
            bad_run_streak += 1
        else:
            bad_run_streak = 0
        if bad_run_streak >= 2 and difficulty_level > 0:
            decision.action = "rollback_or_simplify"
            decision.reason = "repeated failures at this difficulty; stepping back for recovery"
            decision.target_difficulty = difficulty_level - 1
            bad_run_streak = 0
            warn("Repeated bad runs detected — forcing difficulty rollback.")
        lessons = lesson_extractor.extract(
            template_id=template.template_id, evaluation=evaluation, validation=world_validation,
            curriculum_action=decision.action, difficulty_level=difficulty_level,
        )
        for lesson in lessons:
            store.insert("lessons", lesson)
        store.insert("curriculum_events", {
            "task_run_id": task_run.task_run_id, "template_id": template.template_id,
            "world_version": world_spec.world_version, **decision.to_dict(),
        })

        if lessons:
            substep(f"Extracted {len(lessons)} lesson(s):")
            for l in lessons:
                substep(f"  [{l.lesson_type}] {l.lesson_text}")

        decision_box(decision.action, decision.reason, decision.target_difficulty)

        _bus.emit_generation_complete(
            gen=gen_num + 1,
            difficulty=difficulty_level,
            decision=decision.to_dict(),
            lessons=[l.to_dict() for l in lessons],
        )

        iterations.append({
            "world": world_spec.to_dict(), "world_validation": world_validation.to_dict(),
            "built_world_path": built_world_path, "reward": reward_spec.to_dict(),
            "reward_validation": reward_validation.to_dict(), "training": training_result.to_dict(),
            "evaluation": evaluation.to_dict(), "lessons": [l.to_dict() for l in lessons],
            "decision": decision.to_dict(),
        })

        # Carry the best checkpoint forward every generation.
        next_difficulty = decision.target_difficulty
        checkpoint_path = training_result.checkpoint_out
        prior_reward_code = reward_spec.code

        latest_issue = None
        reward_version += 1
        if next_difficulty != difficulty_level:
            bad_run_streak = 0
        difficulty_level = next_difficulty

        if difficulty_level > max_difficulty:
            print("\n  Reached maximum difficulty — stopping.\n")
            break

    print(f"\n  Done.  {len(iterations)} complete iteration(s).  Run ID: {task_run.task_run_id}\n")
    _bus.emit_run_complete(total_iterations=len(iterations), run_id=task_run.task_run_id)
    return {
        "task_run": task_run.to_dict(),
        "template_id": template.template_id,
        "iterations": iterations,
        "memory_mode": store.mode,
        "llm_mode": llm_label,
    }
