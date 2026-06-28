"""Real rollout-based evaluation with rendered frames, video saving, and Gemini assessment."""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

import numpy as np

from .config import Settings
from .llm.client import LLMClient
from .llm import prompts as P
from .llm.parsers import parse_evaluation
from .models import EvaluationReport, RewardSpec, TrainingResult, WorldSpec
from .templates import TaskTemplate
from ._console import substep, ok, warn

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    from stable_baselines3 import PPO
    HAS_SB3 = True
except ImportError:
    HAS_SB3 = False

log = logging.getLogger(__name__)


def _encode_frame(frame: np.ndarray) -> bytes:
    if not HAS_PIL:
        raise RuntimeError("Pillow not installed: pip install pillow")
    img = Image.fromarray(frame)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


_LAST_EP_FRAME_BUDGET = 20  # frames to keep from the end of each episode


def _run_walking_rollouts(
    model: Any,
    xml_path: str,
    reward_code: str,
    n_episodes: int,
    frames_per_eval: int,
    renders_dir: Path,
    run_tag: str,
    obs_mode: str = "state",
) -> tuple[dict[str, Any], list[bytes]]:
    from .envs.walking_env import make_walking_eval_env  # noqa: PLC0415

    video_dir = str(renders_dir / run_tag / "video")
    Path(video_dir).mkdir(parents=True, exist_ok=True)

    env = make_walking_eval_env(
        xml_path=xml_path,
        reward_code=reward_code,
        render_mode="rgb_array",
        video_folder=video_dir,
        obs_mode=obs_mode,
    )
    # Frames collected from the LAST portion of each episode ("last 10 seconds")
    all_frames: list[bytes] = []
    ep_rewards: list[float] = []
    fall_count = 0
    distances: list[float] = []
    # Render every ~50 steps; keep only a rolling window of the last _LAST_EP_FRAME_BUDGET
    render_every = 50

    for ep in range(n_episodes):
        substep(f"  Episode {ep + 1}/{n_episodes}", end=" ")
        obs, _ = env.reset()
        ep_reward = 0.0
        step_count = 0
        done = False
        ep_terminated = False  # True only when the ant's health check fails (actual fall)
        start_x = float(env.unwrapped.data.qpos[0]) if hasattr(env, "unwrapped") else 0.0
        rolling_frames: list[bytes] = []  # rolling buffer of last N rendered frames

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += float(reward)
            done = terminated or truncated
            step_count += 1
            if terminated:
                ep_terminated = True  # MuJoCo health check failed → genuine fall

            if step_count % render_every == 0:
                try:
                    frame = env.render()
                    if frame is not None:
                        rolling_frames.append(_encode_frame(frame))
                        # Keep only last _LAST_EP_FRAME_BUDGET frames (≈ last 10 s)
                        if len(rolling_frames) > _LAST_EP_FRAME_BUDGET:
                            rolling_frames.pop(0)
                except Exception:
                    pass

        ep_rewards.append(ep_reward)

        # Merge last-portion frames into the global pool, evenly spread per episode
        slots = max(0, frames_per_eval - len(all_frames))
        if rolling_frames and slots > 0:
            step = max(1, len(rolling_frames) // slots)
            all_frames.extend(rolling_frames[i] for i in range(0, len(rolling_frames), step) if len(all_frames) < frames_per_eval)

        try:
            end_x = float(env.unwrapped.data.qpos[0])
            dist = end_x - start_x
            distances.append(dist)
            # Use terminated flag, not distance: negative dist means backward movement, not a fall
            fell = ep_terminated
            if fell:
                fall_count += 1
            status = "FELL (health)" if fell else f"dist={dist:+.2f}m"
            print(f"reward={ep_reward:.1f}  {status}  steps={step_count}")
        except Exception:
            distances.append(0.0)
            print()

    env.close()
    _save_frames(all_frames, renders_dir, run_tag)

    mean_reward = float(np.mean(ep_rewards)) if ep_rewards else 0.0
    mean_dist = float(np.mean(distances)) if distances else 0.0
    fall_rate = fall_count / max(1, n_episodes)
    clamped_dist = max(0.0, mean_dist)
    # 1m of forward movement = full success (much more achievable than 5m in early training)
    success_rate = max(0.0, min(1.0, clamped_dist / 1.0))
    stability = max(0.0, 1.0 - fall_rate)

    return {
        "success_rate": round(success_rate, 3),
        "stability_score": round(stability, 3),
        "fall_rate": round(fall_rate, 3),
        "forward_distance": round(clamped_dist, 3),
        "mean_reward": round(mean_reward, 3),
        "failure_modes": ["fell"] * fall_count if fall_count else [],
        "promotion_recommendation": "hold",
        "confidence": 0.75,
        "gemini_visual_summary": "",
    }, all_frames


def _run_pickup_rollouts(
    model: Any,
    config_path: str,
    reward_code: str,
    n_episodes: int,
    frames_per_eval: int,
    renders_dir: Path,
    run_tag: str,
) -> tuple[dict[str, Any], list[bytes]]:
    from .envs.pickup_env import make_pickup_eval_env  # noqa: PLC0415

    video_dir = str(renders_dir / run_tag / "video")
    Path(video_dir).mkdir(parents=True, exist_ok=True)

    env = make_pickup_eval_env(
        config_path=config_path,
        reward_code=reward_code,
        render_mode="rgb_array",
        video_folder=video_dir,
    )
    all_frames: list[bytes] = []
    ep_rewards: list[float] = []
    successes = 0
    grasps = 0
    # For real placement accuracy: track object-to-target distance at episode end
    final_placement_distances: list[float] = []
    # Table surface z in Fetch is ~0.4; object is lifted when object_z > 0.43
    _TABLE_Z = 0.43
    frame_step = max(1, 100 // max(1, frames_per_eval))

    for ep in range(n_episodes):
        substep(f"  Episode {ep + 1}/{n_episodes}", end=" ")
        obs, _ = env.reset()
        ep_reward = 0.0
        step_count = 0
        done = False
        ep_success = False
        ep_grasp = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += float(reward)
            done = terminated or truncated
            step_count += 1

            # is_success comes from Fetch info dict (not affected by FlattenObservation)
            if info.get("is_success", False):
                ep_success = True

            # Real grasp detection: object achieved_goal z > table surface
            # Fetch populates info with achieved_goal when available; fall back to unwrapped
            try:
                achieved = np.asarray(info.get("achieved_goal", []))
                if len(achieved) >= 3 and float(achieved[2]) > _TABLE_Z:
                    ep_grasp = True
            except Exception:
                pass

            if step_count % frame_step == 0 and len(all_frames) < frames_per_eval:
                try:
                    frame = env.render()
                    if frame is not None:
                        all_frames.append(_encode_frame(frame))
                except Exception:
                    pass

        ep_rewards.append(ep_reward)
        if ep_success:
            successes += 1
        if ep_grasp:
            grasps += 1

        # Real placement accuracy: distance from final object pos to target
        try:
            raw = env.unwrapped
            # Fetch stores achieved_goal as object xyz in the latest obs
            achieved_goal = np.asarray(raw._get_obs()["achieved_goal"])
            desired_goal = np.asarray(raw._get_obs()["desired_goal"])
            dist = float(np.linalg.norm(achieved_goal - desired_goal))
            final_placement_distances.append(dist)
        except Exception:
            final_placement_distances.append(1.0)  # pessimistic fallback

        print(f"reward={ep_reward:.1f}  success={'YES' if ep_success else 'no'}  grasp={'YES' if ep_grasp else 'no'}")

    env.close()
    _save_frames(all_frames, renders_dir, run_tag)

    success_rate = successes / max(1, n_episodes)
    grasp_rate = grasps / max(1, n_episodes)
    mean_reward = float(np.mean(ep_rewards)) if ep_rewards else 0.0
    # placement_accuracy: fraction of episodes where final distance < 0.10 m
    placement_accuracy = (
        sum(1 for d in final_placement_distances if d < 0.10) / max(1, n_episodes)
    )

    failure_modes: list[str] = []
    if grasp_rate < 0.2:
        failure_modes.append("failed to grasp object")
    if success_rate < 0.2:
        failure_modes.append("failed to place at target")

    return {
        "success_rate": round(success_rate, 3),
        "grasp_rate": round(grasp_rate, 3),
        "placement_accuracy": round(placement_accuracy, 3),
        "mean_reward": round(mean_reward, 3),
        "failure_modes": failure_modes,
        "promotion_recommendation": "hold",
        "confidence": 0.75,
        "gemini_visual_summary": "",
    }, all_frames


def _save_frames(frames: list[bytes], renders_dir: Path, tag: str) -> None:
    if not frames:
        return
    ep_dir = renders_dir / tag / "frames"
    ep_dir.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames):
        (ep_dir / f"frame_{i:04d}.jpg").write_bytes(f)


def evaluate_policy(
    template: TaskTemplate,
    world_spec: WorldSpec,
    reward_spec: RewardSpec,
    training_result: TrainingResult,
    built_world_path: str,
    settings: Settings,
    llm_client: LLMClient,
) -> EvaluationReport:
    if not HAS_SB3:
        raise RuntimeError("stable-baselines3 not installed")

    checkpoint = training_result.checkpoint_out
    model = PPO.load(checkpoint)

    run_tag = f"{template.template_id}_w{world_spec.world_version}_r{reward_spec.reward_version}"
    n_ep = settings.eval_episodes
    fpev = settings.frames_per_eval

    if template.template_id == "walking":
        scalar_metrics, frames = _run_walking_rollouts(
            model, built_world_path, reward_spec.code,
            n_ep, fpev, settings.renders_dir, run_tag, settings.obs_mode,
        )
    else:
        scalar_metrics, frames = _run_pickup_rollouts(
            model, built_world_path, reward_spec.code,
            n_ep, fpev, settings.renders_dir, run_tag,
        )

    video_path = settings.renders_dir / run_tag / "video"
    videos = list(video_path.glob("*.mp4")) if video_path.exists() else []
    if videos:
        ok(f"  Video saved → {videos[0]}")
    frames_dir = settings.renders_dir / run_tag / "frames"
    if frames_dir.exists():
        ok(f"  Frames saved → {frames_dir} ({len(frames)} frames)")

    substep("  Asking Gemini to evaluate rollout...")
    prompt = P.visual_evaluation(
        template_id=template.template_id,
        scalar_metrics=scalar_metrics,
        promotion_thresholds=template.promotion_thresholds,
        n_episodes=n_ep,
        difficulty_level=world_spec.difficulty_level,
    )
    gemini_fallback = {
        "gemini_visual_summary": "Gemini evaluation unavailable — using scalar metrics only.",
        "promotion_recommendation": "hold",
        "failure_modes": [],
        "confidence": 0.5,
    }
    try:
        if frames:
            gemini_raw = llm_client.generate_json_with_frames_raw(prompt, frames)
        else:
            gemini_raw = llm_client.generate_json(prompt)
    except Exception as exc:
        warn(f"  Gemini visual evaluation failed ({exc}) — using scalar metrics only")
        gemini_raw = gemini_fallback

    # Scalar metrics are authoritative; Gemini only provides qualitative assessment
    report = parse_evaluation(
        gemini_raw, scalar_metrics,
        template.template_id, world_spec.world_version, reward_spec.reward_version,
    )
    return report
