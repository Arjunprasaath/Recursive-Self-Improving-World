"""Real rollout-based evaluation with rendered frames, video saving, and Gemini assessment."""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

import numpy as np

from .config import Settings
from .events import bus as _bus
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
    from stable_baselines3 import SAC
    HAS_SB3 = True
except ImportError:
    HAS_SB3 = False

log = logging.getLogger(__name__)

_HIGH_REWARD_THRESHOLD = 3000.0
_MIN_VIDEO_DURATION_S = 2.0   # only surface videos longer than this


def _mp4_duration_seconds(path: Path) -> float:
    """Parse the MP4 mvhd box to get duration without any external library.
    Returns 0.0 on any failure (corrupt / incomplete file)."""
    try:
        data = path.read_bytes()
        i = 0
        while i < len(data) - 8:
            box_size = int.from_bytes(data[i:i+4], "big")
            box_type = data[i+4:i+8]
            if box_size < 8:
                break
            if box_type == b"moov":
                # Recurse into moov
                j = i + 8
                while j < i + box_size - 8:
                    sub_size = int.from_bytes(data[j:j+4], "big")
                    sub_type = data[j+4:j+8]
                    if sub_size < 8:
                        break
                    if sub_type == b"mvhd":
                        version = data[j+8]
                        if version == 1:
                            timescale = int.from_bytes(data[j+28:j+32], "big")
                            duration  = int.from_bytes(data[j+32:j+40], "big")
                        else:
                            timescale = int.from_bytes(data[j+20:j+24], "big")
                            duration  = int.from_bytes(data[j+24:j+28], "big")
                        return duration / timescale if timescale > 0 else 0.0
                    j += sub_size
            i += box_size
    except Exception:
        pass
    return 0.0


def _usable_videos(video_dir: Path) -> list[Path]:
    """Return MP4s from video_dir whose duration exceeds the minimum threshold,
    sorted by filename (which matches RecordVideo's episode ordering)."""
    candidates = sorted(video_dir.glob("*.mp4")) if video_dir.exists() else []
    return [p for p in candidates if _mp4_duration_seconds(p) >= _MIN_VIDEO_DURATION_S]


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
    gen_num: int = 0,
    difficulty_level: int = 0,
) -> tuple[dict[str, Any], list[bytes], list[str]]:
    from .envs.walking_env import make_walking_eval_env  # noqa: PLC0415

    video_dir = str(renders_dir / run_tag / "video")
    Path(video_dir).mkdir(parents=True, exist_ok=True)

    env = make_walking_eval_env(
        xml_path=xml_path,
        reward_code=reward_code,
        render_mode="rgb_array",
        video_folder=video_dir,
    )
    ep_rewards: list[float] = []
    ep_frames: list[list[bytes]] = []
    fall_count = 0
    distances: list[float] = []
    ep_terminated_list: list[bool] = []
    render_every = 50

    for ep in range(n_episodes):
        substep(f"  Episode {ep + 1}/{n_episodes}", end=" ")
        obs, _ = env.reset()
        ep_reward = 0.0
        step_count = 0
        done = False
        ep_terminated = False
        start_x = float(env.unwrapped.data.qpos[0]) if hasattr(env, "unwrapped") else 0.0
        rolling_frames: list[bytes] = []

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += float(reward)
            done = terminated or truncated
            step_count += 1
            if terminated:
                ep_terminated = True

            if step_count % render_every == 0:
                try:
                    frame = env.render()
                    if frame is not None:
                        rolling_frames.append(_encode_frame(frame))
                        if len(rolling_frames) > _LAST_EP_FRAME_BUDGET:
                            rolling_frames.pop(0)
                except Exception:
                    pass

        ep_rewards.append(ep_reward)
        ep_frames.append(rolling_frames)
        ep_terminated_list.append(ep_terminated)

        try:
            end_x = float(env.unwrapped.data.qpos[0])
            dist = end_x - start_x
            distances.append(dist)
            fell = ep_terminated
            if fell:
                fall_count += 1
            status = "FELL (health)" if fell else f"dist={dist:+.2f}m"
            print(f"reward={ep_reward:.1f}  {status}  steps={step_count}")
            # Emit per-episode event
            _bus.emit_evaluation_episode(
                gen=gen_num,
                difficulty=difficulty_level,
                episode=ep + 1,
                total_episodes=n_episodes,
                metrics={
                    "reward": round(ep_reward, 2),
                    "distance": round(dist, 3),
                    "fell": fell,
                    "steps": step_count,
                },
            )
        except Exception:
            distances.append(0.0)
            print()

    env.close()

    # Select best episode by reward and send only its frames to Gemini
    best_ep_idx = int(np.argmax(ep_rewards)) if ep_rewards else 0
    best_frames = ep_frames[best_ep_idx] if ep_frames else []
    best_reward = ep_rewards[best_ep_idx] if ep_rewards else 0.0
    best_dist = distances[best_ep_idx] if distances else 0.0
    best_fell = ep_terminated_list[best_ep_idx] if ep_terminated_list else False
    ok(f"  Best episode: #{best_ep_idx + 1}  reward={best_reward:.1f}  dist={best_dist:+.2f}m  fell={best_fell}")

    # Cap frames sent to Gemini
    if len(best_frames) > frames_per_eval:
        step = max(1, len(best_frames) // frames_per_eval)
        best_frames = best_frames[::step][:frames_per_eval]

    _save_frames(best_frames, renders_dir, run_tag)

    mean_reward = float(np.mean(ep_rewards)) if ep_rewards else 0.0
    mean_dist = float(np.mean(distances)) if distances else 0.0
    fall_rate = fall_count / max(1, n_episodes)
    clamped_dist = max(0.0, mean_dist)
    success_rate = max(0.0, min(1.0, clamped_dist / 1.0))
    stability = max(0.0, 1.0 - fall_rate)

    # Find top 2 episode videos by reward — only use videos longer than the minimum duration
    sorted_indices = sorted(range(len(ep_rewards)), key=lambda i: ep_rewards[i], reverse=True)
    usable = _usable_videos(Path(video_dir))
    # Match usable videos to episode indices (RecordVideo creates one file per episode in order)
    top_video_paths: list[str] = []
    top_video_rewards: list[float] = []
    for ep_idx in sorted_indices:
        if len(top_video_paths) >= 2:
            break
        if ep_idx < len(usable):
            top_video_paths.append(str(usable[ep_idx]))
            top_video_rewards.append(ep_rewards[ep_idx])

    if top_video_paths:
        _bus.emit_videos_ready(
            gen=gen_num,
            difficulty=difficulty_level,
            video_paths=top_video_paths,
            episode_rewards=top_video_rewards,
        )

    return {
        "success_rate": round(success_rate, 3),
        "stability_score": round(stability, 3),
        "fall_rate": round(fall_rate, 3),
        "forward_distance": round(clamped_dist, 3),
        "mean_reward": round(mean_reward, 3),
        "best_episode_reward": round(best_reward, 3),
        "best_episode_distance": round(best_dist, 3),
        "best_episode_fell": best_fell,
        "failure_modes": ["fell"] * fall_count if fall_count else [],
        "promotion_recommendation": "hold",
        "confidence": 0.75,
        "gemini_visual_summary": "",
    }, best_frames, top_video_paths


def _run_pickup_rollouts(
    model: Any,
    config_path: str,
    reward_code: str,
    n_episodes: int,
    frames_per_eval: int,
    renders_dir: Path,
    run_tag: str,
    gen_num: int = 0,
    difficulty_level: int = 0,
) -> tuple[dict[str, Any], list[bytes], list[str]]:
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
    final_placement_distances: list[float] = []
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

            if info.get("is_success", False):
                ep_success = True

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

        try:
            raw = env.unwrapped
            achieved_goal = np.asarray(raw._get_obs()["achieved_goal"])
            desired_goal = np.asarray(raw._get_obs()["desired_goal"])
            dist = float(np.linalg.norm(achieved_goal - desired_goal))
            final_placement_distances.append(dist)
        except Exception:
            final_placement_distances.append(1.0)

        print(f"reward={ep_reward:.1f}  success={'YES' if ep_success else 'no'}  grasp={'YES' if ep_grasp else 'no'}")
        _bus.emit_evaluation_episode(
            gen=gen_num,
            difficulty=difficulty_level,
            episode=ep + 1,
            total_episodes=n_episodes,
            metrics={
                "reward": round(ep_reward, 2),
                "success": ep_success,
                "grasped": ep_grasp,
                "steps": step_count,
            },
        )

    env.close()
    _save_frames(all_frames, renders_dir, run_tag)

    success_rate = successes / max(1, n_episodes)
    grasp_rate = grasps / max(1, n_episodes)
    mean_reward = float(np.mean(ep_rewards)) if ep_rewards else 0.0
    placement_accuracy = (
        sum(1 for d in final_placement_distances if d < 0.10) / max(1, n_episodes)
    )

    failure_modes: list[str] = []
    if grasp_rate < 0.2:
        failure_modes.append("failed to grasp object")
    if success_rate < 0.2:
        failure_modes.append("failed to place at target")

    sorted_indices = sorted(range(len(ep_rewards)), key=lambda i: ep_rewards[i], reverse=True)
    usable = _usable_videos(Path(video_dir))
    top_video_paths: list[str] = []
    top_video_rewards: list[float] = []
    for ep_idx in sorted_indices:
        if len(top_video_paths) >= 2:
            break
        if ep_idx < len(usable):
            top_video_paths.append(str(usable[ep_idx]))
            top_video_rewards.append(ep_rewards[ep_idx])

    if top_video_paths:
        _bus.emit_videos_ready(
            gen=gen_num,
            difficulty=difficulty_level,
            video_paths=top_video_paths,
            episode_rewards=top_video_rewards,
        )

    return {
        "success_rate": round(success_rate, 3),
        "grasp_rate": round(grasp_rate, 3),
        "placement_accuracy": round(placement_accuracy, 3),
        "mean_reward": round(mean_reward, 3),
        "failure_modes": failure_modes,
        "promotion_recommendation": "hold",
        "confidence": 0.75,
        "gemini_visual_summary": "",
    }, all_frames, top_video_paths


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
    gen_num: int = 0,
    difficulty_level: int = 0,
) -> EvaluationReport:
    if not HAS_SB3:
        raise RuntimeError("stable-baselines3 not installed")

    checkpoint = training_result.checkpoint_out
    model = SAC.load(checkpoint)

    run_tag = f"{template.template_id}_w{world_spec.world_version}_r{reward_spec.reward_version}"
    n_ep = settings.eval_episodes
    fpev = settings.frames_per_eval

    if template.template_id == "walking":
        scalar_metrics, frames, top_videos = _run_walking_rollouts(
            model, built_world_path, reward_spec.code,
            n_ep, fpev, settings.renders_dir, run_tag,
            gen_num=gen_num, difficulty_level=difficulty_level,
        )
    else:
        scalar_metrics, frames, top_videos = _run_pickup_rollouts(
            model, built_world_path, reward_spec.code,
            n_ep, fpev, settings.renders_dir, run_tag,
            gen_num=gen_num, difficulty_level=difficulty_level,
        )

    video_path = settings.renders_dir / run_tag / "video"
    videos = list(video_path.glob("*.mp4")) if video_path.exists() else []
    if videos:
        ok(f"  Video saved → {videos[0]}")
    frames_dir = settings.renders_dir / run_tag / "frames"
    if frames_dir.exists():
        ok(f"  Frames saved → {frames_dir} ({len(frames)} frames)")

    best_reward = float(scalar_metrics.get("best_episode_reward", 0.0))
    best_fell = bool(scalar_metrics.get("best_episode_fell", False))
    gemini_fallback = {
        "gemini_visual_summary": "Gemini evaluation unavailable — using scalar metrics only.",
        "promotion_recommendation": "hold",
        "failure_modes": [],
        "confidence": 0.5,
    }

    # High-reward fast path (walking): reward > 5k → only check upside-down, then promote
    if template.template_id == "walking" and best_reward > _HIGH_REWARD_THRESHOLD:
        substep(f"  High reward ({best_reward:.0f} > {_HIGH_REWARD_THRESHOLD:.0f}) — checking if upside down...")
        prompt = P.upside_down_check(best_reward, best_fell)
        try:
            if frames and llm_client is not None:
                gemini_raw = llm_client.generate_json_with_frames_raw(prompt, frames)
            elif llm_client is not None:
                gemini_raw = llm_client.generate_json(prompt)
            else:
                gemini_raw = gemini_fallback
        except Exception as exc:
            warn(f"  Upside-down check failed ({exc}) — using simulator fall flag only")
            gemini_raw = gemini_fallback

        upside_down = bool(gemini_raw.get("upside_down", False)) if llm_client is not None else False
        if best_fell or upside_down:
            gemini_raw = {
                "gemini_visual_summary": gemini_raw.get(
                    "gemini_visual_summary",
                    "High reward but agent is upside down or fell — not promoting.",
                ),
                "is_walking": False,
                "upside_down": True,
                "promotion_recommendation": "hold",
                "failure_modes": ["upside down or fell despite high reward"],
                "confidence": 0.9,
            }
            warn("  High reward but upside down/fell — holding at current difficulty")
        else:
            gemini_raw = {
                "gemini_visual_summary": gemini_raw.get(
                    "gemini_visual_summary",
                    f"Reward {best_reward:.0f} and agent is upright — promoting to next level.",
                ),
                "is_walking": True,
                "upside_down": False,
                "promotion_recommendation": "promote",
                "failure_modes": [],
                "confidence": 0.95,
            }
            ok(f"  High reward + upright — promoting to difficulty {world_spec.difficulty_level + 1}")
    else:
        substep("  Asking Gemini to evaluate rollout...")
        prompt = P.visual_evaluation(
            template_id=template.template_id,
            scalar_metrics=scalar_metrics,
            promotion_thresholds=template.promotion_thresholds,
            n_episodes=n_ep,
            difficulty_level=world_spec.difficulty_level,
        )
        try:
            if frames and llm_client is not None:
                gemini_raw = llm_client.generate_json_with_frames_raw(prompt, frames)
            elif llm_client is not None:
                gemini_raw = llm_client.generate_json(prompt)
            else:
                gemini_raw = gemini_fallback
        except Exception as exc:
            warn(f"  Gemini visual evaluation failed ({exc}) — using scalar metrics only")
            gemini_raw = gemini_fallback

    # Scalar metrics are authoritative; Gemini only provides qualitative assessment
    report = parse_evaluation(
        gemini_raw, scalar_metrics,
        template.template_id, world_spec.world_version, reward_spec.reward_version,
    )
    return report
