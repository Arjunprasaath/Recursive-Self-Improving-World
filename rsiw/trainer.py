"""Real PPO trainer using Stable-Baselines3 + Gymnasium/MuJoCo."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from .config import Settings
from .models import TrainingResult, WorldSpec, RewardSpec, new_id
from .templates import TaskTemplate

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnNoModelImprovement
    HAS_SB3 = True
except ImportError:
    HAS_SB3 = False

log = logging.getLogger(__name__)


def _require_sb3() -> None:
    if not HAS_SB3:
        raise RuntimeError("stable-baselines3 not installed. Run: pip install 'stable-baselines3[extra]'")


def _resolve_device(device_raw: str) -> str:
    """Map cpu/gpu/auto setting to a valid SB3 device string."""
    mode = (device_raw or "auto").strip().lower()
    if mode in {"cpu"}:
        return "cpu"
    if mode in {"gpu", "cuda"}:
        try:
            import torch  # noqa: PLC0415
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return "auto"


def train_policy(
    template: TaskTemplate,
    world_spec: WorldSpec,
    reward_spec: RewardSpec,
    built_world_path: str,
    settings: Settings,
    checkpoint_in: str | None = None,
) -> TrainingResult:
    _require_sb3()
    device = _resolve_device(settings.ppo_device)
    run_id = new_id("train")
    ckpt_dir = settings.data_dir / "checkpoints" / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = settings.logs_dir / run_id
    log_dir.mkdir(parents=True, exist_ok=True)

    from stable_baselines3.common.monitor import Monitor  # noqa: PLC0415

    if template.template_id == "walking":
        from .envs.walking_env import make_walking_envs, make_walking_eval_env  # noqa: PLC0415
        train_env = make_walking_envs(
            xml_path=built_world_path,
            reward_code=reward_spec.code,
            n_envs=settings.ppo_n_envs,
            obs_mode=settings.obs_mode,
        )
        eval_env = Monitor(make_walking_eval_env(
            xml_path=built_world_path,
            reward_code=reward_spec.code,
            obs_mode=settings.obs_mode,
        ))
    else:
        from .envs.pickup_env import make_pickup_envs, make_pickup_eval_env  # noqa: PLC0415
        train_env = make_pickup_envs(
            config_path=built_world_path,
            reward_code=reward_spec.code,
            n_envs=settings.ppo_n_envs,
        )
        eval_env = Monitor(make_pickup_eval_env(
            config_path=built_world_path,
            reward_code=reward_spec.code,
        ))

    policy_name = "CnnPolicy" if (template.template_id == "walking" and settings.obs_mode == "image") else "MlpPolicy"
    policy_kwargs = {} if policy_name == "CnnPolicy" else dict(net_arch=[256, 256])

    if checkpoint_in and Path(checkpoint_in + ".zip").exists():
        model = PPO.load(checkpoint_in, env=train_env, device=device, tensorboard_log=str(log_dir))
    else:
        model = PPO(
            policy_name, train_env,
            n_steps=2048, batch_size=64, n_epochs=10,
            gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
            verbose=0,
            device=device,
            tensorboard_log=str(log_dir),
            policy_kwargs=policy_kwargs,
        )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(ckpt_dir),
        log_path=str(ckpt_dir),
        eval_freq=max(1000, settings.ppo_total_timesteps // 10),
        n_eval_episodes=3,
        deterministic=True,
        verbose=0,
    )

    model.learn(
        total_timesteps=settings.ppo_total_timesteps,
        callback=eval_callback,
        progress_bar=True,
        reset_num_timesteps=checkpoint_in is None,
    )

    checkpoint_out = str(ckpt_dir / "best_model")
    if not Path(checkpoint_out + ".zip").exists():
        checkpoint_out = str(ckpt_dir / "final_model")
        model.save(checkpoint_out)

    train_env.close()
    eval_env.close()

    mean_reward = float(eval_callback.last_mean_reward) if hasattr(eval_callback, "last_mean_reward") else 0.0
    return TrainingResult(
        training_run_id=run_id,
        checkpoint_in=checkpoint_in,
        checkpoint_out=checkpoint_out,
        timesteps=settings.ppo_total_timesteps,
        metrics={"mean_reward": mean_reward},
        backend="stable_baselines3_ppo",
    )
