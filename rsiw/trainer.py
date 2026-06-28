"""SAC trainer using Stable-Baselines3 + Gymnasium/MuJoCo."""

from __future__ import annotations

import logging
from pathlib import Path

from .config import Settings
from .events import bus as _bus
from .models import TrainingResult, WorldSpec, RewardSpec, new_id
from .templates import TaskTemplate

try:
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import EvalCallback, BaseCallback as _BaseCallback
    HAS_SB3 = True
except ImportError:
    HAS_SB3 = False
    _BaseCallback = object  # type: ignore[assignment,misc]

log = logging.getLogger(__name__)


def _require_sb3() -> None:
    if not HAS_SB3:
        raise RuntimeError("stable-baselines3 not installed. Run: pip install 'stable-baselines3[extra]'")


def _resolve_device(device_raw: str) -> str:
    mode = (device_raw or "auto").strip().lower()
    if mode == "cpu":
        return "cpu"
    if mode in {"gpu", "cuda"}:
        try:
            import torch  # noqa: PLC0415
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return "auto"


class _ProgressCallback(_BaseCallback):  # type: ignore[misc]
    """Emits training_progress events every `emit_every` steps.

    Always reports progress relative to the *start* of this training run so
    that resumed checkpoints don't cause the counter to begin at 30000/30000
    or exceed 100%.
    """

    def __init__(self, total_timesteps: int, gen_num: int, difficulty_level: int,
                 emit_every: int = 2000) -> None:
        super().__init__(verbose=0)
        self.total_timesteps = total_timesteps
        self.gen_num = gen_num
        self.difficulty_level = difficulty_level
        self.emit_every = emit_every
        self._start_timestep: int = 0
        self._last_elapsed: int = 0

    def _on_training_start(self) -> None:
        # Capture the absolute step count at the beginning of this run so we
        # can report elapsed steps (0 → total_timesteps) regardless of whether
        # we resumed from a checkpoint.
        self._start_timestep = self.num_timesteps
        self._last_elapsed = 0

    def _on_step(self) -> bool:
        elapsed = self.num_timesteps - self._start_timestep
        if elapsed - self._last_elapsed >= self.emit_every:
            self._last_elapsed = elapsed
            mean_reward = 0.0
            for cb in (self.parent.callbacks if self.parent else []):
                if hasattr(cb, "last_mean_reward"):
                    mean_reward = float(cb.last_mean_reward or 0.0)
                    break
            _bus.emit_training_progress(
                gen=self.gen_num,
                difficulty=self.difficulty_level,
                timestep=elapsed,
                total_timesteps=self.total_timesteps,
                mean_reward=mean_reward,
            )
        return True


def train_policy(
    template: TaskTemplate,
    world_spec: WorldSpec,
    reward_spec: RewardSpec,
    built_world_path: str,
    settings: Settings,
    checkpoint_in: str | None = None,
    gen_num: int = 0,
    difficulty_level: int = 0,
) -> TrainingResult:
    _require_sb3()
    device = _resolve_device(settings.ppo_device)
    run_id = new_id("train")
    ckpt_dir = settings.data_dir / "checkpoints" / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = settings.logs_dir / run_id
    log_dir.mkdir(parents=True, exist_ok=True)

    from stable_baselines3.common.monitor import Monitor  # noqa: PLC0415
    from stable_baselines3.common.callbacks import CallbackList  # noqa: PLC0415

    # SAC is off-policy and works best with a single env (replay buffer collects experience)
    if template.template_id == "walking":
        from .envs.walking_env import make_walking_eval_env  # noqa: PLC0415
        from .envs.walking_env import make_walking_envs  # noqa: PLC0415
        train_env = make_walking_envs(
            xml_path=built_world_path,
            reward_code=reward_spec.code,
            n_envs=1,
        )
        eval_env = Monitor(make_walking_eval_env(
            xml_path=built_world_path,
            reward_code=reward_spec.code,
        ))
    else:
        from .envs.pickup_env import make_pickup_envs, make_pickup_eval_env  # noqa: PLC0415
        train_env = make_pickup_envs(
            config_path=built_world_path,
            reward_code=reward_spec.code,
            n_envs=1,
        )
        eval_env = Monitor(make_pickup_eval_env(
            config_path=built_world_path,
            reward_code=reward_spec.code,
        ))

    policy_kwargs = dict(net_arch=[256, 256])

    if checkpoint_in and Path(checkpoint_in + ".zip").exists():
        model = SAC.load(checkpoint_in, env=train_env, device=device, tensorboard_log=str(log_dir))
    else:
        model = SAC(
            "MlpPolicy", train_env,
            learning_rate=3e-4,
            buffer_size=300_000,
            learning_starts=1000,
            batch_size=4096,
            tau=0.005,
            gamma=0.99,
            ent_coef="auto",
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

    progress_callback = _ProgressCallback(
        total_timesteps=settings.ppo_total_timesteps,
        gen_num=gen_num,
        difficulty_level=difficulty_level,
        emit_every=max(500, settings.ppo_total_timesteps // 50),
    )

    model.learn(
        total_timesteps=settings.ppo_total_timesteps,
        callback=CallbackList([eval_callback, progress_callback]),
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

    # Emit final progress at 100%
    _bus.emit_training_progress(
        gen=gen_num,
        difficulty=difficulty_level,
        timestep=settings.ppo_total_timesteps,
        total_timesteps=settings.ppo_total_timesteps,
        mean_reward=mean_reward,
    )

    return TrainingResult(
        training_run_id=run_id,
        checkpoint_in=checkpoint_in,
        checkpoint_out=checkpoint_out,
        timesteps=settings.ppo_total_timesteps,
        metrics={"mean_reward": mean_reward},
        backend="stable_baselines3_sac",
    )
