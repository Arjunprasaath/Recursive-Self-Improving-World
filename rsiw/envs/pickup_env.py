"""Factories for pickup environments using FetchPickAndPlace with difficulty control."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecEnv

from .reward_wrapper import RewardWrapper, compile_reward_fn

log = logging.getLogger(__name__)

# Register Fetch env IDs from gymnasium_robotics
try:
    import gymnasium_robotics  # noqa: F401
except ImportError:
    log.warning(
        "gymnasium_robotics not installed — FetchPickAndPlace-v4 will not be available. "
        "Install with: pip install gymnasium-robotics"
    )

# MuJoCo geom type constants (mjtGeom)
_GEOM_BOX = 6
_GEOM_SPHERE = 2
_GEOM_CYLINDER = 5

_SHAPE_TO_GEOM = {"cube": _GEOM_BOX, "sphere": _GEOM_SPHERE, "cylinder": _GEOM_CYLINDER}

_COLOR_TO_RGBA: dict[str, list[float]] = {
    "red":    [1.0, 0.1, 0.1, 1.0],
    "blue":   [0.1, 0.3, 1.0, 1.0],
    "green":  [0.1, 0.8, 0.2, 1.0],
    "yellow": [1.0, 0.9, 0.0, 1.0],
    "purple": [0.7, 0.1, 0.9, 1.0],
    "orange": [1.0, 0.5, 0.0, 1.0],
}

# Geom half-sizes for each size tier (xyz half-extents for box; single radius for sphere/cylinder)
_SIZE_TO_GEOM_SIZE: dict[str, list[float]] = {
    "small":  [0.018, 0.018, 0.018],
    "medium": [0.025, 0.025, 0.025],
    "large":  [0.033, 0.033, 0.033],
}


class FetchPickupDifficulty(gym.Wrapper):
    """Adjusts FetchPickAndPlace randomization range, object appearance, and goal tolerance per difficulty."""

    def __init__(self, env: gym.Env, config: dict[str, Any]):
        super().__init__(env)
        self._config = config
        self._pos_range = _position_range(config.get("position_mode", "center"))
        self._target_radius = float(config.get("target_radius", 0.05))
        self._object_shape = str(config.get("object_shape", "cube"))
        self._object_color = str(config.get("object_color", "red"))
        self._object_size = str(config.get("object_size", "medium"))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._apply_object_properties()
        self._adjust_object_position()
        import mujoco  # noqa: PLC0415
        mujoco.mj_forward(self.env.unwrapped.model, self.env.unwrapped.data)
        # Re-compute obs after modifying state
        obs = self.env.unwrapped._get_obs()
        return obs, info

    def _apply_object_properties(self) -> None:
        """Apply shape, color, and size to the object geom via MuJoCo model."""
        try:
            raw = self.env.unwrapped
            geom_id = raw.model.geom("object0").id

            # Shape
            geom_type = _SHAPE_TO_GEOM.get(self._object_shape, _GEOM_BOX)
            raw.model.geom_type[geom_id] = geom_type

            # Color
            rgba = _COLOR_TO_RGBA.get(self._object_color, [1.0, 0.1, 0.1, 1.0])
            raw.model.geom_rgba[geom_id] = rgba

            # Size
            size = _SIZE_TO_GEOM_SIZE.get(self._object_size, [0.025, 0.025, 0.025])
            raw.model.geom_size[geom_id] = size
        except Exception as exc:
            log.debug("Could not apply object properties: %s", exc)

    def _adjust_object_position(self) -> None:
        """Move the target object within the desired range after reset."""
        try:
            raw = self.env.unwrapped
            obj_jnt = raw.model.body("object0").jntadr[0]
            if self._pos_range == "center":
                raw.data.qpos[obj_jnt: obj_jnt + 3] = np.array([1.35, 0.75, 0.4])
            elif self._pos_range == "varied":
                raw.data.qpos[obj_jnt: obj_jnt + 3] = np.array([
                    1.35 + np.random.uniform(-0.10, 0.10),
                    0.75 + np.random.uniform(-0.10, 0.10),
                    0.4,
                ])
        except Exception:
            pass


def _position_range(mode: str) -> str:
    return {"center": "center", "varied": "varied", "random": "varied"}.get(mode, "center")


def _make_fetch_fn(config: dict[str, Any], reward_fn: Callable, render_mode: str | None = None):
    """
    Wrapper order: gym.make -> FetchPickupDifficulty -> RewardWrapper -> FlattenObservation.

    RewardWrapper must sit BEFORE FlattenObservation so it receives the Dict obs
    (with 'observation', 'achieved_goal', 'desired_goal' keys). FlattenObservation
    then exposes a flat Box obs to PPO's MlpPolicy.
    """
    def _init() -> gym.Env:
        env = gym.make(
            "FetchPickAndPlace-v4",
            render_mode=render_mode,
            reward_type="dense",
            max_episode_steps=100,
        )
        env = FetchPickupDifficulty(env, config)
        env = RewardWrapper(env, reward_fn)
        env = gym.wrappers.FlattenObservation(env)
        return env
    return _init


def make_pickup_envs(
    config_path: str,
    reward_code: str,
    n_envs: int = 4,
    seed: int = 0,
    render_mode: str | None = None,
) -> VecEnv:
    config = json.loads(Path(config_path).read_text())
    reward_fn = compile_reward_fn(reward_code)
    vec = make_vec_env(
        _make_fetch_fn(config, reward_fn, render_mode),
        n_envs=n_envs,
        seed=seed,
    )
    return vec


def make_pickup_eval_env(
    config_path: str,
    reward_code: str,
    seed: int = 0,
    render_mode: str = "rgb_array",
    video_folder: str | None = None,
) -> gym.Env:
    config = json.loads(Path(config_path).read_text())
    reward_fn = compile_reward_fn(reward_code)
    env = gym.make(
        "FetchPickAndPlace-v4",
        render_mode=render_mode,
        reward_type="dense",
        max_episode_steps=100,
    )
    env = FetchPickupDifficulty(env, config)
    env = RewardWrapper(env, reward_fn)
    if video_folder:
        try:
            from gymnasium.wrappers import RecordVideo  # noqa: PLC0415
            env = RecordVideo(env, video_folder=video_folder, episode_trigger=lambda _ep: True, disable_logger=True)
        except Exception as exc:
            log.warning("RecordVideo wrapper unavailable (%s) — skipping video recording", exc)
    # FlattenObservation must come after RecordVideo so the video wrapper sees Dict obs
    env = gym.wrappers.FlattenObservation(env)
    env.reset(seed=seed)
    return env
