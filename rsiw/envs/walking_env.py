"""Factories for walking (HalfCheetah) environments with custom MJCF terrain."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecEnv

from .reward_wrapper import RewardWrapper, compile_reward_fn

log = logging.getLogger(__name__)
_IMAGE_SIZE = 84


class _ImageObservationWrapper(gym.ObservationWrapper):
    """Replace state observations with resized RGB images."""

    def __init__(self, env: gym.Env, size: int = _IMAGE_SIZE, channel_first: bool = True):
        super().__init__(env)
        self._size = size
        self._channel_first = channel_first
        shape = (3, size, size) if channel_first else (size, size, 3)
        self.observation_space = spaces.Box(low=0, high=255, shape=shape, dtype=np.uint8)
        self._last_valid_frame: np.ndarray | None = None

    def _capture_frame(self) -> np.ndarray | None:
        """Capture a robust RGB frame from the wrapped env."""
        frame = self.env.render()
        if frame is None:
            # Fallback to base env render if wrapper chain returns None.
            try:
                frame = self.env.unwrapped.render()
            except Exception:
                frame = None
        if frame is None:
            # Final fallback: direct MuJoCo renderer call (if available).
            try:
                frame = self.env.unwrapped.mujoco_renderer.render("rgb_array")
            except Exception:
                frame = None
        if frame is None:
            return None
        arr = np.asarray(frame, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            return None
        # Reject completely black frames when we have a prior valid frame.
        if arr.max() == 0 and self._last_valid_frame is not None:
            return self._last_valid_frame
        self._last_valid_frame = arr
        return arr

    def observation(self, _observation):
        frame = self._capture_frame()
        if frame is None:
            if self._last_valid_frame is not None:
                frame = self._last_valid_frame
            else:
                return np.zeros(self.observation_space.shape, dtype=np.uint8)
        try:
            from PIL import Image  # noqa: PLC0415
            img = Image.fromarray(frame).resize((self._size, self._size))
            arr = np.asarray(img, dtype=np.uint8)
        except Exception:
            arr = np.asarray(frame, dtype=np.uint8)
            # Fallback crop if PIL unavailable
            arr = arr[: self._size, : self._size, :3]
        if self._channel_first:
            arr = np.transpose(arr, (2, 0, 1))
        return arr


def _make_halfcheetah_fn(
    xml_path: str,
    reward_fn: Callable,
    render_mode: str | None = None,
    obs_mode: str = "state",
):
    def _init() -> gym.Env:
        rm = "rgb_array" if obs_mode == "image" else render_mode
        env = gym.make("HalfCheetah-v5", xml_file=xml_path, render_mode=rm)
        env = RewardWrapper(env, reward_fn)
        if obs_mode == "image":
            env = _ImageObservationWrapper(env, size=_IMAGE_SIZE, channel_first=True)
        return env
    return _init


def make_walking_envs(
    xml_path: str,
    reward_code: str,
    n_envs: int = 4,
    seed: int = 0,
    render_mode: str | None = None,
    obs_mode: str = "state",
) -> VecEnv:
    reward_fn = compile_reward_fn(reward_code)
    vec = make_vec_env(
        _make_halfcheetah_fn(xml_path, reward_fn, render_mode, obs_mode),
        n_envs=n_envs,
        seed=seed,
    )
    return vec


def make_walking_eval_env(
    xml_path: str,
    reward_code: str,
    seed: int = 0,
    render_mode: str = "rgb_array",
    video_folder: str | None = None,
    obs_mode: str = "state",
) -> gym.Env:
    reward_fn = compile_reward_fn(reward_code)
    rm = "rgb_array" if obs_mode == "image" else render_mode
    env = gym.make("HalfCheetah-v5", xml_file=xml_path, render_mode=rm)
    env = RewardWrapper(env, reward_fn)
    if obs_mode == "image":
        env = _ImageObservationWrapper(env, size=_IMAGE_SIZE, channel_first=True)
    if video_folder:
        try:
            from gymnasium.wrappers import RecordVideo  # noqa: PLC0415
            env = RecordVideo(env, video_folder=video_folder, episode_trigger=lambda _ep: True, disable_logger=True)
        except Exception as exc:
            log.warning("RecordVideo wrapper unavailable (%s) — skipping video recording", exc)
    env.reset(seed=seed)
    return env
