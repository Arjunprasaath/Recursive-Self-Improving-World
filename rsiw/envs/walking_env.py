"""Factories for walking (HalfCheetah) environments with custom MJCF terrain."""

from __future__ import annotations

import logging
from typing import Callable

import gymnasium as gym
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecEnv

from .reward_wrapper import RewardWrapper, compile_reward_fn

log = logging.getLogger(__name__)


def _make_halfcheetah_fn(xml_path: str, reward_fn: Callable, render_mode: str | None = None):
    def _init() -> gym.Env:
        env = gym.make("HalfCheetah-v5", xml_file=xml_path, render_mode=render_mode)
        env = RewardWrapper(env, reward_fn)
        return env
    return _init


def make_walking_envs(
    xml_path: str,
    reward_code: str,
    n_envs: int = 4,
    seed: int = 0,
    render_mode: str | None = None,
) -> VecEnv:
    reward_fn = compile_reward_fn(reward_code)
    return make_vec_env(
        _make_halfcheetah_fn(xml_path, reward_fn, render_mode),
        n_envs=n_envs,
        seed=seed,
    )


def make_walking_eval_env(
    xml_path: str,
    reward_code: str,
    seed: int = 0,
    render_mode: str = "rgb_array",
    video_folder: str | None = None,
) -> gym.Env:
    reward_fn = compile_reward_fn(reward_code)
    env = gym.make("HalfCheetah-v5", xml_file=xml_path, render_mode=render_mode)
    env = RewardWrapper(env, reward_fn)
    if video_folder:
        try:
            from gymnasium.wrappers import RecordVideo  # noqa: PLC0415
            env = RecordVideo(env, video_folder=video_folder, episode_trigger=lambda _ep: True, disable_logger=True)
        except Exception as exc:
            log.warning("RecordVideo wrapper unavailable (%s) — skipping video recording", exc)
    env.reset(seed=seed)
    return env
