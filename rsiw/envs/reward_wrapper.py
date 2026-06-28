"""Execute LLM-generated reward functions safely in a gymnasium wrapper."""

from __future__ import annotations

import ast
import logging
import math as _math
from typing import Any, Callable

import numpy as np

log = logging.getLogger(__name__)

_FORBIDDEN_NODES = {
    ast.Import, ast.ImportFrom, ast.Delete, ast.Global, ast.Nonlocal,
}


class _SafeMath:
    """Math namespace with built-in max/min for LLM robustness."""

    # Common LLM mistake: math.max / math.min (not in stdlib math module).
    # Provide them so generated reward code keeps running instead of falling back.
    max = staticmethod(max)
    min = staticmethod(min)

    def __getattr__(self, name: str) -> Any:
        return getattr(_math, name)


def compile_reward_fn(code: str) -> Callable[[dict, dict], float]:
    """Compile and validate LLM reward code, return a callable."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(f"Reward code has syntax error: {exc}") from exc

    for node in ast.walk(tree):
        if type(node) in _FORBIDDEN_NODES:
            raise ValueError(
                f"Forbidden construct in reward code: {type(node).__name__}"
            )

    namespace: dict[str, Any] = {"np": np, "math": _SafeMath()}
    exec(compile(tree, "<reward_fn>", "exec"), namespace)  # noqa: S102
    fn = namespace.get("compute_reward")
    if not callable(fn):
        raise ValueError("Reward code must define `compute_reward(obs, info) -> float`")
    return fn  # type: ignore[return-value]


def _to_dict(obs: Any, info: dict) -> dict:
    """Produce a rich flat dict the reward function can safely index.

    For flat-array envs (e.g. HalfCheetah-v5) we expose both the raw 'obs' array
    AND all info keys directly, so reward functions can do obs['x_velocity'] or
    obs.get('forward_reward', 0.0) without KeyError.
    """
    if isinstance(obs, dict):
        # Dict-obs envs (e.g. FetchPickAndPlace): merge obs + info
        merged = {k: np.asarray(v) for k, v in obs.items()}
        merged.update({k: v for k, v in info.items() if k not in merged})
        return merged

    # Flat array env (e.g. HalfCheetah-v5, Ant-v5, Humanoid-v5)
    arr = np.asarray(obs)
    result: dict[str, Any] = {"obs": arr}
    
    # Spread all info keys — Gymnasium v5 envs provide x_velocity, reward_forward, etc. in info
    result.update(info)
    
    # Optional z_height fallback from observation if not in info.
    # For many MuJoCo locomotion envs obs[0] is body/root vertical coordinate.
    if "z_height" not in result and len(arr) >= 1:
        result["z_height"] = float(arr[0])
    
    # Provide forward_reward alias for x_velocity (both Humanoid and Ant)
    if "forward_reward" not in result and "x_velocity" in result:
        result["forward_reward"] = result["x_velocity"]
    
    return result


# ── Gymnasium wrapper (only resolved when gymnasium is available) ──────────────

try:
    import gymnasium as _gym

    class RewardWrapper(_gym.Wrapper):
        """Replace the environment's reward with an LLM-generated function."""

        def __init__(self, env: _gym.Env, reward_fn: Callable[[dict, dict], float]):
            super().__init__(env)
            self._reward_fn = reward_fn
            self._reward_errors = 0  # track consecutive failures

        def step(self, action):  # type: ignore[override]
            obs, _reward, terminated, truncated, info = self.env.step(action)
            obs_dict = _to_dict(obs, info)
            try:
                reward = float(self._reward_fn(obs_dict, info))
                self._reward_errors = 0
            except Exception as exc:
                self._reward_errors += 1
                if self._reward_errors == 1:
                    # Log only the first failure per episode to avoid terminal spam
                    log.warning("Reward function failed (using env reward): %s", exc)
                reward = float(_reward)
            if terminated or truncated:
                self._reward_errors = 0  # reset counter at episode end
            return obs, reward, terminated, truncated, info

except ImportError:
    class RewardWrapper:  # type: ignore[no-redef]
        """Stub when gymnasium is not installed."""

        def __init__(self, env: Any, reward_fn: Callable[[dict, dict], float]):
            self.env = env
            self._reward_fn = reward_fn

        def step(self, action):
            raise RuntimeError("gymnasium is not installed; cannot step environment")

        def reset(self, **kwargs):
            raise RuntimeError("gymnasium is not installed; cannot reset environment")
