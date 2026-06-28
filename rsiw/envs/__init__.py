# Lazy imports — gymnasium is an optional heavy dependency.
# Import make_walking_envs / make_pickup_envs directly from submodules.
__all__ = ["make_walking_envs", "make_pickup_envs"]


def make_walking_envs(*args, **kwargs):
    from .walking_env import make_walking_envs as _f  # noqa: PLC0415
    return _f(*args, **kwargs)


def make_pickup_envs(*args, **kwargs):
    from .pickup_env import make_pickup_envs as _f  # noqa: PLC0415
    return _f(*args, **kwargs)
