from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    project_root: Path
    data_dir: Path
    assets_dir: Path
    renders_dir: Path
    logs_dir: Path
    # Vertex AI
    gcp_project: str
    gcp_location: str
    use_vertexai: bool
    gemini_api_key: str | None
    gemini_model: str
    # MongoDB
    mongo_uri: str
    mongo_db: str
    # Loop control
    max_world_generations: int
    max_world_repair_attempts: int
    max_reward_repair_attempts: int
    # PPO
    ppo_total_timesteps: int
    ppo_n_envs: int
    ppo_device: str
    obs_mode: str
    eval_episodes: int
    frames_per_eval: int


def load_settings(project_root: Path | None = None) -> Settings:
    root = (project_root or Path.cwd()).resolve()
    # Load .env from the selected project root, but do not override command-line
    # environment variables. This guarantees "one place override" semantics:
    # shell inline vars > .env > code defaults.
    try:
        from dotenv import load_dotenv  # noqa: PLC0415
        env_path = root / ".env"
        if env_path.exists():
            load_dotenv(env_path, override=False)
    except ImportError:
        pass

    data_dir = root / ".rsiw_data"
    renders_dir = data_dir / "renders"
    logs_dir = data_dir / "logs"
    assets_dir = root / "assets"
    for d in (data_dir, renders_dir, logs_dir, assets_dir):
        d.mkdir(parents=True, exist_ok=True)

    return Settings(
        project_root=root,
        data_dir=data_dir,
        assets_dir=assets_dir,
        renders_dir=renders_dir,
        logs_dir=logs_dir,
        gcp_project=os.environ.get("GOOGLE_CLOUD_PROJECT", ""),
        gcp_location=os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1"),
        use_vertexai=os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "false").lower() == "true",
        gemini_api_key=os.environ.get("GEMINI_API_KEY"),
        gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
        mongo_uri=os.environ.get("MONGO_URI", "mongodb://localhost:27017"),
        mongo_db=os.environ.get("MONGO_DB", "rsiw"),
        max_world_generations=int(os.environ.get("RSIW_MAX_WORLD_GENERATIONS", "5")),
        max_world_repair_attempts=int(os.environ.get("RSIW_MAX_WORLD_REPAIRS", "2")),
        max_reward_repair_attempts=int(os.environ.get("RSIW_MAX_REWARD_REPAIRS", "1")),
        ppo_total_timesteps=int(os.environ.get("RSIW_PPO_TIMESTEPS", "100000")),
        ppo_n_envs=int(os.environ.get("RSIW_PPO_N_ENVS", "10")),
        ppo_device=os.environ.get("RSIW_PPO_DEVICE", "auto").lower(),
        obs_mode=os.environ.get("RSIW_OBS_MODE", "state").lower(),
        eval_episodes=int(os.environ.get("RSIW_EVAL_EPISODES", "5")),
        frames_per_eval=int(os.environ.get("RSIW_FRAMES_PER_EVAL", "20")),
    )
