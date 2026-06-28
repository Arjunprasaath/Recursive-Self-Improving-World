from __future__ import annotations

import argparse
import json
import os

from .orchestrator import run_task


def _positive_int(value: str) -> int:
    ivalue = int(value)
    if ivalue < 1:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return ivalue


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Recursive Self-Improving Worlds.")
    parser.add_argument("--task", required=True, help="Task request, e.g. 'build a walking agent'")
    parser.add_argument("--device", choices=["auto", "cpu", "gpu"], help="PPO training device override")
    parser.add_argument("--obs-mode", choices=["state", "image"], help="Observation mode for walking: state or image")
    parser.add_argument(
        "--max-generations",
        type=_positive_int,
        help="Maximum number of world generations for this run (overrides RSIW_MAX_WORLD_GENERATIONS).",
    )
    args = parser.parse_args()
    if args.device:
        os.environ["RSIW_PPO_DEVICE"] = args.device
    if args.obs_mode:
        os.environ["RSIW_OBS_MODE"] = args.obs_mode
    if args.max_generations is not None:
        os.environ["RSIW_MAX_WORLD_GENERATIONS"] = str(args.max_generations)
    result = run_task(args.task)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
