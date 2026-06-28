from .base import RewardPhase, TaskTemplate


WALKING_TEMPLATE = TaskTemplate(
    template_id="walking",
    description="HalfCheetah locomotion across 3 terrain levels: flat, stones, slopes.",
    task_family="locomotion",
    world_artifact_types=["flat_patch", "bumpy_patch", "ramp"],
    reward_inputs=["x_velocity", "action_penalty"],
    success_metrics=["success_rate", "stability_score", "fall_rate", "forward_distance"],
    promotion_thresholds={
        "min_success_rate": 0.5,
        "min_stability_score": 0.6,
        "max_fall_rate": 0.4,
    },
    validation_rules={"max_ramp_grade": 0.25},
    base_asset_path="assets/walking/base_halfcheetah.xml",
    artifact_bounds={
        "bumpy_patch": {"length": (2.0, 20.0), "amplitude": (0.01, 0.08)},
        "ramp": {"length": (1.0, 5.0), "height": (0.05, 0.4)},
    },
    allowed_reward_inputs=[
        "obs", "x_velocity", "forward_reward",
        "x_position", "reward_forward", "reward_ctrl",
    ],
    reward_phases=[
        RewardPhase(
            name="flat_terrain",
            goal="learn to run forward on flat ground",
            reward_hint=(
                "Pure forward-velocity reward: reward_forward * 2.0. "
                "Small control penalty: reward_ctrl * 0.5. "
                "No stability bonus needed — flat terrain has no fall risk."
            ),
            world_hint="no artifacts — default flat floor only",
            advancement_metric="forward_distance",
            advancement_threshold=1.5,
        ),
        RewardPhase(
            name="stones_terrain",
            goal="navigate bumpy stones without toppling over",
            reward_hint=(
                "Forward reward: reward_forward * 2.0. "
                "Control penalty: reward_ctrl * 0.8 to encourage careful movement over stones. "
                "CRITICAL: add a large topple penalty: if the agent is terminated (fell), "
                "return a big negative value like -10.0 immediately. "
                "Use info.get('is_healthy', True) — if False, apply -10.0 penalty."
            ),
            world_hint="bumpy_patch with amplitude 0.02-0.04 placed directly on the forward path",
            advancement_metric="forward_distance",
            advancement_threshold=1.0,
        ),
        RewardPhase(
            name="slopes_terrain",
            goal="walk up and down slopes while staying upright",
            reward_hint=(
                "Forward reward: reward_forward * 2.5 (needs extra push to climb slopes). "
                "Control penalty: reward_ctrl * 1.0 for precise slope navigation. "
                "Topple penalty: if terminated, return -10.0. "
                "Use info.get('is_healthy', True) — if False, apply -10.0 penalty."
            ),
            world_hint="one or two ramps (length 2-4, height 0.15-0.25) on the forward path",
            advancement_metric="forward_distance",
            advancement_threshold=1.0,
        ),
    ],
)
