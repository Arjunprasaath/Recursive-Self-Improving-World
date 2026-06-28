from .base import RewardPhase, TaskTemplate


WALKING_TEMPLATE = TaskTemplate(
    template_id="walking",
    description="HalfCheetah locomotion over increasingly varied terrain.",
    task_family="locomotion",
    world_artifact_types=[
        "flat_patch", "bumpy_patch", "ramp", "step",
        "stairs", "narrow_passage", "gap",
    ],
    reward_inputs=["x_velocity", "upright_bonus", "action_penalty", "contact_penalty"],
    success_metrics=["success_rate", "stability_score", "fall_rate", "forward_distance"],
    promotion_thresholds={
        "min_success_rate": 0.6,
        "min_stability_score": 0.6,
        "max_fall_rate": 0.4,
    },
    validation_rules={
        "max_step_height": 0.08,
        "max_gap_width": 0.35,
    },
    base_asset_path="assets/walking/base_halfcheetah.xml",
    artifact_bounds={
        "bumpy_patch": {"length": (1.0, 20.0), "amplitude": (0.005, 0.1)},
        "ramp": {"length": (0.5, 5.0), "height": (0.05, 0.5)},
        "step": {"height": (0.01, 0.12)},
        "stairs": {"count": (1, 8), "step_height": (0.01, 0.1), "step_depth": (0.2, 1.0)},
        "narrow_passage": {"width": (0.3, 2.0), "length": (0.5, 5.0)},
        "gap": {"width": (0.05, 0.35)},
    },
    # HalfCheetah-v5 observation keys available in the reward function:
    # - obs: flat numpy array (17-dim) with full state
    # - x_velocity / forward_reward from info
    # - Plus info keys: x_position, reward_forward, reward_ctrl
    allowed_reward_inputs=[
        "obs", "x_velocity", "forward_reward",
        "x_position", "reward_forward", "reward_ctrl",
    ],
    # HalfCheetah curriculum phases
    reward_phases=[
        RewardPhase(
            name="forward_motion",
            goal="move forward consistently on flat terrain",
            reward_hint=(
                "Primary reward must be forward velocity: reward_forward * 2.0 or x_velocity * 2.0. "
                "Add a small control penalty term from reward_ctrl * 0.5 to reduce wild actions. "
                "Do not use z_height as HalfCheetah is already low-profile."
            ),
            world_hint="flat_patch only — simplest terrain to learn running gait",
            advancement_metric="forward_distance",
            advancement_threshold=1.0,
        ),
        RewardPhase(
            name="faster_motion",
            goal="increase forward speed while maintaining control",
            reward_hint=(
                "Increase forward reward weight: reward_forward * 3.0 (or x_velocity * 3.0). "
                "Keep moderate control penalty using reward_ctrl * 0.7. "
                "Bias reward toward sustained speed, not oscillatory bursts."
            ),
            world_hint="flat_patch plus a short low-amplitude bumpy_patch (0.01-0.02)",
            advancement_metric="forward_distance",
            advancement_threshold=2.0,
        ),
        RewardPhase(
            name="efficient_motion",
            goal="run efficiently with smooth, robust gait",
            reward_hint=(
                "Forward reward remains strong: reward_forward * 2.0. "
                "Increase efficiency pressure: reward_ctrl * 1.2. "
                "Encourage smoother control by penalizing excessive action magnitude from obs tail values."
            ),
            world_hint=(
                "flat_patch with mild bumps and one low ramp to test robustness"
            ),
            advancement_metric="forward_distance",
            advancement_threshold=3.0,
        ),
    ],
)
