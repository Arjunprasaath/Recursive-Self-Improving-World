from .base import RewardPhase, TaskTemplate


PICKUP_TEMPLATE = TaskTemplate(
    template_id="pickup",
    description="Manipulation task for grasping, lifting, and placing objects on a table.",
    task_family="manipulation",
    world_artifact_types=[
        "table_scene", "spawn_zone", "target_zone",
        "object_set", "clutter_objects", "distractor_objects",
    ],
    reward_inputs=[
        "gripper_to_object_distance", "grasp_bonus", "lift_bonus",
        "target_distance", "collision_penalty",
    ],
    success_metrics=[
        "success_rate", "grasp_rate", "mean_reward",
    ],
    promotion_thresholds={
        "min_success_rate": 0.5,
        "min_grasp_rate": 0.4,
    },
    validation_rules={
        "max_object_count": 3,
        "require_reachable_spawn": True,
    },
    base_asset_path="assets/pickup/base_pick_place.xml",
    artifact_bounds={
        "object_set": {"count": (1, 3)},
        "target_zone": {"radius": (0.03, 0.25)},
        "clutter_objects": {"count": (0, 4)},
        "distractor_objects": {"count": (0, 3)},
    },
    # RewardWrapper sees Dict obs from Fetch: 'observation' (25-dim), 'achieved_goal' (3), 'desired_goal' (3)
    # Plus info keys: 'is_success'
    allowed_reward_inputs=[
        "observation", "achieved_goal", "desired_goal", "is_success",
    ],
    reward_phases=[
        RewardPhase(
            name="reach_object",
            goal="move gripper to make contact with the object",
            reward_hint=(
                "Reward must focus entirely on reducing gripper-to-object distance. "
                "Use obs.get('observation', np.zeros(25)) — gripper_pos is obs[0:3], "
                "object_pos is obs[3:6]. "
                "Primary term: -np.linalg.norm(gripper_pos - object_pos). "
                "Add a small bonus when object is touched (object_pos[2] > 0.42). "
                "Do NOT include placement reward yet."
            ),
            world_hint="centered object, large target zone — keep the scene simple so agent can learn to reach",
            advancement_metric="grasp_rate",
            advancement_threshold=0.4,
        ),
        RewardPhase(
            name="grasp_and_lift",
            goal="grasp the object and lift it above the table",
            reward_hint=(
                "Reward must incentivize lifting: primary term is max(0, object_pos[2] - 0.42) * 8.0. "
                "Also keep a secondary reach term: -np.linalg.norm(gripper_pos - object_pos) * 0.5. "
                "obs.get('observation', np.zeros(25))[3:6] gives object_pos, [0:3] gives gripper_pos. "
                "Add bonus for is_success (obs.get('is_success', False)). "
                "Do NOT place-penalize heavily yet."
            ),
            world_hint="varied object position so agent generalises the grasp; medium target radius",
            advancement_metric="success_rate",
            advancement_threshold=0.3,
        ),
        RewardPhase(
            name="precise_placement",
            goal="place the object accurately at the target location",
            reward_hint=(
                "Primary reward: -np.linalg.norm(object_pos - target_pos) * 3.0 for placement. "
                "Secondary: max(0, object_pos[2] - 0.42) * 2.0 to keep holding. "
                "target_pos = obs.get('desired_goal', np.zeros(3)). "
                "Give a large bonus (+5) for is_success. "
                "obs.get('observation', np.zeros(25))[3:6] = object_pos, [0:3] = gripper_pos."
            ),
            world_hint="tighter target radius, varied position, optionally add shape/size variation",
            advancement_metric="success_rate",
            advancement_threshold=0.6,
        ),
    ],
)
