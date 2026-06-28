# RSIW: Recursive Self-Improving Worlds
## AIEWF Hackathon 2026 - Generalized Implementation Plan

---

## Project Title
**"RSIW" - A Gemini System That Builds Task-Specific Worlds, Trains PPO Agents, Validates New Environments, Remembers Outcomes, and Raises Difficulty When the Agent Is Ready**

## Elevator Pitch (30 seconds)
> RSIW is a generalized curriculum-generation loop for reinforcement learning. A user gives Gemini a task request such as "build a walking agent" or "build a robot pickup agent." Gemini selects a task template, generates an environment specification, validates it before training, writes a reward function, and trains a PPO policy in that world. It then evaluates the trained policy using rollout videos and task metrics, stores every artifact in MongoDB, extracts lessons from what worked and failed, and only increases environment complexity when explicit success thresholds are met. The same architecture supports multiple task families without being hard-coded to walking, while preserving a memory of prior worlds, rewards, failures, repairs, and curriculum decisions.

---

## System Goal
Build a recursive self-improving RL system where:

1. Gemini starts from a high-level task request, not a fixed hand-authored environment.
2. The system chooses a task template that defines the valid design space.
3. Gemini generates both environment and reward candidates within template constraints.
4. Every generated environment is validated before PPO training begins.
5. PPO training continues from prior checkpoints when appropriate so skills accumulate.
6. Gemini evaluates performance from rollout recordings plus scalar metrics.
7. Complexity is increased only when task-specific success thresholds are satisfied.
8. All worlds, rewards, validation reports, videos, metrics, and lessons are stored in MongoDB and retrieved for future decisions.

This is not "walking with nicer obstacles." It is a reusable architecture for multiple RL task families.

---

## Architecture: The Generalized RSIW Loop

```mermaid
flowchart TD
    taskRequest[TaskRequest]
    templateSelect[TemplateSelect]
    memoryRetrieve[MemoryRetrieve]
    worldDesign[WorldDesign]
    envValidate[EnvValidate]
    rewardDesign[RewardDesign]
    trainPPO[TrainPPO]
    evaluateAgent[EvaluateAgent]
    lessonExtract[LessonExtract]
    memoryStore[MemoryStore]
    curriculumDecision[CurriculumDecision]
    nextWorld[NextWorld]

    taskRequest --> templateSelect
    templateSelect --> memoryRetrieve
    memoryRetrieve --> worldDesign
    worldDesign --> envValidate
    envValidate -->|"invalid -> repair or reject"| worldDesign
    envValidate -->|"valid"| rewardDesign
    rewardDesign --> trainPPO
    trainPPO --> evaluateAgent
    evaluateAgent --> lessonExtract
    lessonExtract --> memoryStore
    memoryStore --> curriculumDecision
    curriculumDecision -->|"promote complexity"| nextWorld
    curriculumDecision -->|"stay or retry"| rewardDesign
    nextWorld --> memoryRetrieve
```

### Closed-loop phases

#### Phase 1: Interpret the task
Gemini receives a request such as:
- `build a walking agent`
- `build a robot pickup agent`
- `build a navigation agent that must traverse clutter`

The system maps that request to a registered task template.

#### Phase 2: Retrieve relevant memory
Before generating anything new, Gemini receives a filtered memory context:
- recent worlds and rewards from the same task run
- best prior worlds within the same template
- validation failures similar to the current proposal
- lessons about safe complexity increments
- lessons about reward changes that improved or harmed performance

#### Phase 3: Generate environment and reward candidates
Gemini proposes:
- a structured environment spec
- a reward function
- an intended difficulty level
- a short rationale grounded in prior memory

#### Phase 4: Validate before training
The system must verify that the proposed world is safe and usable:
- schema-valid
- within parameter bounds
- simulator-loadable
- reward function parsable and bounded
- not obviously impossible for the task

If invalid, Gemini gets a repair prompt with the validation report and tries again.

#### Phase 5: Train PPO
The same PPO policy can be continued from the previous checkpoint if the template says the embodiment and observation/action spaces are compatible.

#### Phase 6: Evaluate
Gemini sees rollout videos or key frames plus template-specific scalar metrics. Evaluation produces both:
- a qualitative report
- a quantitative success score used for promotion gating

#### Phase 7: Store and learn
All artifacts are written to MongoDB, including failed validation attempts, not just successful worlds. Gemini then extracts reusable lessons from what happened.

#### Phase 8: Decide the next curriculum step
Complexity is increased only if the agent is doing well by explicit thresholds defined in the template. Otherwise the system retries reward changes, repairs the world, or rolls back to the last valid curriculum step.

---

## Why Templates Are Required

A generalized system still needs structure. Without templates, Gemini would invent incompatible robots, invalid observation assumptions, and arbitrary world formats. The right abstraction is not "one environment generator for everything"; it is:

- one common orchestration loop
- many task templates that constrain what Gemini may generate

Each `TaskTemplate` defines:
- `task_family`: walking, pickup, navigation, pushing, etc.
- `simulator_backend`: initially MuJoCo + Gymnasium
- `base_assets`: robot XML, object assets, arena base scene
- `world_grammar`: allowed environment artifacts and parameter ranges
- `reward_contract`: allowed signals and guardrails
- `success_metrics`: what "doing well" means
- `promotion_rules`: when complexity may increase
- `validation_rules`: what must hold before training
- `checkpoint_compatibility`: whether training can continue from previous runs

This makes the system generalized across task families while staying grounded in valid simulator constraints.

---

## Example Task Templates

### Template A: `walking`
Goal: learn stable locomotion over increasingly varied terrain.

Allowed world artifacts:
- flat terrain
- uneven terrain patches
- ramps
- steps
- narrow passages
- gaps within safe bounds
- mixed traversal layouts

Common success metrics:
- forward progress
- fall rate
- episode completion rate
- posture stability
- traversal success on placed obstacles

Promotion examples:
- add a new traversal artifact only after success rate is above threshold
- increase terrain variability gradually
- keep obstacle dimensions within retrieved safe ranges from memory

Validation examples:
- steps are climbable within template bounds
- gaps are not wider than the current capability range
- the generated MJCF compiles and resets cleanly

### Template B: `pickup`
Goal: learn to grasp, lift, and place objects under increasing variation.

Allowed world artifacts:
- table scenes
- object spawn zones
- single object or multiple objects
- varied shapes and sizes
- clutter objects
- distractor objects
- tighter placement targets

Common success metrics:
- successful grasp rate
- lift stability
- placement accuracy
- task completion rate
- collision penalties

Promotion examples:
- start with one large centered object
- then vary object position
- then vary shape and orientation
- then add clutter and distractors
- finally tighten placement tolerances

Validation examples:
- spawned objects are reachable by the robot
- target zone is not intersecting with clutter
- object masses and sizes stay inside stable simulator bounds
- reward terms do not require unavailable signals

### Future templates
The same system can later support:
- `push`
- `stack`
- `maze_navigation`
- `door_opening`

The orchestration loop does not change; only the template registry grows.

---

## Tech Stack

| Component | Technology | Why |
|-----------|------------|-----|
| LLM brain | Gemini 3.5 Flash | Fast multimodal evaluation, structured JSON output, low latency |
| RL algorithm | Stable-Baselines3 PPO | Reliable baseline, checkpoint loading, easy wrapper integration |
| Simulator | MuJoCo 3.8.0 + Gymnasium | Fast CPU simulation, robotics-friendly assets, render support |
| Template layer | Python dataclasses + JSON Schema / Pydantic | Constrain Gemini generation into valid structured specs |
| Environment compiler | XML / MJCF builders plus template-specific asset composers | Build simulator worlds from structured specs |
| Validation | Python validator pipeline + simulator smoke tests | Catch invalid or impossible worlds before training |
| Memory | MongoDB Atlas | Structured episodic memory with retrieval across runs |
| Visual evaluation | MuJoCo EGL offscreen rendering -> Gemini image input | Let Gemini inspect behavior, not just metrics |
| Embeddings or retrieval keys | Metadata filters first, optional vector retrieval later | Keep hackathon version simple but extensible |
| Hardware | DGX Spark | Local PPO training and rendering, remote Gemini calls only |

---

## Core Principle: Store Structured Specs, Not Just Text

Gemini should not directly emit raw MJCF or arbitrary Python as its main output. Instead, it should emit structured artifacts that the system can validate and compile:

- `task_request`
- `template_selection`
- `world_spec`
- `reward_spec` or `reward_code`
- `validation_report`
- `training_run`
- `evaluation_report`
- `lesson`
- `curriculum_decision`

This is the difference between a controllable self-improving system and an unbounded prompt loop.

---

## Implementation

### File Structure

```text
rsiw/
├── config.py
├── template_registry.py
├── world_spec_schema.py
├── templates/
│   ├── base.py
│   ├── walking.py
│   └── pickup.py
├── world_generator.py
├── world_builder.py
├── validator.py
├── reward_generator.py
├── trainer.py
├── evaluator.py
├── curriculum_manager.py
├── memory.py
├── retriever.py
├── lesson_extractor.py
├── orchestrator.py
├── assets/
│   ├── walking/
│   └── pickup/
├── worlds/
├── logs/
├── renders/
└── README.md
```

### Module responsibilities

#### `template_registry.py`
Maps a user request to a template and returns the template object with:
- supported simulator backend
- embodiment
- world grammar
- reward contract
- evaluation metrics
- promotion thresholds

#### `world_spec_schema.py`
Defines the structured format that Gemini must output. This should include:
- template id
- world version id
- difficulty level
- artifact list
- spawn rules
- success criteria
- curriculum intent

#### `world_generator.py`
Prompts Gemini to generate the next `world_spec` using:
- the selected template
- recent memory
- recent validation failures
- the latest evaluation report

#### `world_builder.py`
Compiles a valid `world_spec` into simulator artifacts:
- MJCF/XML
- object placement files
- runtime config

#### `validator.py`
Runs the environment through a staged validation pipeline before training.

#### `reward_generator.py`
Prompts Gemini to generate a reward function constrained by:
- template signals
- allowed observation keys
- safety bounds
- known memory lessons

#### `trainer.py`
Runs PPO and manages:
- checkpoint loading
- vectorized environments
- logging
- per-template wrappers

#### `evaluator.py`
Captures:
- rollout frames or video
- scalar metrics
- success scores
- Gemini visual analysis

#### `curriculum_manager.py`
Decides whether to:
- promote difficulty
- keep the same environment and retry reward changes
- repair the world
- roll back to a safer previous level

#### `memory.py` and `retriever.py`
Store structured records in MongoDB and retrieve only the relevant slices back into Gemini prompts.

#### `orchestrator.py`
Owns the loop:
- select template
- retrieve memory
- generate world
- validate
- generate reward
- train
- evaluate
- store
- decide next step

---

## `config.py` - General Configuration

```python
"""Configuration for Recursive Self-Improving Worlds."""
import os

GEMINI_MODEL = "gemini-3.5-flash"
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

SIM_BACKEND = "mujoco"
DEFAULT_TEMPLATE = "walking"

PPO_TOTAL_TIMESTEPS = 50_000
PPO_N_ENVS = 8
EVAL_EPISODES = 10
MAX_WORLD_REPAIR_ATTEMPTS = 3
MAX_REWARD_REPAIR_ATTEMPTS = 2
MAX_WORLD_GENERATIONS = 5
MAX_REWARD_ITERS_PER_WORLD = 3

MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = "rsiw"

os.environ.setdefault("MUJOCO_GL", "egl")
```

Key change from the old plan: configuration is no longer tied to `Ant-v5`. Template selection controls the embodiment and simulator assets.

---

## `templates/base.py` - The Task Template Contract

```python
from dataclasses import dataclass, field

@dataclass
class TaskTemplate:
    template_id: str
    description: str
    simulator_backend: str
    base_env_id: str | None
    base_asset_path: str
    world_artifact_types: list[str]
    available_metrics: list[str]
    reward_inputs: list[str]
    promotion_thresholds: dict
    validation_rules: dict = field(default_factory=dict)

    def build_memory_query(self, task_request: str) -> dict:
        return {
            "template_id": self.template_id,
            "task_request": task_request,
        }

    def is_checkpoint_compatible(self, prev_run: dict | None) -> bool:
        if not prev_run:
            return False
        return prev_run.get("template_id") == self.template_id
```

This keeps the orchestration loop generic while letting each template define its own world grammar and success criteria.

---

## `templates/walking.py` - Walking Template

```python
from templates.base import TaskTemplate

WALKING_TEMPLATE = TaskTemplate(
    template_id="walking",
    description="Legged locomotion over increasingly varied terrain",
    simulator_backend="mujoco",
    base_env_id="Ant-v5",
    base_asset_path="./assets/walking/base_ant.xml",
    world_artifact_types=[
        "flat_patch",
        "bumpy_patch",
        "ramp",
        "step",
        "stairs",
        "narrow_passage",
        "gap",
    ],
    available_metrics=[
        "success_rate",
        "forward_distance",
        "fall_rate",
        "episode_return",
        "stability_score",
    ],
    reward_inputs=[
        "x_velocity",
        "posture_height",
        "action_penalty",
        "contact_signals",
    ],
    promotion_thresholds={
        "min_success_rate": 0.80,
        "max_fall_rate": 0.20,
        "min_stability_score": 0.70,
    },
    validation_rules={
        "max_step_height": 0.08,
        "max_gap_width": 0.40,
    },
)
```

---

## `templates/pickup.py` - Pickup Template

```python
from templates.base import TaskTemplate

PICKUP_TEMPLATE = TaskTemplate(
    template_id="pickup",
    description="Manipulation task for grasping, lifting, and placing objects",
    simulator_backend="mujoco",
    base_env_id=None,
    base_asset_path="./assets/pickup/base_pick_place.xml",
    world_artifact_types=[
        "table_scene",
        "spawn_zone",
        "target_zone",
        "object_set",
        "clutter_objects",
        "distractor_objects",
    ],
    available_metrics=[
        "success_rate",
        "grasp_rate",
        "lift_stability",
        "placement_accuracy",
        "collision_rate",
        "episode_return",
    ],
    reward_inputs=[
        "gripper_to_object_distance",
        "object_height",
        "target_distance",
        "grasp_contact",
        "collision_count",
    ],
    promotion_thresholds={
        "min_success_rate": 0.75,
        "max_collision_rate": 0.15,
        "min_placement_accuracy": 0.80,
    },
    validation_rules={
        "max_object_count": 6,
        "require_reachable_spawn": True,
    },
)
```

---

## `template_registry.py` - Request to Template Mapping

```python
from templates.walking import WALKING_TEMPLATE
from templates.pickup import PICKUP_TEMPLATE

TEMPLATES = {
    "walking": WALKING_TEMPLATE,
    "pickup": PICKUP_TEMPLATE,
}

def select_template(task_request: str):
    text = task_request.lower()
    if "pickup" in text or "pick up" in text or "grasp" in text:
        return TEMPLATES["pickup"]
    if "walk" in text or "locomotion" in text or "traverse" in text:
        return TEMPLATES["walking"]
    return TEMPLATES["walking"]
```

Hackathon note: keyword routing is enough for the first version. It can later be upgraded to LLM-based request classification.

---

## `world_spec_schema.py` - Structured World Specs

```python
from pydantic import BaseModel, Field

class ArtifactSpec(BaseModel):
    type: str
    params: dict
    purpose: str

class WorldSpec(BaseModel):
    template_id: str
    world_version: int
    difficulty_level: int = Field(ge=0)
    curriculum_goal: str
    artifacts: list[ArtifactSpec]
    success_criteria: dict
    validation_hints: dict = {}
```

Gemini should generate JSON conforming to this schema. The system should validate the schema before compiling any simulator assets.

---

## `world_generator.py` - Gemini World Design

```python
WORLD_DESIGN_PROMPT = """You are generating the next world for a task template.

== TASK REQUEST ==
{task_request}

== TEMPLATE ==
{template_summary}

== RELEVANT MEMORY ==
{memory_context}

== LAST EVALUATION ==
{latest_evaluation}

Requirements:
1. Output ONLY JSON for WorldSpec.
2. Stay within template artifact types and parameter ranges.
3. If the agent is doing well, increase complexity gradually.
4. If the previous world failed validation or was too hard, repair or reduce complexity.
5. Do not propose artifacts that the validator has repeatedly rejected.
"""
```

Important difference from the old plan: Gemini is not directly writing raw XML. It is producing a constrained `WorldSpec` that the system can validate and compile.

---

## `validator.py` - Validation Is a First-Class Stage

Validation must happen before PPO training, not only as a risk mitigation afterthought.

### Validation stages

#### 1. Schema validation
- does the JSON parse?
- are required fields present?
- are artifact types allowed by the template?

#### 2. Parameter bounds
- are numeric values inside template-defined ranges?
- are object counts within supported limits?
- do artifacts overlap invalidly?

#### 3. Compile check
- can `world_builder.py` compile the `WorldSpec` into simulator assets?
- does MuJoCo load the generated assets without errors?

#### 4. Runtime smoke test
- reset environment successfully
- step random actions for a few frames
- detect NaNs, explosions, or invalid contacts

#### 5. Task-specific feasibility checks
- walking: gaps and steps are within current safe curriculum bands
- pickup: at least one object is reachable, graspable, and not intersecting the table or target zone

#### 6. Reward validation
- reward code parses
- uses only allowed template signals
- returns bounded values
- does not depend on unavailable fields

### Validation result contract

```python
{
    "is_valid": False,
    "stage": "runtime_smoke_test",
    "errors": [
        "Environment reset succeeds but random rollout produces NaN contact forces at step 2"
    ],
    "repair_suggestions": [
        "Reduce object mass",
        "Increase spacing between clutter and target zone"
    ]
}
```

### Repair behavior
If validation fails:

1. store the failed attempt in MongoDB
2. feed the validation report back to Gemini
3. ask Gemini for a repaired `WorldSpec`
4. retry until `MAX_WORLD_REPAIR_ATTEMPTS`
5. if still invalid, revert to the last valid world or lower the requested difficulty

This lets memory learn not only from successful worlds, but also from invalid ones.

---

## `reward_generator.py` - Template-Constrained Reward Design

```python
REWARD_PROMPT = """You are writing a PPO reward function for a task template.

== TASK TEMPLATE ==
{template_summary}

== CURRENT WORLD SPEC ==
{world_spec}

== RELEVANT MEMORY ==
{memory_context}

== LAST EVALUATION ==
{latest_evaluation}

Rules:
1. Use only the allowed reward inputs listed by the template.
2. Keep reward magnitudes bounded.
3. Address observed failure modes from the latest evaluation.
4. If the current world is already hard enough, prefer reward fixes before harder worlds.
5. Output only Python defining:
def compute_reward(obs, info):
    ...
"""
```

Design principle:
- the template decides what signals are legal
- Gemini writes within that contract
- the validator checks the result before training

This avoids reward prompts that assume `Ant-v5` observation keys for every future task.

---

## `trainer.py` - PPO Training Across Templates

```python
def train_policy(template, reward_fn_code, built_world, prev_model_path=None):
    """
    Build template-specific train/eval environments, load PPO checkpoint if
    compatible, train for fixed timesteps, and return the new checkpoint path.
    """
    ...
```

Training logic:
- build env wrappers from the template, not from hard-coded walking assumptions
- reuse a checkpoint only if the template says embodiment and spaces are compatible
- log scalar metrics per run
- store all checkpoints in MongoDB metadata plus local disk paths

For the first version, PPO remains the single RL algorithm across templates. The architecture stays general even though the optimizer is fixed.

---

## `evaluator.py` - Quantitative and Visual Evaluation

The evaluator should produce a common report shape across templates, while allowing template-specific metrics.

### Standard evaluation fields
- `template_id`
- `world_version`
- `reward_version`
- `success_rate`
- `episode_return`
- `failure_modes`
- `confidence`
- `gemini_visual_summary`
- `promotion_recommendation`

### Template-specific examples

For `walking`:
- forward distance
- fall rate
- stability score
- obstacle traversal success

For `pickup`:
- grasp rate
- lift stability
- placement accuracy
- collision rate

### Visual evaluation prompt shape

```python
VISUAL_EVAL_PROMPT = """You are evaluating an RL agent in a generated world.

== TASK TEMPLATE ==
{template_summary}

== CURRENT WORLD ==
{world_summary}

== METRICS ==
{metrics_summary}

== EVALUATION GOALS ==
1. Describe what the agent is doing.
2. Identify failure modes visible in the rollout.
3. Judge whether the world is too easy, appropriate, or too hard.
4. Suggest reward changes if behavior is fixable without raising complexity.
5. Suggest world changes only if success thresholds indicate readiness.

Respond with JSON only.
"""
```

The old plan was visually grounded but locomotion-specific. The new plan keeps the multimodal idea while generalizing the report shape.

---

## `curriculum_manager.py` - Explicit Promotion Gates

The system must not rely on Gemini's intuition alone when deciding whether to add complexity.

### Promotion policy
Each template defines explicit thresholds. Example logic:

```python
def decide_next_step(template, evaluation_report, latest_validation):
    thresholds = template.promotion_thresholds

    if not latest_validation["is_valid"]:
        return {"action": "repair_world"}

    if evaluation_report["success_rate"] >= thresholds["min_success_rate"]:
        return {"action": "promote_complexity"}

    if evaluation_report.get("severe_regression", False):
        return {"action": "rollback_or_simplify"}

    return {"action": "retry_reward_or_more_training"}
```

### Curriculum actions
- `promote_complexity`: add new artifacts or more variation
- `hold_difficulty`: keep the same world and train longer
- `retry_reward`: keep the world, rewrite reward
- `repair_world`: adjust invalid or pathological world
- `rollback`: go back to last known valid and trainable world

### Why this matters
Without hard gates, the system may keep making worlds harder even when the policy is not actually ready. That breaks the recursive self-improvement story.

---

## MongoDB Memory: Retrieval, Not Just Logging

MongoDB should be used as a structured memory system, not a passive archive.

### Collections

#### `task_runs`
One document per user request.

Example fields:
- `task_run_id`
- `task_request`
- `template_id`
- `status`
- `started_at`
- `latest_world_version`
- `latest_reward_version`
- `best_checkpoint_path`

#### `world_versions`
One document per generated world attempt, including failed validations.

Example fields:
- `task_run_id`
- `template_id`
- `world_version`
- `world_spec`
- `compiled_asset_paths`
- `difficulty_level`
- `derived_from_world_version`
- `validation_status`
- `validation_report`
- `generation_rationale`

#### `reward_versions`
One document per reward revision.

Example fields:
- `task_run_id`
- `template_id`
- `world_version`
- `reward_version`
- `reward_code`
- `reward_summary`
- `allowed_inputs`
- `validator_result`

#### `training_runs`
One document per PPO run.

Example fields:
- `task_run_id`
- `template_id`
- `world_version`
- `reward_version`
- `checkpoint_in`
- `checkpoint_out`
- `ppo_config`
- `timesteps`
- `train_metrics`
- `wall_clock_seconds`

#### `evaluations`
One document per post-training evaluation.

Example fields:
- `task_run_id`
- `template_id`
- `world_version`
- `reward_version`
- `training_run_id`
- `success_rate`
- `metrics`
- `video_paths`
- `frame_paths`
- `gemini_report`

#### `lessons`
Reusable lessons extracted from runs.

Example fields:
- `template_id`
- `task_family`
- `lesson_type`
- `trigger`
- `lesson_text`
- `supporting_runs`
- `confidence`

Lesson types can include:
- `validation_failure`
- `reward_fix`
- `curriculum_step`
- `failure_mode`
- `safe_parameter_band`

#### `curriculum_events`
One document per curriculum decision.

Example fields:
- `task_run_id`
- `template_id`
- `world_version`
- `decision`
- `reason`
- `input_metrics`
- `applied_lessons`

---

## How Memory Should Be Retrieved

MongoDB memory is most useful when retrieval is selective and structured.

### Retrieval layers

#### Layer 1: Current run context
Retrieve the latest records for the current `task_run_id`:
- most recent world
- most recent reward
- most recent validation report
- most recent evaluation

This gives Gemini local continuity.

#### Layer 2: Same-template best prior cases
Retrieve high-performing examples for the same `template_id`:
- best successful worlds
- best rewards
- past curriculum transitions that worked

This helps Gemini reuse good patterns.

#### Layer 3: Similar failure retrieval
Retrieve lessons and records matching:
- validation failure type
- reward crash type
- regression after complexity jump
- visual failure pattern

This helps Gemini avoid repeating mistakes.

### Retrieval strategy for the hackathon version
Start with metadata filtering, not embeddings:
- filter by `template_id`
- filter by `lesson_type`
- sort by recency and success
- cap to small prompt budgets

Later, add vector retrieval if the project grows.

### Memory context builder

```python
def build_memory_context(task_run_id, template, latest_issue=None):
    current_run = get_recent_run_records(task_run_id)
    best_same_template = get_best_records(template.template_id)
    similar_failures = get_similar_failure_lessons(
        template.template_id, latest_issue
    )
    return render_memory_blocks(
        current_run=current_run,
        best_same_template=best_same_template,
        similar_failures=similar_failures,
    )
```

### Best use of MongoDB memory
The best use is not "store everything and dump it back into Gemini." The best use is:

1. store each artifact as a typed record
2. index by task, template, version, success, and failure type
3. retrieve only the most relevant examples
4. convert those records into concise decision support for Gemini

This keeps prompts grounded without bloating context windows.

---

## `lesson_extractor.py` - Reusable Learning From Experience

Gemini should extract lessons after evaluation and after repeated validation failures.

### Example lesson formats
- `Steps above 0.07m caused repeated falls for walking worlds at difficulty 2; keep first stair increment <= 0.05m.`
- `Pickup worlds with more than 4 clutter items before stable grasping caused regression; introduce clutter only after grasp rate >= 0.8.`
- `Reward versions that over-weighted collision penalties froze exploration in pickup tasks.`
- `World specs with narrow target zones and heavy distractors failed validation because reachability was lost.`

These lessons should be linked to supporting runs and scored by confidence.

---

## `orchestrator.py` - Main RSIW Loop

```python
def run(task_request: str):
    template = select_template(task_request)
    memory = EpisodicMemory()
    retriever = MemoryRetriever(memory)

    task_run = memory.start_task_run(task_request, template.template_id)
    prev_checkpoint = None
    latest_evaluation = None
    latest_validation = {"is_valid": True}

    for world_version in range(MAX_WORLD_GENERATIONS):
        memory_context = retriever.build_memory_context(
            task_run_id=task_run["task_run_id"],
            template=template,
            latest_issue=latest_validation.get("stage"),
        )

        world_spec = generate_world_spec(
            task_request, template, memory_context, latest_evaluation
        )

        validation = validate_world_spec(template, world_spec)
        memory.store_world_version(task_run, world_spec, validation)

        if not validation["is_valid"]:
            world_spec = repair_world_spec(...)
            validation = validate_world_spec(template, world_spec)
            memory.store_world_version(task_run, world_spec, validation)

        if not validation["is_valid"]:
            latest_validation = validation
            continue

        reward_code = generate_reward(
            template, world_spec, memory_context, latest_evaluation
        )
        reward_validation = validate_reward(template, reward_code)
        memory.store_reward_version(task_run, world_spec, reward_code, reward_validation)

        if not reward_validation["is_valid"]:
            reward_code = repair_reward(...)

        model_path, train_info = train_policy(
            template, reward_code, world_spec, prev_checkpoint
        )
        memory.store_training_run(task_run, train_info)

        evaluation = evaluate_policy(template, model_path, world_spec, reward_code)
        memory.store_evaluation(task_run, evaluation)

        lessons = extract_lessons(task_run, template, evaluation, validation)
        memory.store_lessons(lessons)

        decision = decide_next_step(template, evaluation, validation)
        memory.store_curriculum_event(task_run, decision, evaluation)

        latest_validation = validation
        latest_evaluation = evaluation
        prev_checkpoint = model_path

        if decision["action"] == "promote_complexity":
            continue
        if decision["action"] == "retry_reward_or_more_training":
            continue
        if decision["action"] == "rollback_or_simplify":
            prev_checkpoint = get_last_stable_checkpoint(task_run)
```

This is the generalized loop the old plan was missing.

---

## Example Curriculum Progressions

### Walking progression

```text
World 0: flat terrain
World 1: light unevenness
World 2: low ramps and single step
World 3: short staircase and narrow passage
World 4: mixed traversal with bounded gaps and turns
```

Promotion only occurs if:
- success rate >= 0.80
- fall rate <= 0.20
- stability score >= 0.70

Otherwise:
- retry reward
- train longer
- or simplify the last added artifact

### Pickup progression

```text
World 0: one large centered object on a clear table
World 1: same object with varied spawn position
World 2: multiple object shapes with the same placement target
World 3: light clutter and wider pose variation
World 4: distractors, tighter placement zones, and denser clutter
```

Promotion only occurs if:
- success rate >= 0.75
- collision rate <= 0.15
- placement accuracy >= 0.80

Otherwise:
- keep the same world
- revise reward shaping
- remove the last clutter increase

---

## Setup Instructions (DGX Spark, ARM64)

```bash
# 1. Create environment
conda create -n rsiw python=3.11 -y && conda activate rsiw

# 2. Install dependencies
pip install mujoco==3.8.0
pip install gymnasium[mujoco]
pip install stable-baselines3[extra]
pip install google-genai
pip install pymongo
pip install pydantic
pip install matplotlib pillow

# 3. Environment variables
export MUJOCO_GL=egl
export GEMINI_API_KEY="your-key"
export MONGO_URI="mongodb+srv://..."

# 4. Smoke test simulator + Gemini
python -c "
import torch
from google import genai
print(f'CUDA: {torch.cuda.get_device_name(0)}')
c = genai.Client()
r = c.models.generate_content(model='gemini-3.5-flash', contents='Say OK')
print(f'Gemini: {r.text}')
"

# 5. Run
python orchestrator.py --task 'build a walking agent'
python orchestrator.py --task 'build a robot pickup agent'
```

---

## 8-Hour Hackathon Timeline

| Time | Phase | Deliverable |
|------|-------|-------------|
| 0:00-0:45 | Setup | MuJoCo, SB3, Gemini, MongoDB verified on DGX Spark |
| 0:45-1:30 | Build | `templates/base.py`, `templates/walking.py`, `templates/pickup.py`, `template_registry.py` |
| 1:30-2:15 | Build | `world_spec_schema.py`, `world_generator.py`, `world_builder.py` |
| 2:15-3:00 | Build | `validator.py` with schema, compile, runtime, and reward checks |
| 3:00-3:45 | Build | `trainer.py` generalized PPO flow |
| 3:45-4:30 | Build | `evaluator.py` with scalar metrics and Gemini visual reports |
| 4:30-5:15 | Build | `memory.py`, `retriever.py`, `lesson_extractor.py` |
| 5:15-6:00 | Build | `curriculum_manager.py`, `orchestrator.py` |
| 6:00-6:30 | Test | End-to-end walking run with world validation and memory writes |
| 6:30-7:00 | Test | End-to-end pickup run with reward validation and retrieval |
| 7:00-7:30 | Viz | World/version timeline, evaluation summaries, memory inspection |
| 7:30-8:00 | Demo | Presentation, README, final polish |

---

## Gemini API Budget

| Phase | Calls per iteration | Tokens per call |
|-------|---------------------|-----------------|
| Template-aware world design | 1 | ~2,000 |
| World repair after validation failure | 0-1 | ~1,500 |
| Reward design | 1 | ~1,500 |
| Reward repair | 0-1 | ~1,000 |
| Visual evaluation | 1 | ~3,000 |
| Lesson extraction | 0.33 | ~1,500 |
| **Expected total for 5 worlds x 2 templates demo** | **~35-45 calls** | **well within free-tier scale** |

---

## Hackathon Resource Usage

| Partner | How Used |
|---------|----------|
| Google DeepMind / Gemini | Template selection support, world generation, world repair, reward writing, multimodal evaluation, lesson extraction |
| MongoDB Atlas | Structured episodic memory for worlds, validations, rewards, training runs, evaluations, and curriculum decisions |
| DGX Spark | Local PPO training and rendering on generated simulator worlds |
| DigitalOcean | Optional dashboard to inspect task runs, worlds, evaluation videos, and lesson history |

---

## Novelty Argument

1. **Generalized task-template architecture** - the same loop supports walking and pickup without rewriting the orchestration logic for each task.

2. **Validation before training** - Gemini-generated worlds are not trusted blindly. The system repairs or rejects invalid environments before wasting PPO time.

3. **Memory as decision support** - MongoDB stores structured artifacts and retrieves only relevant prior worlds, failures, and curriculum lessons back into Gemini prompts.

4. **Visual-in-the-loop evaluation** - Gemini watches the trained policy, not just scalar logs, and can connect visible failure modes to reward or world changes.

5. **Explicit promotion gates** - world complexity increases only when quantitative success criteria are met, which makes the self-improvement loop measurable and robust.

6. **Cross-run reusability** - lessons learned from one walking or pickup run can guide future runs of the same template instead of starting from zero each time.

---

## Risk Mitigations

| Risk | Mitigation |
|------|------------|
| Gemini generates invalid world specs | Schema validation, bounded params, compile checks, runtime smoke tests, repair loop, and fallback to last valid world |
| Gemini writes unsafe or broken reward code | Restrict allowed signals by template, parse and validate code, bound outputs, and repair on failure |
| Complexity rises too quickly | Template-specific hard promotion thresholds plus rollback or hold actions |
| Validation loops stall | Cap repair attempts, store failure type, and simplify the requested difficulty |
| MongoDB memory becomes noisy | Store typed records, index by template and failure type, retrieve only concise relevant slices |
| Cross-template contamination | Filter retrieval by `template_id` and `lesson_type`; do not mix pickup lessons into walking prompts unless explicitly allowed |
| Continuous training causes regression | Reuse checkpoints only when template-compatible, store stable checkpoints, and support rollback |
| Visual evaluation gives weak advice | Combine Gemini analysis with scalar success metrics; promotion depends on thresholds, not on narrative alone |
| Simulator instability in generated worlds | Run short random-action smoke tests before PPO and reject worlds with NaNs or unstable contacts |
| Pickup worlds become unreachable | Template validator checks spawn reachability, object-table intersection, and target accessibility before training |

---

## Acceptance Criteria

The finished RSIW system should clearly demonstrate:

1. A task request such as `build a walking agent` or `build a robot pickup agent` selects the correct template.
2. Gemini generates a structured world specification instead of unconstrained raw assets.
3. Every world is validated before PPO training.
4. Reward generation is constrained by template-specific allowed signals.
5. PPO training reuses checkpoints only when compatible with the template.
6. Evaluation combines rollout visuals with quantitative success metrics.
7. Complexity increases only when measurable success thresholds are satisfied.
8. MongoDB stores and retrieves worlds, validations, rewards, training runs, evaluations, lessons, and curriculum events.
9. The same orchestration code supports both walking and pickup without being hard-coded to either one.

---

## Summary

The original plan proved the shape of the loop but was effectively a locomotion demo. This generalized RSIW plan turns it into a reusable architecture:

- user request -> template
- template + memory -> world spec
- validation -> safe trainable environment
- reward generation -> PPO training
- evaluation -> memory update
- curriculum manager -> harder world only when earned

That is the right foundation for a recursive self-improving world system.
