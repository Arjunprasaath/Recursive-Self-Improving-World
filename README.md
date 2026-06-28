# Recursive Self-Improving Worlds (RSIW)

A generalized RL curriculum system that uses **Vertex AI Gemini** to design environments, write reward functions, and extract lessons — training real PPO agents in **MuJoCo** via **Stable-Baselines3**, with structured history stored in **MongoDB**.

---

## Architecture

```
TaskRequest
  → Template Selection (walking | pickup)
  → Memory Retrieval (MongoDB)
  → Gemini: World Design (MJCF / config)
  → World Validation (schema → bounds → compile → MuJoCo smoke test)
    └─ repair loop (Gemini) if invalid
  → Gemini: Reward Design (Python function)
  → Reward Validation (AST analysis)
    └─ repair loop (Gemini) if invalid
  → PPO Training (Stable-Baselines3 + Gymnasium/MuJoCo)
  → Evaluation (real rollouts → frame capture → Gemini multimodal)
  → Lesson Extraction (Gemini)
  → Curriculum Decision (promote / hold / rollback)
  → [loop with increased difficulty]
```

---

## Quick Setup

### 1. Create and activate a virtual environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -e ".[dev]"
```

For headless MuJoCo rendering (server / DGX):
```bash
export MUJOCO_GL=egl
```

### 3. Start local MongoDB

```bash
# Using Docker (easiest):
docker run -d --name mongo-rsiw -p 27017:27017 mongo:7

# Or install natively and start:
# mongod --dbpath /tmp/rsiw-mongo
```

### 4. Set up Vertex AI (Gemini)

You need a GCP project with the **Generative Language API** enabled.

```bash
# Install gcloud CLI if not already present:
# https://cloud.google.com/sdk/docs/install

# Authenticate:
gcloud auth application-default login

# Set environment variables:
export GOOGLE_CLOUD_PROJECT=your-project-id       # your GCP Project ID
export GOOGLE_CLOUD_LOCATION=us-central1
export GOOGLE_GENAI_USE_VERTEXAI=true
export MONGO_URI=mongodb://localhost:27017
```

Or copy `.env.example` to `.env` and fill in your values, then:
```bash
set -a && source .env && set +a
```

### 5. Run a task

```bash
python -m rsiw --task "build a walking agent"
python -m rsiw --task "build a robot pickup agent"

# Or via the script:
rsiw --task "build a walking agent"
```

### 6. Run tests

```bash
# Fast unit tests (no Vertex AI or MuJoCo required):
pytest tests/ -v

# With MuJoCo environment tests (requires gymnasium[mujoco]):
pytest tests/ -v -m "not slow"
```

---

## Environment Variables Reference

| Variable | Default | Description |
|---|---|---|
| `GOOGLE_CLOUD_PROJECT` | *(required)* | GCP project ID for Vertex AI |
| `GOOGLE_CLOUD_LOCATION` | `us-central1` | Vertex AI region |
| `GOOGLE_GENAI_USE_VERTEXAI` | `false` | Set `true` to use Vertex AI |
| `GEMINI_API_KEY` | — | Alternative: use AI Studio key (non-Vertex) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model name |
| `MONGO_URI` | `mongodb://localhost:27017` | MongoDB connection URI |
| `MONGO_DB` | `rsiw` | MongoDB database name |
| `RSIW_MAX_WORLD_GENERATIONS` | `5` | Max outer loop iterations |
| `RSIW_MAX_WORLD_REPAIRS` | `2` | Max world repair attempts per iteration |
| `RSIW_MAX_REWARD_REPAIRS` | `1` | Max reward repair attempts |
| `RSIW_PPO_TIMESTEPS` | `50000` | Timesteps per PPO training run |
| `RSIW_PPO_N_ENVS` | `4` | Parallel PPO environments |
| `RSIW_EVAL_EPISODES` | `5` | Rollout episodes for evaluation |
| `RSIW_FRAMES_PER_EVAL` | `20` | Frames sent to Gemini for visual eval |
| `MUJOCO_GL` | — | Set `egl` for headless GPU rendering |

---

## Module Structure

```
rsiw/
├── __main__.py            # CLI entry point
├── orchestrator.py        # Main loop with repair + curriculum logic
├── config.py              # Settings from environment variables
├── models.py              # Internal dataclass models
├── schemas.py             # Pydantic schemas for LLM I/O validation
├── template_registry.py   # Maps task requests to templates
├── templates/
│   ├── base.py            # TaskTemplate dataclass
│   ├── walking.py         # Walking (Ant locomotion) template
│   └── pickup.py          # Pickup (FetchPickAndPlace) template
├── llm/
│   ├── client.py          # Vertex AI / AI Studio Gemini client
│   ├── prompts.py         # All prompt templates
│   └── parsers.py         # Parse + validate LLM JSON → internal models
├── world_generator.py     # Gemini world design (heuristic fallback)
├── world_builder.py       # Compile WorldSpec → MJCF XML / config JSON
├── reward_generator.py    # Gemini reward function generation
├── validator.py           # Staged pipeline: schema→bounds→compile→smoke
├── envs/
│   ├── reward_wrapper.py  # Safe execution of LLM-generated rewards
│   ├── walking_env.py     # HalfCheetah-v5 + custom MJCF + reward wrapper
│   └── pickup_env.py      # FetchPickAndPlace-v3 + difficulty wrapper
├── trainer.py             # Real SB3 PPO training with checkpoints
├── evaluator.py           # Rollouts + frame capture + Gemini visual eval
├── lesson_extractor.py    # Gemini lesson extraction (rule-based fallback)
├── curriculum_manager.py  # Promote / hold / rollback decisions
├── memory.py              # MongoDB primary store (JSON fallback + indexes)
└── retriever.py           # Layered context retrieval for Gemini prompts
```

---

## Heuristic Mode (no Gemini)

If Gemini is unavailable or not configured, the system falls back to deterministic heuristic generators for world design, reward functions, and lessons. PPO training and MuJoCo physics remain real in all modes.

---

## Artifacts

All run artifacts are stored under `.rsiw_data/`:

```
.rsiw_data/
├── worlds/       # Generated MJCF XMLs (walking) / JSON configs (pickup)
├── checkpoints/  # SB3 PPO model checkpoints per run
├── renders/      # Evaluation rollout frames (JPEGs) sent to Gemini
├── logs/         # TensorBoard logs per training run
└── memory/       # JSON fallback store (when MongoDB is unavailable)
```

MongoDB collections: `task_runs`, `world_versions`, `reward_versions`, `training_runs`, `evaluations`, `lessons`, `curriculum_events`.
