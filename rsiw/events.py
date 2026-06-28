"""Lightweight event bus for streaming RSIW pipeline events to the UI."""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class PipelineEvent:
    event_type: str
    generation: int
    difficulty: int
    data: dict[str, Any]
    phase: int | None = None
    phase_name: str | None = None
    timestamp: str = field(default_factory=_utc_now)

    def to_json(self) -> str:
        return json.dumps(asdict(self))


# ---------------------------------------------------------------------------
# Singleton EventBus
# ---------------------------------------------------------------------------

class EventBus:
    """Thread-safe pub/sub bus.  Subscribers can be sync callables or async
    queues (asyncio.Queue).  The bus is safe to emit from background threads."""

    _instance: EventBus | None = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls) -> "EventBus":
        with cls._lock:
            if cls._instance is None:
                obj = super().__new__(cls)
                obj._subscribers: list[Callable[[PipelineEvent], None]] = []
                obj._queues: list[asyncio.Queue[PipelineEvent]] = []
                obj._sub_lock = threading.Lock()
                cls._instance = obj
        return cls._instance

    # -- registration --------------------------------------------------------

    def subscribe(self, callback: Callable[[PipelineEvent], None]) -> None:
        """Add a synchronous subscriber (called in the emitting thread)."""
        with self._sub_lock:
            self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[PipelineEvent], None]) -> None:
        with self._sub_lock:
            self._subscribers = [s for s in self._subscribers if s is not callback]

    def add_queue(self, q: "asyncio.Queue[PipelineEvent]") -> None:
        """Register an asyncio queue so async consumers can await events."""
        with self._sub_lock:
            self._queues.append(q)

    def remove_queue(self, q: "asyncio.Queue[PipelineEvent]") -> None:
        with self._sub_lock:
            self._queues = [x for x in self._queues if x is not q]

    def reset(self) -> None:
        """Clear all subscribers and queues (call between runs)."""
        with self._sub_lock:
            self._subscribers.clear()
            self._queues.clear()

    # -- emission ------------------------------------------------------------

    def emit(self, event: PipelineEvent) -> None:
        """Emit an event to all subscribers and queues."""
        with self._sub_lock:
            subs = list(self._subscribers)
            queues = list(self._queues)

        for cb in subs:
            try:
                cb(event)
            except Exception:
                pass

        for q in queues:
            try:
                # put_nowait works from any thread; the async consumer calls get()
                q.put_nowait(event)
            except Exception:
                pass

    # -- convenience helpers -------------------------------------------------

    def emit_run_start(self, task: str, template_id: str, llm_mode: str,
                       max_gens: int, max_difficulty: int) -> None:
        self.emit(PipelineEvent(
            event_type="run_start",
            generation=0,
            difficulty=0,
            data={
                "task": task,
                "template_id": template_id,
                "llm_mode": llm_mode,
                "max_generations": max_gens,
                "max_difficulty": max_difficulty,
            },
        ))

    def emit_generation_start(self, gen: int, total_gens: int,
                               difficulty: int, max_difficulty: int,
                               template_id: str) -> None:
        self.emit(PipelineEvent(
            event_type="generation_start",
            generation=gen,
            difficulty=difficulty,
            data={
                "total_generations": total_gens,
                "max_difficulty": max_difficulty,
                "template_id": template_id,
            },
        ))

    def emit_phase_start(self, gen: int, difficulty: int,
                          phase_num: int, phase_name: str, icon: str = "") -> None:
        self.emit(PipelineEvent(
            event_type="phase_start",
            generation=gen,
            difficulty=difficulty,
            phase=phase_num,
            phase_name=phase_name,
            data={"icon": icon},
        ))

    def emit_phase_output(self, gen: int, difficulty: int,
                           phase_num: int, phase_name: str,
                           **payload: Any) -> None:
        self.emit(PipelineEvent(
            event_type="phase_output",
            generation=gen,
            difficulty=difficulty,
            phase=phase_num,
            phase_name=phase_name,
            data=dict(payload),
        ))

    def emit_phase_complete(self, gen: int, difficulty: int,
                             phase_num: int, phase_name: str,
                             success: bool, summary: str = "") -> None:
        self.emit(PipelineEvent(
            event_type="phase_complete",
            generation=gen,
            difficulty=difficulty,
            phase=phase_num,
            phase_name=phase_name,
            data={"success": success, "summary": summary},
        ))

    def emit_training_progress(self, gen: int, difficulty: int,
                                timestep: int, total_timesteps: int,
                                mean_reward: float) -> None:
        self.emit(PipelineEvent(
            event_type="training_progress",
            generation=gen,
            difficulty=difficulty,
            phase=5,
            phase_name="SAC Training",
            data={
                "timestep": timestep,
                "total_timesteps": total_timesteps,
                "mean_reward": mean_reward,
                "progress": round(timestep / max(1, total_timesteps), 4),
            },
        ))

    def emit_evaluation_episode(self, gen: int, difficulty: int,
                                 episode: int, total_episodes: int,
                                 metrics: dict[str, Any]) -> None:
        self.emit(PipelineEvent(
            event_type="evaluation_episode",
            generation=gen,
            difficulty=difficulty,
            phase=6,
            phase_name="Evaluation",
            data={
                "episode": episode,
                "total_episodes": total_episodes,
                **metrics,
            },
        ))

    def emit_videos_ready(self, gen: int, difficulty: int,
                           video_paths: list[str],
                           episode_rewards: list[float]) -> None:
        self.emit(PipelineEvent(
            event_type="videos_ready",
            generation=gen,
            difficulty=difficulty,
            phase=6,
            phase_name="Evaluation",
            data={
                "video_paths": video_paths,
                "episode_rewards": episode_rewards,
            },
        ))

    def emit_generation_complete(self, gen: int, difficulty: int,
                                  decision: dict[str, Any],
                                  lessons: list[dict[str, Any]]) -> None:
        self.emit(PipelineEvent(
            event_type="generation_complete",
            generation=gen,
            difficulty=difficulty,
            data={"decision": decision, "lessons": lessons},
        ))

    def emit_run_complete(self, total_iterations: int,
                           run_id: str) -> None:
        self.emit(PipelineEvent(
            event_type="run_complete",
            generation=0,
            difficulty=0,
            data={"total_iterations": total_iterations, "run_id": run_id},
        ))


# Module-level singleton accessor
bus = EventBus()
