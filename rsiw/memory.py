"""Structured memory store: local MongoDB primary, JSON fallback."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from .config import Settings
from .models import Lesson, TaskRun, new_id

log = logging.getLogger(__name__)

try:
    from pymongo import MongoClient, DESCENDING, ASCENDING
    from pymongo.collection import Collection
    HAS_MONGO = True
except ImportError:  # pragma: no cover
    HAS_MONGO = False

COLLECTIONS = (
    "task_runs",
    "world_versions",
    "reward_versions",
    "training_runs",
    "evaluations",
    "lessons",
    "curriculum_events",
)

_INDEXES: dict[str, list[tuple[str, list[tuple[str, Any]]]]] = {
    "task_runs": [
        ("task_run_id_unique", [("task_run_id", ASCENDING)]),
    ],
    "world_versions": [
        ("template_difficulty", [("template_id", ASCENDING), ("difficulty_level", ASCENDING)]),
        ("validation_status", [("validation_status", ASCENDING)]),
    ],
    "evaluations": [
        ("template_success", [("template_id", ASCENDING), ("success_rate", DESCENDING)]),
    ],
    "training_runs": [
        ("task_run_id", [("task_run_id", ASCENDING)]),
    ],
    "lessons": [
        ("template_type", [("template_id", ASCENDING), ("lesson_type", ASCENDING)]),
    ],
    "curriculum_events": [
        ("task_run_id", [("task_run_id", ASCENDING)]),
    ],
}


class MemoryStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.base_dir = settings.data_dir / "memory"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.mode = "json"
        self.db = None

        if HAS_MONGO:
            try:
                client = MongoClient(settings.mongo_uri, serverSelectionTimeoutMS=2000)
                client.admin.command("ping")
                self.db = client[settings.mongo_db]
                self._ensure_indexes()
                self.mode = "mongo"
                log.info("Memory: connected to MongoDB at %s / %s", settings.mongo_uri, settings.mongo_db)
            except Exception as exc:
                log.warning("MongoDB unavailable (%s); falling back to JSON store", exc)
                self.db = None
                self.mode = "json"

        for collection in COLLECTIONS:
            path = self.base_dir / f"{collection}.json"
            if not path.exists():
                path.write_text("[]\n")

    def _ensure_indexes(self) -> None:
        assert self.db is not None
        for coll_name, index_specs in _INDEXES.items():
            coll = self.db[coll_name]
            for idx_name, keys in index_specs:
                try:
                    coll.create_index(keys, name=idx_name, background=True)
                except Exception as exc:
                    log.debug("Index creation warning for %s.%s: %s", coll_name, idx_name, exc)

    def start_task_run(self, task_request: str, template_id: str) -> TaskRun:
        task_run = TaskRun(task_run_id=new_id("task"), task_request=task_request, template_id=template_id)
        self.insert("task_runs", task_run)
        return task_run

    def insert(self, collection: str, record: Any) -> dict[str, Any]:
        payload = _serialize(record)
        if self.mode == "mongo" and self.db is not None:
            self.db[collection].insert_one({k: v for k, v in payload.items() if k != "_id"})
        else:
            path = self.base_dir / f"{collection}.json"
            items = json.loads(path.read_text())
            items.append(payload)
            path.write_text(json.dumps(items, indent=2) + "\n")
        return payload

    def list_collection(self, collection: str) -> list[dict[str, Any]]:
        if self.mode == "mongo" and self.db is not None:
            return list(self.db[collection].find({}, {"_id": 0}))
        path = self.base_dir / f"{collection}.json"
        return json.loads(path.read_text())

    def recent(self, collection: str, limit: int = 5, **filters: Any) -> list[dict[str, Any]]:
        if self.mode == "mongo" and self.db is not None:
            query = {k: v for k, v in filters.items()}
            return list(self.db[collection].find(query, {"_id": 0}).sort("_id", DESCENDING).limit(limit))
        records = self.list_collection(collection)
        filtered = [r for r in records if _matches(r, filters)]
        return filtered[-limit:]

    def best(
        self, collection: str, sort_key: str, limit: int = 3, descending: bool = True, **filters: Any
    ) -> list[dict[str, Any]]:
        direction = -1 if descending else 1
        if self.mode == "mongo" and self.db is not None:
            query = {k: v for k, v in filters.items()}
            mongo_dir = DESCENDING if descending else ASCENDING
            return list(self.db[collection].find(query, {"_id": 0}).sort(sort_key, mongo_dir).limit(limit))
        records = [r for r in self.list_collection(collection) if _matches(r, filters)]
        return sorted(records, key=lambda r: r.get(sort_key, 0), reverse=descending)[:limit]


def _serialize(record: Any) -> dict[str, Any]:
    if is_dataclass(record):
        return asdict(record)
    if isinstance(record, dict):
        return record
    raise TypeError(f"Unsupported record type: {type(record)!r}")


def _matches(record: dict[str, Any], filters: dict[str, Any]) -> bool:
    return all(record.get(key) == value for key, value in filters.items())


def build_lessons(
    template_id: str,
    evaluation: dict[str, Any],
    validation_errors: list[str],
) -> list[Lesson]:
    lessons: list[Lesson] = []
    if validation_errors:
        lessons.append(Lesson(
            lesson_type="validation_failure",
            lesson_text="Keep generated artifacts inside template bounds before training.",
            confidence=0.8,
            template_id=template_id,
        ))
    if evaluation.get("success_rate", 0.0) >= 0.75:
        lessons.append(Lesson(
            lesson_type="curriculum_step",
            lesson_text="Promote complexity only after the current world is consistently solved.",
            confidence=0.82,
            template_id=template_id,
        ))
    return lessons
