from __future__ import annotations

from .templates import PICKUP_TEMPLATE, WALKING_TEMPLATE, TaskTemplate


TEMPLATES: dict[str, TaskTemplate] = {
    "walking": WALKING_TEMPLATE,
    "pickup": PICKUP_TEMPLATE,
}


def select_template(task_request: str) -> TaskTemplate:
    text = task_request.lower()
    if any(token in text for token in ("pickup", "pick up", "grasp", "place")):
        return PICKUP_TEMPLATE
    if any(token in text for token in ("walk", "locomotion", "traverse", "terrain")):
        return WALKING_TEMPLATE
    return WALKING_TEMPLATE
