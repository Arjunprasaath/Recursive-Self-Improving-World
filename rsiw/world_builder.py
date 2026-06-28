"""Compile WorldSpec into real simulator artifacts.

Walking  → modifies a copy of the HalfCheetah MJCF with physical terrain bodies.
Pickup   → writes a JSON config file consumed by the pickup env wrapper.
"""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from .models import ArtifactSpec, WorldSpec


# ── Asset discovery ───────────────────────────────────────────────────────────

def _find_halfcheetah_xml() -> Path:
    """Return the path to gymnasium's bundled half_cheetah.xml."""
    try:
        import gymnasium  # noqa: PLC0415
        candidate = (
            Path(gymnasium.__file__).parent / "envs" / "mujoco" / "assets" / "half_cheetah.xml"
        )
        if candidate.exists():
            return candidate
    except ImportError:
        pass
    raise FileNotFoundError(
        "Cannot locate half_cheetah.xml from gymnasium installation. "
        "Install with: pip install 'gymnasium[mujoco]'"
    )


def _find_fetch_xml() -> Path | None:
    """Return gymnasium-robotics Fetch MJCF if available."""
    try:
        import gymnasium_robotics  # noqa: PLC0415
        base = Path(gymnasium_robotics.__file__).parent
        candidate = base / "envs" / "robot_env" / "assets" / "fetch" / "pick_and_place.xml"
        if candidate.exists():
            return candidate
        # Try alternate path in newer versions
        for p in base.rglob("pick_and_place.xml"):
            return p
    except ImportError:
        pass
    return None


# ── Walking MJCF compiler ─────────────────────────────────────────────────────

def _terrain_bodies(artifacts: list[ArtifactSpec]) -> list[ET.Element]:
    """Build MuJoCo body elements for each terrain artifact."""
    bodies: list[ET.Element] = []
    # Spawn/path alignment policy:
    # - First challenge appears very close to spawn.
    # - All primary obstacles are centered on agent forward path (y ~= 0).
    x_cursor = 0.6

    for art in artifacts:
        t = art.type
        p = art.params

        if t == "flat_patch":
            x_cursor += float(p.get("length", 6.0))

        elif t == "bumpy_patch":
            length = float(p.get("length", 6.0))
            amplitude = float(p.get("amplitude", 0.02))
            n_bumps = max(3, int(length * 2))
            import random
            rng = random.Random(42)
            for i in range(n_bumps):
                # Keep bumps on the forward path: dense around centerline y=0.
                bx = x_cursor + (i + 0.5) * (length / n_bumps)
                by = rng.uniform(-0.2, 0.2)
                r = rng.uniform(0.05, 0.12)
                bz = amplitude * rng.uniform(0.5, 1.0)
                b = ET.Element("body", name=f"bump_{len(bodies)}_{i}", pos=f"{bx:.3f} {by:.3f} {bz:.3f}")
                ET.SubElement(b, "geom", type="sphere", size=f"{r:.3f}",
                              rgba="0.65 0.65 0.75 1", contype="1", conaffinity="1")
                bodies.append(b)
            x_cursor += length

        elif t == "ramp":
            length = float(p.get("length", 2.0))
            height = float(p.get("height", 0.2))
            angle_deg = math.degrees(math.atan2(height, length))
            cx = x_cursor + length / 2
            cz = height / 2
            half_diag = math.sqrt(length**2 + height**2) / 2 + 0.05
            b = ET.Element("body", name=f"ramp_{len(bodies)}",
                           pos=f"{cx:.3f} 0 {cz:.3f}",
                           euler=f"0 {angle_deg:.3f} 0")
            ET.SubElement(b, "geom", type="box",
                          size=f"{half_diag:.3f} 2.0 0.02",
                          rgba="0.7 0.5 0.5 1", contype="1", conaffinity="1")
            bodies.append(b)
            x_cursor += length

        elif t == "step":
            height = float(p.get("height", 0.04))
            # Keep steps near the current progression point, even if LLM emits large absolute x_pos.
            requested_x = float(p.get("x_pos", x_cursor))
            x_pos = min(max(requested_x, x_cursor), x_cursor + 2.0)
            b = ET.Element("body", name=f"step_{len(bodies)}",
                           pos=f"{x_pos:.3f} 0 {height / 2:.3f}")
            ET.SubElement(b, "geom", type="box",
                          size=f"0.5 2.0 {height / 2:.3f}",
                          rgba="0.6 0.6 0.85 1", contype="1", conaffinity="1")
            bodies.append(b)
            x_cursor = x_pos + 1.0

        elif t == "stairs":
            n_steps = int(p.get("count", 3))
            step_height = float(p.get("step_height", 0.04))
            step_depth = float(p.get("step_depth", 0.4))
            for i in range(n_steps):
                bx = x_cursor + i * step_depth + step_depth / 2
                h = (i + 1) * step_height
                b = ET.Element("body", name=f"stair_{len(bodies)}_{i}",
                               pos=f"{bx:.3f} 0 {h / 2:.3f}")
                ET.SubElement(b, "geom", type="box",
                              size=f"{step_depth / 2:.3f} 2.0 {h / 2:.3f}",
                              rgba="0.55 0.65 0.8 1", contype="1", conaffinity="1")
                bodies.append(b)
            x_cursor += n_steps * step_depth

        elif t == "narrow_passage":
            width = float(p.get("width", 0.9))
            length = float(p.get("length", 2.0))
            wall_y = width / 2 + 0.25
            for side, sy in [("L", wall_y), ("R", -wall_y)]:
                b = ET.Element("body", name=f"wall_{len(bodies)}_{side}",
                               pos=f"{x_cursor + length / 2:.3f} {sy:.3f} 0.3")
                ET.SubElement(b, "geom", type="box",
                              size=f"{length / 2:.3f} 0.25 0.3",
                              rgba="0.5 0.7 0.5 1", contype="1", conaffinity="1")
                bodies.append(b)
            x_cursor += length

        elif t == "gap":
            gap_width = float(p.get("width", 0.25))
            platform_h = 0.05
            for side, bx in [("pre", x_cursor - 0.5), ("post", x_cursor + gap_width + 0.5)]:
                b = ET.Element("body", name=f"gap_{len(bodies)}_{side}",
                               pos=f"{bx:.3f} 0 {platform_h / 2:.3f}")
                ET.SubElement(b, "geom", type="box",
                              size=f"0.5 2.0 {platform_h / 2:.3f}",
                              rgba="0.8 0.6 0.4 1", contype="1", conaffinity="1")
                bodies.append(b)
            x_cursor += gap_width + 1.0

    return bodies


def _build_walking_xml(world_spec: WorldSpec, dest: Path) -> Path:
    base_xml = _find_halfcheetah_xml()
    out_path = dest / f"halfcheetah_world_{world_spec.world_version}_d{world_spec.difficulty_level}.xml"
    shutil.copy(base_xml, out_path)

    tree = ET.parse(out_path)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("half_cheetah.xml has no worldbody element")

    for body_el in _terrain_bodies(world_spec.artifacts):
        worldbody.append(body_el)

    tree.write(str(out_path), encoding="unicode", xml_declaration=True)
    return out_path


# ── Pickup config compiler ────────────────────────────────────────────────────

_VALID_SHAPES = {"cube", "sphere", "cylinder"}
_VALID_COLORS = {"red", "blue", "green", "yellow", "purple", "orange"}
_VALID_SIZES = {"small", "medium", "large"}


def _build_pickup_config(world_spec: WorldSpec, dest: Path) -> Path:
    out_path = dest / f"pickup_config_{world_spec.world_version}_d{world_spec.difficulty_level}.json"
    config: dict[str, Any] = {
        "difficulty_level": world_spec.difficulty_level,
        "curriculum_goal": world_spec.curriculum_goal,
    }
    for art in world_spec.artifacts:
        if art.type == "object_set":
            config["object_count"] = int(art.params.get("count", 1))
            shape = str(art.params.get("shape", "cube")).lower()
            config["object_shape"] = shape if shape in _VALID_SHAPES else "cube"
            config["position_mode"] = art.params.get("position_mode", "center")
            color = str(art.params.get("color", "red")).lower()
            config["object_color"] = color if color in _VALID_COLORS else "red"
            size = str(art.params.get("size", "medium")).lower()
            config["object_size"] = size if size in _VALID_SIZES else "medium"
        elif art.type == "target_zone":
            config["target_radius"] = float(art.params.get("radius", 0.05))
        elif art.type == "clutter_objects":
            config["clutter_count"] = int(art.params.get("count", 0))
        elif art.type == "distractor_objects":
            config["distractor_count"] = int(art.params.get("count", 0))
    config.setdefault("object_count", 1)
    config.setdefault("object_shape", "cube")
    config.setdefault("object_color", "red")
    config.setdefault("object_size", "medium")
    config.setdefault("position_mode", "center")
    config.setdefault("target_radius", 0.05)
    config.setdefault("clutter_count", 0)
    config.setdefault("distractor_count", 0)
    out_path.write_text(json.dumps(config, indent=2))
    return out_path


# ── Public API ────────────────────────────────────────────────────────────────

def build_world(world_spec: WorldSpec, data_dir: Path) -> str:
    worlds_dir = data_dir / "worlds"
    worlds_dir.mkdir(exist_ok=True)

    if world_spec.template_id == "walking":
        path = _build_walking_xml(world_spec, worlds_dir)
    else:
        path = _build_pickup_config(world_spec, worlds_dir)

    return str(path)
