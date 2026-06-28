"""Test suite: unit, integration, and mocked backend tests."""

from __future__ import annotations

import json
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# ── Template selection ────────────────────────────────────────────────────────

class TestTemplateSelection(unittest.TestCase):
    def test_walking_keywords(self):
        from rsiw.template_registry import select_template
        for phrase in ("build a walking agent", "locomotion task", "ant robot"):
            t = select_template(phrase)
            self.assertEqual(t.template_id, "walking", phrase)

    def test_pickup_keywords(self):
        from rsiw.template_registry import select_template
        for phrase in ("build a robot pickup agent", "grasping task", "pick and place"):
            t = select_template(phrase)
            self.assertEqual(t.template_id, "pickup", phrase)

    def test_template_has_artifact_bounds(self):
        from rsiw.templates import WALKING_TEMPLATE, PICKUP_TEMPLATE
        self.assertIn("bumpy_patch", WALKING_TEMPLATE.artifact_bounds)
        self.assertIn("ramp", WALKING_TEMPLATE.artifact_bounds)
        self.assertIn("target_zone", PICKUP_TEMPLATE.artifact_bounds)

    def test_template_has_allowed_reward_inputs(self):
        from rsiw.templates import WALKING_TEMPLATE, PICKUP_TEMPLATE
        self.assertTrue(len(WALKING_TEMPLATE.allowed_reward_inputs) > 0)
        self.assertTrue(len(PICKUP_TEMPLATE.allowed_reward_inputs) > 0)


# ── World generator (heuristic) ───────────────────────────────────────────────

class TestWorldGeneratorHeuristic(unittest.TestCase):
    def setUp(self):
        from rsiw.world_generator import WorldGenerator
        self.gen = WorldGenerator(llm_client=None)

    def test_walking_generates_artifacts(self):
        from rsiw.templates import WALKING_TEMPLATE
        spec = self.gen.generate("build a walking agent", WALKING_TEMPLATE, difficulty_level=2, world_version=0)
        self.assertEqual(spec.template_id, "walking")
        self.assertGreater(len(spec.artifacts), 0)

    def test_pickup_generates_required_artifacts(self):
        from rsiw.templates import PICKUP_TEMPLATE
        spec = self.gen.generate("build a pickup agent", PICKUP_TEMPLATE, difficulty_level=0, world_version=0)
        types = {a.type for a in spec.artifacts}
        self.assertIn("object_set", types)
        self.assertIn("target_zone", types)


# ── Validator ─────────────────────────────────────────────────────────────────

class TestValidator(unittest.TestCase):
    def _walking_spec(self, artifacts=None, difficulty_level=1):
        from rsiw.models import ArtifactSpec, WorldSpec
        return WorldSpec(
            template_id="walking", world_version=0, difficulty_level=difficulty_level,
            curriculum_goal="walk", artifacts=artifacts or [
                ArtifactSpec("bumpy_patch", {"length": 10.0, "amplitude": 0.03}, "stones")
            ],
            success_criteria={},
        )

    def test_valid_walking_world(self):
        from rsiw.validator import validate_world
        from rsiw.templates import WALKING_TEMPLATE
        report = validate_world(WALKING_TEMPLATE, self._walking_spec())
        self.assertTrue(report.is_valid, report.errors)

    def test_invalid_ramp_grade(self):
        from rsiw.validator import validate_world
        from rsiw.models import ArtifactSpec
        from rsiw.templates import WALKING_TEMPLATE
        spec = self._walking_spec(
            [ArtifactSpec("ramp", {"length": 1.0, "height": 0.35}, "steep ramp")],
            difficulty_level=2,
        )
        report = validate_world(WALKING_TEMPLATE, spec)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("steep" in e.lower() or "grade" in e.lower() for e in report.errors))

    def test_level1_requires_bumpy_patch(self):
        from rsiw.validator import validate_world
        from rsiw.models import ArtifactSpec
        from rsiw.templates import WALKING_TEMPLATE
        spec = self._walking_spec(
            [ArtifactSpec("flat_patch", {"length": 10.0}, "just flat")],
            difficulty_level=1,
        )
        report = validate_world(WALKING_TEMPLATE, spec)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("bumpy_patch" in e for e in report.errors))

    def test_pickup_missing_object_set(self):
        from rsiw.validator import validate_world
        from rsiw.models import ArtifactSpec, WorldSpec
        from rsiw.templates import PICKUP_TEMPLATE
        spec = WorldSpec(
            template_id="pickup", world_version=0, difficulty_level=0,
            curriculum_goal="grasp", artifacts=[
                ArtifactSpec("table_scene", {"size": "medium"}, "table"),
                ArtifactSpec("target_zone", {"radius": 0.1}, "target"),
            ],
            success_criteria={},
        )
        report = validate_world(PICKUP_TEMPLATE, spec)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("object_set" in e for e in report.errors))

    def test_pickup_target_too_small(self):
        from rsiw.validator import validate_world
        from rsiw.models import ArtifactSpec, WorldSpec
        from rsiw.templates import PICKUP_TEMPLATE
        spec = WorldSpec(
            template_id="pickup", world_version=0, difficulty_level=0,
            curriculum_goal="grasp", artifacts=[
                ArtifactSpec("table_scene", {"size": "medium"}, "table"),
                ArtifactSpec("object_set", {"count": 1, "shape": "cube", "position_mode": "center"}, "obj"),
                ArtifactSpec("target_zone", {"radius": 0.01}, "tiny target"),
            ],
            success_criteria={},
        )
        report = validate_world(PICKUP_TEMPLATE, spec)
        self.assertFalse(report.is_valid)


class TestRewardValidator(unittest.TestCase):
    def _template(self):
        from rsiw.templates import WALKING_TEMPLATE
        return WALKING_TEMPLATE

    def test_valid_reward(self):
        from rsiw.validator import validate_reward
        from rsiw.models import RewardSpec
        code = textwrap.dedent("""
            def compute_reward(obs, info):
                forward = float(obs.get('x_velocity', 0.0))
                ctrl = float(obs.get('reward_ctrl', 0.0))
                total_reward = forward + 0.1 * ctrl
                return float(total_reward)
        """).strip()
        spec = RewardSpec(reward_version=1, code=code, allowed_inputs=[], rationale="")
        report = validate_reward(self._template(), spec)
        self.assertTrue(report.is_valid, report.errors)

    def test_syntax_error_reward(self):
        from rsiw.validator import validate_reward
        from rsiw.models import RewardSpec
        spec = RewardSpec(reward_version=1, code="def bad(", allowed_inputs=[], rationale="")
        report = validate_reward(self._template(), spec)
        self.assertFalse(report.is_valid)
        self.assertEqual(report.stage, "reward_syntax")

    def test_import_forbidden(self):
        from rsiw.validator import validate_reward
        from rsiw.models import RewardSpec
        code = "import os\ndef compute_reward(obs, info): return 0.0"
        spec = RewardSpec(reward_version=1, code=code, allowed_inputs=[], rationale="")
        report = validate_reward(self._template(), spec)
        self.assertFalse(report.is_valid)

    def test_missing_return(self):
        from rsiw.validator import validate_reward
        from rsiw.models import RewardSpec
        code = "def compute_reward(obs, info):\n    x = 1"
        spec = RewardSpec(reward_version=1, code=code, allowed_inputs=[], rationale="")
        report = validate_reward(self._template(), spec)
        self.assertFalse(report.is_valid)

    def test_dangerous_call(self):
        from rsiw.validator import validate_reward
        from rsiw.models import RewardSpec
        code = "def compute_reward(obs, info):\n    eval('1+1')\n    return 0.0"
        spec = RewardSpec(reward_version=1, code=code, allowed_inputs=[], rationale="")
        report = validate_reward(self._template(), spec)
        self.assertFalse(report.is_valid)


# ── Reward wrapper compile ────────────────────────────────────────────────────

class TestRewardWrapperCompile(unittest.TestCase):
    def test_compile_valid_fn(self):
        from rsiw.envs.reward_wrapper import compile_reward_fn
        code = "def compute_reward(obs, info):\n    return 1.0"
        fn = compile_reward_fn(code)
        self.assertEqual(fn({}, {}), 1.0)

    def test_compile_rejects_import(self):
        from rsiw.envs.reward_wrapper import compile_reward_fn
        with self.assertRaises(ValueError):
            compile_reward_fn("import os\ndef compute_reward(obs, info): return 0.0")

    def test_compile_rejects_missing_fn(self):
        from rsiw.envs.reward_wrapper import compile_reward_fn
        with self.assertRaises(ValueError):
            compile_reward_fn("x = 1")


# ── Pydantic schema validation ────────────────────────────────────────────────

class TestSchemas(unittest.TestCase):
    def test_world_spec_schema_valid(self):
        from rsiw.schemas import WorldSpecSchema
        data = {
            "template_id": "walking",
            "world_version": 0,
            "difficulty_level": 1,
            "curriculum_goal": "walk on ramps",
            "artifacts": [{"type": "ramp", "params": {"length": 2.0, "height": 0.2}, "purpose": "incline"}],
        }
        ws = WorldSpecSchema.model_validate(data)
        self.assertEqual(ws.template_id, "walking")

    def test_world_spec_schema_rejects_empty_artifacts(self):
        from rsiw.schemas import WorldSpecSchema
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            WorldSpecSchema.model_validate({
                "template_id": "walking", "world_version": 0,
                "difficulty_level": 0, "curriculum_goal": "walk",
                "artifacts": [],
            })

    def test_walking_eval_schema(self):
        from rsiw.schemas import WalkingEvalSchema
        data = {
            "success_rate": 0.8, "stability_score": 0.7, "fall_rate": 0.1,
            "forward_distance": 3.0, "failure_modes": [],
            "promotion_recommendation": "promote", "confidence": 0.9,
        }
        schema = WalkingEvalSchema.model_validate(data)
        self.assertEqual(schema.promotion_recommendation, "promote")


# ── LLM Parsers ───────────────────────────────────────────────────────────────

class TestLLMParsers(unittest.TestCase):
    def test_parse_world_spec(self):
        from rsiw.llm.parsers import parse_world_spec
        raw = {
            "template_id": "walking", "world_version": 0, "difficulty_level": 1,
            "curriculum_goal": "walk", "artifacts": [
                {"type": "ramp", "params": {"length": 2.0, "height": 0.2}, "purpose": "incline"}
            ], "rationale": "test",
        }
        spec = parse_world_spec(raw, world_version=1)
        self.assertEqual(spec.world_version, 1)
        self.assertEqual(len(spec.artifacts), 1)

    def test_parse_reward_spec(self):
        from rsiw.llm.parsers import parse_reward_spec
        code = "def compute_reward(obs, info):\n    return 1.0"
        raw = {"code": code, "allowed_inputs": ["obs"], "rationale": "test"}
        spec = parse_reward_spec(raw, reward_version=2)
        self.assertEqual(spec.reward_version, 2)
        self.assertIn("compute_reward", spec.code)

    def test_parse_lessons(self):
        from rsiw.llm.parsers import parse_lessons
        raw = [{"lesson_type": "curriculum_step", "lesson_text": "go slow", "confidence": 0.9}]
        lessons = parse_lessons(raw, "walking")
        self.assertEqual(len(lessons), 1)
        self.assertEqual(lessons[0].lesson_type, "curriculum_step")

    def test_parse_evaluation_walking(self):
        from rsiw.llm.parsers import parse_evaluation
        gemini_raw = {
            "gemini_visual_summary": "good", "promotion_recommendation": "promote",
            "failure_modes": [], "confidence": 0.9,
        }
        scalar_metrics = {
            "success_rate": 0.85, "stability_score": 0.8, "fall_rate": 0.1,
            "forward_distance": 4.0,
        }
        report = parse_evaluation(gemini_raw, scalar_metrics, "walking", world_version=0, reward_version=1)
        self.assertEqual(report.promotion_recommendation, "promote")
        # Scalar metrics must come from scalar_metrics, not gemini_raw
        self.assertAlmostEqual(report.metrics["fall_rate"], 0.1)


# ── Memory store (JSON mode) ──────────────────────────────────────────────────

class TestMemoryStoreJSON(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        from rsiw.config import load_settings
        # Force JSON mode by providing a bogus MONGO_URI
        import os
        os.environ.setdefault("MONGO_URI", "mongodb://localhost:19999")
        self.settings = load_settings(Path(self.tmp))

    def test_insert_and_list(self):
        from rsiw.memory import MemoryStore
        store = MemoryStore(self.settings)
        store.insert("evaluations", {"template_id": "walking", "success_rate": 0.9})
        records = store.list_collection("evaluations")
        self.assertEqual(len(records), 1)

    def test_recent_with_filter(self):
        from rsiw.memory import MemoryStore
        store = MemoryStore(self.settings)
        store.insert("evaluations", {"template_id": "walking", "success_rate": 0.7})
        store.insert("evaluations", {"template_id": "pickup", "success_rate": 0.6})
        records = store.recent("evaluations", limit=5, template_id="walking")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["template_id"], "walking")

    def test_start_task_run(self):
        from rsiw.memory import MemoryStore
        store = MemoryStore(self.settings)
        task = store.start_task_run("build a walking agent", "walking")
        self.assertTrue(task.task_run_id.startswith("task_"))
        runs = store.list_collection("task_runs")
        self.assertEqual(len(runs), 1)


# ── Curriculum manager ────────────────────────────────────────────────────────

class TestCurriculumManager(unittest.TestCase):
    def _make_eval(self, success_rate, recommendation):
        from rsiw.models import EvaluationReport
        return EvaluationReport(
            template_id="walking", world_version=0, reward_version=1,
            success_rate=success_rate, metrics={}, failure_modes=[],
            gemini_visual_summary="", promotion_recommendation=recommendation, confidence=0.8,
        )

    def _valid_report(self):
        from rsiw.models import ValidationReport
        return ValidationReport(is_valid=True, stage="world_valid")

    def test_promote(self):
        from rsiw.curriculum_manager import decide_next_step
        from rsiw.templates import WALKING_TEMPLATE
        decision = decide_next_step(
            WALKING_TEMPLATE, self._make_eval(0.85, "promote"), self._valid_report(), 1
        )
        self.assertEqual(decision.action, "promote_complexity")
        self.assertEqual(decision.target_difficulty, 2)

    def test_rollback(self):
        from rsiw.curriculum_manager import decide_next_step
        from rsiw.templates import WALKING_TEMPLATE
        decision = decide_next_step(
            WALKING_TEMPLATE, self._make_eval(0.3, "rollback"), self._valid_report(), 2
        )
        self.assertEqual(decision.action, "rollback_or_simplify")

    def test_repair_world_when_invalid(self):
        from rsiw.curriculum_manager import decide_next_step
        from rsiw.models import ValidationReport
        from rsiw.templates import WALKING_TEMPLATE
        invalid_report = ValidationReport(is_valid=False, stage="world_bounds", errors=["step too high"])
        decision = decide_next_step(
            WALKING_TEMPLATE, self._make_eval(0.5, "hold"), invalid_report, 1
        )
        self.assertEqual(decision.action, "repair_world")


# ── World builder (walking MJCF, no MuJoCo required) ─────────────────────────

class TestWorldBuilder(unittest.TestCase):
    def _walking_spec(self):
        from rsiw.models import ArtifactSpec, WorldSpec
        return WorldSpec(
            template_id="walking", world_version=0, difficulty_level=0,
            curriculum_goal="walk flat", artifacts=[
                ArtifactSpec("flat_patch", {"length": 6.0}, "base terrain"),
            ],
            success_criteria={},
        )

    def _pickup_spec(self):
        from rsiw.models import ArtifactSpec, WorldSpec
        return WorldSpec(
            template_id="pickup", world_version=0, difficulty_level=0,
            curriculum_goal="grasp", artifacts=[
                ArtifactSpec("table_scene", {"size": "medium"}, "table"),
                ArtifactSpec("object_set", {"count": 1, "shape": "cube", "position_mode": "center"}, "obj"),
                ArtifactSpec("target_zone", {"radius": 0.1}, "target"),
            ],
            success_criteria={},
        )

    def test_pickup_world_builder_writes_json(self):
        from rsiw.world_builder import build_world
        with tempfile.TemporaryDirectory() as tmp:
            settings_data_dir = Path(tmp) / ".rsiw_data"
            settings_data_dir.mkdir()
            path = build_world(self._pickup_spec(), settings_data_dir)
            self.assertTrue(Path(path).exists())
            config = json.loads(Path(path).read_text())
            self.assertIn("difficulty_level", config)
            self.assertEqual(config["object_count"], 1)

    def test_walking_world_builder_writes_xml(self):
        from rsiw.world_builder import build_world
        try:
            import gymnasium  # noqa
        except ImportError:
            self.skipTest("gymnasium not installed")
        try:
            from rsiw.world_builder import _find_halfcheetah_xml
            _find_halfcheetah_xml()
        except FileNotFoundError:
            self.skipTest("half_cheetah.xml not found")
        with tempfile.TemporaryDirectory() as tmp:
            settings_data_dir = Path(tmp) / ".rsiw_data"
            settings_data_dir.mkdir()
            path = build_world(self._walking_spec(), settings_data_dir)
            self.assertTrue(Path(path).exists())
            import xml.etree.ElementTree as ET
            tree = ET.parse(path)
            root = tree.getroot()
            self.assertIsNotNone(root.find("worldbody"))


# ── Reward generator heuristic ────────────────────────────────────────────────

class TestRewardGeneratorHeuristic(unittest.TestCase):
    def test_walking_reward_is_valid(self):
        from rsiw.reward_generator import RewardGenerator
        from rsiw.validator import validate_reward
        from rsiw.templates import WALKING_TEMPLATE
        from rsiw.models import ArtifactSpec, WorldSpec
        gen = RewardGenerator(llm_client=None)
        spec = WorldSpec("walking", 0, 0, "walk", [ArtifactSpec("flat_patch", {"length": 6}, "")], {})
        reward = gen.generate(WALKING_TEMPLATE, spec, reward_version=1, difficulty_level=0)
        report = validate_reward(WALKING_TEMPLATE, reward)
        self.assertTrue(report.is_valid, report.errors)

    def test_pickup_reward_is_valid(self):
        from rsiw.reward_generator import RewardGenerator
        from rsiw.validator import validate_reward
        from rsiw.templates import PICKUP_TEMPLATE
        from rsiw.models import ArtifactSpec, WorldSpec
        gen = RewardGenerator(llm_client=None)
        spec = WorldSpec("pickup", 0, 0, "grasp", [
            ArtifactSpec("table_scene", {"size": "medium"}, ""),
            ArtifactSpec("object_set", {"count": 1, "shape": "cube", "position_mode": "center"}, ""),
            ArtifactSpec("target_zone", {"radius": 0.1}, ""),
        ], {})
        reward = gen.generate(PICKUP_TEMPLATE, spec, reward_version=1, difficulty_level=0)
        report = validate_reward(PICKUP_TEMPLATE, reward)
        self.assertTrue(report.is_valid, report.errors)


# ── Mocked LLM integration ────────────────────────────────────────────────────

class TestMockedLLMWorldGeneration(unittest.TestCase):
    def _make_mock_llm(self):
        mock = MagicMock()
        mock.generate_json.return_value = {
            "template_id": "walking",
            "world_version": 0,
            "difficulty_level": 1,
            "curriculum_goal": "walk on ramps",
            "artifacts": [{"type": "ramp", "params": {"length": 2.0, "height": 0.2}, "purpose": "ramp"}],
            "success_criteria": {"min_success_rate": 0.8},
            "rationale": "test ramp world",
        }
        return mock

    def test_llm_world_generation(self):
        from rsiw.world_generator import WorldGenerator
        from rsiw.templates import WALKING_TEMPLATE
        gen = WorldGenerator(llm_client=self._make_mock_llm())
        spec = gen.generate("build walking agent", WALKING_TEMPLATE, difficulty_level=1, world_version=0)
        self.assertEqual(spec.template_id, "walking")
        self.assertEqual(spec.artifacts[0].type, "ramp")

    def test_llm_fallback_on_error(self):
        from rsiw.world_generator import WorldGenerator
        from rsiw.templates import WALKING_TEMPLATE
        mock = MagicMock()
        mock.generate_json.side_effect = RuntimeError("API error")
        gen = WorldGenerator(llm_client=mock)
        spec = gen.generate("build walking agent", WALKING_TEMPLATE, difficulty_level=0, world_version=0)
        self.assertEqual(spec.template_id, "walking")  # Fell back to heuristic


class TestMockedLLMRewardGeneration(unittest.TestCase):
    def test_llm_reward_generation(self):
        from rsiw.reward_generator import RewardGenerator
        from rsiw.templates import WALKING_TEMPLATE
        from rsiw.models import ArtifactSpec, WorldSpec
        mock = MagicMock()
        mock.generate_json.return_value = {
            "code": "def compute_reward(obs, info):\n    return 1.0",
            "allowed_inputs": ["obs"],
            "rationale": "simple reward",
        }
        gen = RewardGenerator(llm_client=mock)
        spec = WorldSpec("walking", 0, 0, "walk", [ArtifactSpec("flat_patch", {"length": 6}, "")], {})
        reward = gen.generate(WALKING_TEMPLATE, spec, reward_version=1, difficulty_level=0)
        self.assertIn("compute_reward", reward.code)


class TestMockedLLMLessonExtraction(unittest.TestCase):
    def test_lesson_extraction_with_mock_llm(self):
        from rsiw.lesson_extractor import LessonExtractor
        from rsiw.models import EvaluationReport, ValidationReport
        mock = MagicMock()
        mock.generate_json.return_value = [
            {"lesson_type": "curriculum_step", "lesson_text": "Test lesson.", "confidence": 0.9}
        ]
        extractor = LessonExtractor(llm_client=mock)
        eval_report = EvaluationReport(
            "walking", 0, 1, 0.85, {}, [], "good", "promote", 0.9
        )
        validation = ValidationReport(is_valid=True, stage="world_valid")
        lessons = extractor.extract("walking", eval_report, validation, "promote_complexity", 1)
        self.assertEqual(len(lessons), 1)
        self.assertEqual(lessons[0].lesson_type, "curriculum_step")


if __name__ == "__main__":
    unittest.main()
