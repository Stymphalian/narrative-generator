"""Tests for the NarrativeGenerator public API."""

import json
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import dspy
import pytest

from narrative_generator.generator import (
    NarrativeGenerator,
    validate_input,
)
from narrative_generator.schemas import (
    InputSchema,
    OutputSchema,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _load(name: str) -> dict:
    with open(FIXTURES_DIR / name) as f:
        return json.load(f)


# ── Mock LM for DSPy ────────────────────────────────────────────────────────


class MockLM(dspy.BaseLM):
    """Mock LM with minimal interface for DSPy."""

    def __init__(self):
        self.kwargs = {}
        self.model = "mock"
        self.model_type = "chat"

    def forward(self, prompt=None, messages=None, **kwargs):
        return ["mock"]

    def __call__(self, prompt=None, messages=None, **kwargs):
        return ["mock"]


# ── validate_input ──────────────────────────────────────────────────────────


class TestValidateInput:
    def test_valid_file(self):
        path = FIXTURES_DIR / "valid_minimal.json"
        schema = validate_input(path)
        assert isinstance(schema, InputSchema)
        assert len(schema.people) == 1

    def test_invalid_file_raises(self):
        path = FIXTURES_DIR / "invalid_missing_people.json"
        with pytest.raises(Exception):
            validate_input(path)

    def test_file_not_found_raises(self):
        with pytest.raises(FileNotFoundError):
            validate_input(Path("/nonexistent/path.json"))

    def test_bad_json_raises(self):
        tmp = Path("/tmp/test_bad_json.json")
        tmp.write_text("not valid json")
        with pytest.raises(Exception):
            validate_input(tmp)
        tmp.unlink(missing_ok=True)

    def test_validates_startup_sprint(self):
        path = FIXTURES_DIR / "startup_sprint.json"
        schema = validate_input(path)
        assert len(schema.people) == 5
        assert len(schema.artifacts) == 3
        assert schema.narrative is not None


# ── NarrativeGenerator ──────────────────────────────────────────────────────


class TestNarrativeGeneratorInit:
    def test_init_accepts_lm(self):
        """NarrativeGenerator.__init__ accepts a dspy.LM."""
        gen = NarrativeGenerator(lm=dspy.LM(model="openai/gpt-4o-mini"))
        assert gen.orchestrator is not None


class TestNarrativeGeneratorGenerate:
    def _mock_output(self) -> OutputSchema:
        from narrative_generator.schemas import OutputMeta, ValidationReport

        return OutputSchema(
            meta=OutputMeta(
                generated_at=datetime.now(),
                model="mock",
                temperature=0.7,
                seed=None,
                phases=[],
            ),
            artifacts=[],
            validation=ValidationReport(passed=True),
        )

    def test_generate_accepts_dict(self, tmp_path):
        """Generate accepts a raw dict and returns OutputSchema."""
        data = _load("valid_minimal.json")
        data["options"]["output"] = str(tmp_path / "out.json")
        gen = NarrativeGenerator(lm=MockLM())
        gen.orchestrator.forward = MagicMock(return_value=self._mock_output())
        result = gen.generate(data)
        assert isinstance(result, OutputSchema)

    def test_generate_accepts_input_schema(self, tmp_path):
        """Generate accepts an InputSchema and returns OutputSchema."""
        schema = validate_input(FIXTURES_DIR / "valid_minimal.json")
        schema.options.output = tmp_path / "out.json"
        gen = NarrativeGenerator(lm=MockLM())
        gen.orchestrator.forward = MagicMock(return_value=self._mock_output())
        result = gen.generate(schema)
        assert isinstance(result, OutputSchema)

    def test_generate_saves_output(self, tmp_path):
        """Output is saved to the path specified in options."""
        out_path = tmp_path / "output.json"
        data = _load("valid_minimal.json")
        data["options"]["output"] = str(out_path)
        gen = NarrativeGenerator(lm=MockLM())
        gen.orchestrator.forward = MagicMock(return_value=self._mock_output())
        gen.generate(data)
        assert out_path.exists()
        saved = json.loads(out_path.read_text())
        assert "meta" in saved
        assert "artifacts" in saved
        assert "validation" in saved

    def test_output_save_writes_json(self, tmp_path):
        """OutputSchema.save() writes the expected JSON."""
        output = self._mock_output()
        out_path = tmp_path / "test_output.json"
        output.save(out_path)
        assert out_path.exists()
        data = json.loads(out_path.read_text())
        assert "meta" in data
        assert "artifacts" in data
        assert "validation" in data


class TestHelpers:
    def test_validate_input_function(self):
        """Standalone validate_input works."""
        schema = validate_input(FIXTURES_DIR / "valid_minimal.json")
        assert isinstance(schema, InputSchema)
