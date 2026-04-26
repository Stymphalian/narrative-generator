"""Tests for DSPy Signatures."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

import dspy
import pytest

from narrative_generator.schemas import (
    ArtifactDefinition,
    ArtifactInstance,
    ConstraintViolation,
    DecompositionSchema,
    GeneratedArtifact,
    GenerationHints,
    Person,
)
from narrative_generator.signatures import (
    ArtifactGenerator,
    CoherenceValidator,
    NarrativeDecomposer,
)

# ── Mock helpers ────────────────────────────────────────────────────────────


class MockLM(dspy.BaseLM):
    """A mock LM that returns canned string responses, bypassing DSPy
    response processing.
    """

    def __init__(self, response: str):
        self.response = response
        self.kwargs = {}
        self.model = "mock"
        self.model_type = "chat"

    def forward(self, prompt=None, messages=None, **kwargs):
        return self.response

    def __call__(self, prompt=None, messages=None, **kwargs):
        # Bypass BaseLM.__call__ which expects OpenAI-style responses
        return [self.response]


# Pre-built responses — output fields now use native JSON (not double-encoded)
# since DSPy's Pydantic adapter parses them directly into model objects.
DECOMPOSITION_RESPONSE = r"""{
    "reasoning": "The narrative spans two weeks with distinct activities.",
    "decomposition": {
        "phases": [
            {
                "label": "Week 1 — Research",
                "start": "2026-01-01T09:00:00",
                "end": "2026-01-03T17:00:00",
                "description": "Research phase",
                "people_involved": ["Alice"]
            },
            {
                "label": "Week 2 — Build",
                "start": "2026-01-04T09:00:00",
                "end": "2026-01-07T17:00:00",
                "description": "Building phase",
                "people_involved": ["Alice", "Bob"]
            }
        ]
    }
}"""

GENERATOR_RESPONSE = r"""{
    "reasoning": "Three tickets are needed for the sprint.",
    "new_artifacts": [
        {
            "created_at": "2026-01-02T12:00:00",
            "fields": {"title": "Task 1", "assignee": "Alice"},
            "references": []
        },
        {
            "created_at": "2026-01-02T14:00:00",
            "fields": {"title": "Task 2", "assignee": "Bob"},
            "references": []
        },
        {
            "created_at": "2026-01-03T09:00:00",
            "fields": {"title": "Task 3", "assignee": "Alice"},
            "references": []
        }
    ]
}"""

VALIDATOR_RESPONSE = r"""{
    "reasoning": "Fixed an invalid person reference.",
    "corrected_artifacts": [
        {
            "type": "Ticket",
            "id": "00000000-0000-0000-0000-000000000000",
            "created_at": "2026-01-02T12:00:00",
            "fields": {"title": "Fixed Task", "assignee": "Alice"},
            "references": []
        }
    ],
    "validation_summary": "Fixed 1 constraint violation"
}"""


# ── Signature field structure tests ──────────────────────────────────────────


class TestNarrativeDecomposerSignature:
    def test_has_correct_fields(self):
        fields = NarrativeDecomposer.model_fields
        for name in (
            "narrative",
            "timeframe_start",
            "timeframe_end",
            "people",
            "artifact_definitions",
        ):
            assert name in fields, f"Missing input field: {name}"
        assert "decomposition" in fields, "Missing output field: decomposition"

    def test_decomposition_is_output(self):
        extra = (
            NarrativeDecomposer.model_fields["decomposition"].json_schema_extra or {}
        )
        assert extra.get("__dspy_field_type") == "output"


class TestArtifactGeneratorSignature:
    def test_has_correct_fields(self):
        fields = ArtifactGenerator.model_fields
        for name in (
            "phase_label",
            "phase_description",
            "phase_start",
            "phase_end",
            "people_involved",
            "artifact_name",
            "field_schema",
            "generation_hints",
            "previous_artifacts",
        ):
            assert name in fields, f"Missing input field: {name}"
        assert "new_artifacts" in fields, "Missing output field: new_artifacts"

    def test_new_artifacts_is_output(self):
        extra = ArtifactGenerator.model_fields["new_artifacts"].json_schema_extra or {}
        assert extra.get("__dspy_field_type") == "output"


class TestCoherenceValidatorSignature:
    def test_has_correct_fields(self):
        fields = CoherenceValidator.model_fields
        for name in (
            "narrative",
            "timeframe_start",
            "timeframe_end",
            "people",
            "artifacts",
            "constraint_violations",
        ):
            assert name in fields, f"Missing input field: {name}"
        for name in ("corrected_artifacts", "validation_summary"):
            assert name in fields, f"Missing output field: {name}"

    def test_corrected_artifacts_is_output(self):
        extra = (
            CoherenceValidator.model_fields["corrected_artifacts"].json_schema_extra
            or {}
        )
        assert extra.get("__dspy_field_type") == "output"

    def test_validation_summary_is_output(self):
        extra = (
            CoherenceValidator.model_fields["validation_summary"].json_schema_extra
            or {}
        )
        assert extra.get("__dspy_field_type") == "output"


# ── Mocked LM tests ─────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def reset_dspy():
    """Reset DSPy configuration after each test."""
    yield
    dspy.settings.configure(lm=None)


class TestNarrativeDecomposerWithMock:
    def test_with_mocked_lm(self):
        """ChainOfThought(NarrativeDecomposer) produces a DecompositionSchema."""
        lm = MockLM(DECOMPOSITION_RESPONSE)
        dspy.settings.configure(lm=lm)

        decomposer = dspy.ChainOfThought(NarrativeDecomposer)
        result = decomposer(
            narrative="Alice and Bob research and build.",
            timeframe_start="2026-01-01T09:00:00",
            timeframe_end="2026-01-07T17:00:00",
            people=[
                Person(name="Alice", title="", description=""),
                Person(name="Bob", title="", description=""),
            ],
            artifact_definitions=[
                ArtifactDefinition(
                    name="Task",
                    fields={"title": "str"},
                )
            ],
        )

        decomp: DecompositionSchema = result.decomposition
        assert len(decomp.phases) == 2
        assert decomp.phases[0].label == "Week 1 — Research"


class TestArtifactGeneratorWithMock:
    def test_with_mocked_lm(self):
        """ChainOfThought(ArtifactGenerator) produces list[GeneratedArtifact]."""
        lm = MockLM(GENERATOR_RESPONSE)
        dspy.settings.configure(lm=lm)

        generator = dspy.ChainOfThought(ArtifactGenerator)
        result = generator(
            phase_label="Sprint 1",
            phase_description="First sprint",
            phase_start="2026-01-01T09:00:00",
            phase_end="2026-01-07T17:00:00",
            people_involved=["Alice", "Bob"],
            artifact_name="Ticket",
            field_schema={"title": "str", "assignee": "str"},
            generation_hints=GenerationHints(count="3", ordering="sequential"),
            previous_artifacts=[],
        )

        artifacts: list[GeneratedArtifact] = result.new_artifacts
        assert isinstance(artifacts, list)
        assert len(artifacts) == 3
        assert artifacts[0].fields["title"] == "Task 1"

    def test_generator_count_hint(self):
        lm = MockLM(GENERATOR_RESPONSE)
        dspy.settings.configure(lm=lm)

        generator = dspy.ChainOfThought(ArtifactGenerator)
        result = generator(
            phase_label="Sprint 1",
            phase_description="First sprint",
            phase_start="2026-01-01T09:00:00",
            phase_end="2026-01-07T17:00:00",
            people_involved=["Alice"],
            artifact_name="Ticket",
            field_schema={"title": "str"},
            generation_hints=GenerationHints(count="3", ordering="sequential"),
            previous_artifacts=[],
        )

        artifacts: list[GeneratedArtifact] = result.new_artifacts
        assert len(artifacts) == 3

    def test_generator_field_types_preserved(self):
        """Output preserves str, int, list[str], float, bool field values."""
        response = r"""{
            "reasoning": "One complex task is needed.",
            "new_artifacts": [
                {
                    "created_at": "2026-01-02T12:00:00",
                    "fields": {
                        "title": "Complex Task",
                        "priority": 5,
                        "tags": ["urgent", "frontend"],
                        "score": 3.14,
                        "is_active": true
                    },
                    "references": []
                }
            ]
        }"""
        lm = MockLM(response)
        dspy.settings.configure(lm=lm)

        generator = dspy.ChainOfThought(ArtifactGenerator)
        result = generator(
            phase_label="Sprint 1",
            phase_description="First",
            phase_start="2026-01-01T09:00:00",
            phase_end="2026-01-07T17:00:00",
            people_involved=["Alice"],
            artifact_name="Task",
            field_schema={
                "title": "str",
                "priority": "int",
                "tags": "list[str]",
                "score": "float",
                "is_active": "bool",
            },
            generation_hints=GenerationHints(count="1", ordering="sequential"),
            previous_artifacts=[],
        )

        artifacts: list[GeneratedArtifact] = result.new_artifacts
        fields = artifacts[0].fields
        assert fields["title"] == "Complex Task"
        assert fields["priority"] == 5
        assert fields["tags"] == ["urgent", "frontend"]
        assert fields["score"] == 3.14
        assert fields["is_active"] is True


class TestCoherenceValidatorWithMock:
    def test_with_mocked_lm(self):
        """ChainOfThought(CoherenceValidator) produces list[ArtifactInstance]."""
        lm = MockLM(VALIDATOR_RESPONSE)
        dspy.settings.configure(lm=lm)

        validator = dspy.ChainOfThought(CoherenceValidator)
        result = validator(
            narrative="Test narrative.",
            timeframe_start="2026-01-01T09:00:00",
            timeframe_end="2026-01-07T17:00:00",
            people=[Person(name="Alice", title="", description="")],
            artifacts=[
                ArtifactInstance(
                    type="Ticket",
                    id=UUID("00000000-0000-0000-0000-000000000000"),
                    created_at=datetime(2026, 1, 2, 12, 0, 0),
                    fields={"title": "Bug"},
                )
            ],
            constraint_violations=[
                ConstraintViolation(
                    artifact_id="",
                    field="assignee",
                    constraint="must_be_person",
                    value="",
                    severity="warning",
                )
            ],
        )

        corrected: list[ArtifactInstance] = result.corrected_artifacts
        assert isinstance(corrected, list)
        assert corrected[0].fields["title"] == "Fixed Task"

        summary = result.validation_summary
        assert "Fixed 1" in summary
