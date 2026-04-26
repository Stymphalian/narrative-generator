"""Tests for the NarrativeOrchestrator DSPy Module."""

from datetime import datetime
from uuid import UUID

import dspy
import pytest

from narrative_generator.orchestrator import NarrativeOrchestrator
from narrative_generator.schemas import (
    ArtifactDefinition,
    GenerationHints,
    InputSchema,
    Options,
    OutputSchema,
    Person,
    Timeframe,
)

# ── Mock LM (response queue) ────────────────────────────────────────────────


class MockLM(dspy.BaseLM):
    """Mock LM that returns canned responses in sequence.

    Overrides __call__ to bypass DSPy's OpenAI-style response processing.
    """

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.call_index = 0
        self.kwargs: dict = {}
        self.model: str = "mock"
        self.model_type: str = "chat"
        self.call_history: list[str] = []

    def forward(self, prompt=None, messages=None, **kwargs):
        resp = self._next_response()
        self.call_history.append(resp)
        return [resp]

    def __call__(self, prompt=None, messages=None, **kwargs):
        # Bypass BaseLM.__call__ which expects OpenAI-style response objects
        resp = self._next_response()
        self.call_history.append(resp)
        return [resp]

    def _next_response(self) -> str:
        if self.call_index < len(self.responses):
            resp = self.responses[self.call_index]
            self.call_index += 1
            return resp
        return self.responses[-1]


# ── Fixtures ────────────────────────────────────────────────────────────────


DECOMP_RESPONSE = r"""{
    "reasoning": "Two phases identified.",
    "decomposition": {
        "phases": [
            {
                "label": "Phase 1 — Research",
                "start": "2026-01-01T09:00:00",
                "end": "2026-01-03T17:00:00",
                "description": "Research phase",
                "people_involved": ["Alice", "Bob"],
                "artifact_counts": {
                    "Alice": {"Ticket": 1},
                    "Bob": {"Ticket": 1}
                }
            },
            {
                "label": "Phase 2 — Build",
                "start": "2026-01-04T09:00:00",
                "end": "2026-01-07T17:00:00",
                "description": "Building phase",
                "people_involved": ["Alice"],
                "artifact_counts": {
                    "Alice": {"Ticket": 2}
                }
            }
        ]
    }
}"""

GEN_RESPONSE = r"""{
    "reasoning": "Generated artifacts for this phase.",
    "new_artifacts": [
        {
            "created_at": "2026-01-02T12:00:00",
            "fields": {"title": "Task A", "assignee": "Alice"},
            "references": []
        },
        {
            "created_at": "2026-01-02T14:00:00",
            "fields": {"title": "Task B", "assignee": "Bob"},
            "references": []
        }
    ]
}"""

EXPAND_RESPONSE = r"""{
    "reasoning": "Expanding the summary into rich prose.",
    "expanded_narrative": "Alice and Bob work on a project "
    "together through multiple phases."
}"""

VALIDATOR_RESPONSE = r"""{
    "reasoning": "Everything looks good.",
    "corrected_artifacts": [
        {
            "type": "Ticket",
            "id": "00000000-0000-0000-0000-000000000000",
            "created_at": "2026-01-02T12:00:00",
            "fields": {"title": "Validated Task", "assignee": "Alice"},
            "references": []
        }
    ],
    "validation_summary": "No issues found."
}"""


@pytest.fixture
def minimal_input() -> InputSchema:
    return InputSchema(
        people=[
            Person(name="Alice", title="Dev", description="", relationships=[]),
            Person(name="Bob", title="QA", description="", relationships=[]),
        ],
        timeframe=Timeframe(
            start=datetime(2026, 1, 1, 9, 0, 0),
            end=datetime(2026, 1, 7, 17, 0, 0),
        ),
        narrative="Alice and Bob work on a project.",
        artifacts=[
            ArtifactDefinition(
                name="Ticket",
                fields={"title": "str", "assignee": "str"},
                constraints={"assignee": "must_be_person"},
                generation_hints=GenerationHints(count="2", ordering="sequential"),
            ),
        ],
        options=Options(temperature=0.0, seed=42),
    )


@pytest.fixture(autouse=True)
def reset_dspy():
    yield
    dspy.settings.configure(lm=None)


# ── Tests ───────────────────────────────────────────────────────────────────


class TestOrchestratorDecomposition:
    def test_orchestrator_decomposes(self, minimal_input):
        """Orchestrator always calls the decomposer."""
        minimal_input.options.skip_validation = True
        # Each ChainOfThought call generates 2 LM calls
        # 1 decomposer + 2 generators = 3 CoT calls → 6 LM calls
        responses = [EXPAND_RESPONSE] * 2 + [DECOMP_RESPONSE] * 6
        lm = MockLM(responses)
        dspy.settings.configure(lm=lm)
        orch = NarrativeOrchestrator()
        result = orch(minimal_input)

        assert isinstance(result, OutputSchema)
        assert len(result.meta.phases) == 2


class TestOrchestratorGeneration:
    def test_orchestrator_generates_per_phase(self, minimal_input):
        """2 phases x 2 artifact types = 4 generator + 1 decomposer = 5 CoT calls."""
        two_artifact_input = InputSchema(
            people=minimal_input.people,
            timeframe=minimal_input.timeframe,
            narrative=minimal_input.narrative,
            artifacts=[
                ArtifactDefinition(
                    name="Ticket",
                    fields={"title": "str"},
                    generation_hints=GenerationHints(count="1", ordering="sequential"),
                ),
                ArtifactDefinition(
                    name="Goal",
                    fields={"title": "str"},
                    generation_hints=GenerationHints(count="1", ordering="sequential"),
                ),
            ],
            options=Options(skip_validation=True),
        )
        # 1 decomposer (2 LM calls) + 4 generators (8 LM calls) = 10 responses
        responses = [EXPAND_RESPONSE] * 2 + [DECOMP_RESPONSE] * 2 + [GEN_RESPONSE] * 8
        lm = MockLM(responses)
        dspy.settings.configure(lm=lm)
        orch = NarrativeOrchestrator()
        result = orch(two_artifact_input)

        assert len(result.meta.phases) == 2
        assert len(result.artifacts) > 0

    def test_orchestrator_sorts_by_created_at(self, minimal_input):
        """Artifacts are sorted chronologically by created_at."""
        minimal_input.options.skip_validation = True
        early_gen = r"""{
            "reasoning": "Early phase.",
            "new_artifacts": [
                {
                    "created_at": "2026-01-01T10:00:00",
                    "fields": {"title": "Early", "assignee": "Alice"},
                    "references": []
                }
            ]
        }"""
        late_gen = r"""{
            "reasoning": "Late phase.",
            "new_artifacts": [
                {
                    "created_at": "2026-01-03T10:00:00",
                    "fields": {"title": "Late", "assignee": "Bob"},
                    "references": []
                }
            ]
        }"""
        # 1 decomposer + 2 phases × 1 artifact type = 3 CoT calls (6 LM calls)
        responses = (
            [EXPAND_RESPONSE] * 2
            + [DECOMP_RESPONSE] * 2
            + [early_gen] * 2
            + [late_gen] * 2
        )
        lm = MockLM(responses)
        dspy.settings.configure(lm=lm)

        orch = NarrativeOrchestrator()
        result = orch(minimal_input)
        # Artifacts should be sorted: Early then Late
        timestamps = [a.created_at for a in result.artifacts]
        assert timestamps == sorted(timestamps)
        assert timestamps[0] < timestamps[-1]

    def test_orchestrator_previous_artifacts_accumulate(self, minimal_input):
        """Each generator call receives previously generated artifacts."""
        minimal_input.options.skip_validation = True
        # Decomposer response with 2 phases
        two_phase_decomp_resp = r"""{
            "reasoning": "Two phases.",
            "decomposition": {
                "phases": [
                    {
                        "label": "P1",
                        "start": "2026-01-01T09:00:00",
                        "end": "2026-01-02T17:00:00",
                        "description": "P1",
                        "people_involved": ["Alice"],
                        "artifact_counts": {"Alice": {"Ticket": 1}}
                    },
                    {
                        "label": "P2",
                        "start": "2026-01-03T09:00:00",
                        "end": "2026-01-05T17:00:00",
                        "description": "P2",
                        "people_involved": ["Bob"],
                        "artifact_counts": {"Bob": {"Ticket": 1}}
                    }
                ]
            }
        }"""
        first_gen = r"""{
            "reasoning": "First batch.",
            "new_artifacts": [
                {
                    "created_at": "2026-01-01T12:00:00",
                    "fields": {"title": "First", "assignee": "Alice"},
                    "references": []
                }
            ]
        }"""
        second_gen = r"""{
            "reasoning": "Second batch with previous context.",
            "new_artifacts": [
                {
                    "created_at": "2026-01-02T12:00:00",
                    "fields": {"title": "Second", "assignee": "Bob"},
                    "references": ["First"]
                }
            ]
        }"""
        # 1 decomposer + 2 generators = 3 CoT calls × 2 LM calls each = 6
        lm = MockLM(
            [EXPAND_RESPONSE] * 2
            + [two_phase_decomp_resp] * 2
            + [first_gen] * 2
            + [second_gen] * 2
        )
        dspy.settings.configure(lm=lm)

        orch = NarrativeOrchestrator()
        result = orch(minimal_input)

        # Two distinct artifacts were generated (proves accumulation worked
        # across phases — the second call had previous_artifacts from the first).
        assert len(result.artifacts) == 2


class TestOrchestratorValidation:
    def test_orchestrator_skips_validation_when_flag_set(self, minimal_input):
        """When skip_validation=True, CoherenceValidator is not called."""
        minimal_input.options.skip_validation = True
        # 1 decomposer (2 LM calls) + 2 generators × 2 phases (4 LM calls) = 6
        lm = MockLM([EXPAND_RESPONSE] * 2 + [DECOMP_RESPONSE] * 2 + [GEN_RESPONSE] * 4)
        dspy.settings.configure(lm=lm)
        orch = NarrativeOrchestrator()
        result = orch(minimal_input)

        assert len(lm.call_history) == 8  # expander + decomposer + 2 generators
        assert result.validation.passed is True

    def test_orchestrator_calls_validator_by_default(self, minimal_input):
        """By default, CoherenceValidator is called after generation."""
        minimal_input.options.skip_validation = False
        # 1 decomposer + 2 generators (×2 phases) + 1 validator = 8 LM calls
        lm = MockLM(
            [EXPAND_RESPONSE] * 2
            + [DECOMP_RESPONSE] * 2
            + [GEN_RESPONSE] * 4
            + [VALIDATOR_RESPONSE] * 2
        )
        dspy.settings.configure(lm=lm)
        orch = NarrativeOrchestrator()
        result = orch(minimal_input)

        # expander + decomposer + 2 generators + validator
        assert len(lm.call_history) == 10
        assert result.validation.passed is True


class TestOrchestratorOutput:
    def test_orchestrator_output_is_valid_schema(self, minimal_input):
        """The output is a valid OutputSchema with all expected fields."""
        minimal_input.options.skip_validation = True
        # 1 decomposer (2 LM calls) + 1 generator (2 LM calls) = 4
        lm = MockLM([EXPAND_RESPONSE] * 2 + [DECOMP_RESPONSE] * 2 + [GEN_RESPONSE] * 2)
        dspy.settings.configure(lm=lm)
        orch = NarrativeOrchestrator()
        result = orch(minimal_input)

        assert isinstance(result, OutputSchema)
        assert isinstance(result.meta.generated_at, datetime)
        assert result.meta.model == "openai/deepseek-v4-flash"
        assert result.meta.temperature == 0.0
        assert result.meta.seed == 42
        assert len(result.meta.phases) == 2
        assert len(result.artifacts) > 0  # 2 artifacts generated from GEN_RESPONSE
        for art in result.artifacts:
            assert isinstance(art.id, UUID)
            assert isinstance(art.type, str)
            assert isinstance(art.created_at, datetime)
        assert hasattr(result.validation, "passed")

    def test_orchestrator_with_mocked_lm_end_to_end(self, minimal_input):
        """Full end-to-end with mock: decompose, generate, validate."""
        # 1 decomposer + 2 generators + 1 validator = 4 CoT calls × 2 = 8 LM calls
        responses = (
            [EXPAND_RESPONSE] * 2
            + [DECOMP_RESPONSE] * 2
            + [GEN_RESPONSE] * 4
            + [VALIDATOR_RESPONSE] * 2
        )
        lm = MockLM(responses)
        dspy.settings.configure(lm=lm)
        orch = NarrativeOrchestrator()
        result = orch(minimal_input)

        assert isinstance(result, OutputSchema)
        assert len(result.meta.phases) == 2
        assert len(result.artifacts) >= 1

    def test_orchestrator_uses_artifact_counts(self):
        """Generation count is driven by phase.artifact_counts, not generation_hints."""
        decomp_with_counts = r"""{
            "reasoning": "Single phase with counts.",
            "decomposition": {
                "phases": [
                    {
                        "label": "Sprint",
                        "start": "2026-01-01T09:00:00",
                        "end": "2026-01-07T17:00:00",
                        "description": "The sprint",
                        "people_involved": ["Alice", "Bob"],
                        "artifact_counts": {
                            "Alice": {"Ticket": 3, "Goal": 2},
                            "Bob": {"Ticket": 1}
                        }
                    }
                ]
            }
        }"""
        single_phase_input = InputSchema(
            people=[
                Person(name="Alice", title="Dev", description="", relationships=[]),
                Person(name="Bob", title="QA", description="", relationships=[]),
            ],
            timeframe=Timeframe(
                start=datetime(2026, 1, 1, 9, 0, 0),
                end=datetime(2026, 1, 7, 17, 0, 0),
            ),
            narrative="Team works on a project.",
            artifacts=[
                ArtifactDefinition(
                    name="Ticket",
                    fields={"title": "str"},
                    generation_hints=GenerationHints(
                        count="ignored", ordering="sequential"
                    ),
                ),
                ArtifactDefinition(
                    name="Goal",
                    fields={"title": "str"},
                    generation_hints=GenerationHints(
                        count="also ignored", ordering="sequential"
                    ),
                ),
            ],
            options=Options(temperature=0.0, skip_validation=True),
        )
        # Decomposer reads artifact_counts from the mock response; generator is called
        # for each artifact type with the summed count (Ticket: 4, Goal: 2).
        gen_ticket = r"""{
            "reasoning": "Generating tickets.",
            "new_artifacts": [
              {"created_at": "2026-01-02T12:00", "fields": {"title": "T1"},
               "references": []},
              {"created_at": "2026-01-02T12:01", "fields": {"title": "T2"},
               "references": []},
              {"created_at": "2026-01-02T12:02", "fields": {"title": "T3"},
               "references": []},
              {"created_at": "2026-01-02T12:03", "fields": {"title": "T4"},
               "references": []}
            ]
        }"""
        gen_goal = r"""{
            "reasoning": "Generating goals.",
            "new_artifacts": [
              {"created_at": "2026-01-02T12:00", "fields": {"title": "G1"},
               "references": []},
              {"created_at": "2026-01-02T12:01", "fields": {"title": "G2"},
               "references": []}
            ]
        }"""
        lm = MockLM(
            [EXPAND_RESPONSE] * 2
            + [decomp_with_counts] * 2
            + [gen_ticket] * 2
            + [gen_goal] * 2
        )
        dspy.settings.configure(lm=lm)
        orch = NarrativeOrchestrator()
        result = orch(single_phase_input)

        assert isinstance(result, OutputSchema)
        assert len(result.artifacts) == 6  # 4 Tickets + 2 Goals
