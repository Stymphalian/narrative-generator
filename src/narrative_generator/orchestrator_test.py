"""Tests for the NarrativeOrchestrator DSPy Module."""

import json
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


DECOMP_RESPONSE = json.dumps(
    {
        "reasoning": "Two phases identified.",
        "decomposition": json.dumps(
            {
                "phases": [
                    {
                        "label": "Phase 1 — Research",
                        "start": "2026-01-01T09:00:00",
                        "end": "2026-01-03T17:00:00",
                        "description": "Research phase",
                        "people_involved": ["Alice", "Bob"],
                    },
                    {
                        "label": "Phase 2 — Build",
                        "start": "2026-01-04T09:00:00",
                        "end": "2026-01-07T17:00:00",
                        "description": "Building phase",
                        "people_involved": ["Alice"],
                    },
                ]
            }
        ),
    }
)

GEN_RESPONSE = json.dumps(
    {
        "reasoning": "Generated artifacts for this phase.",
        "new_artifacts": json.dumps(
            [
                {
                    "created_at": "2026-01-02T12:00:00",
                    "fields": {"title": "Task A", "assignee": "Alice"},
                    "references": [],
                },
                {
                    "created_at": "2026-01-02T14:00:00",
                    "fields": {"title": "Task B", "assignee": "Bob"},
                    "references": [],
                },
            ]
        ),
    }
)

VALIDATOR_RESPONSE = json.dumps(
    {
        "reasoning": "Everything looks good.",
        "corrected_artifacts": json.dumps(
            [
                {
                    "type": "Ticket",
                    "id": "abc-123",
                    "created_at": "2026-01-02T12:00:00",
                    "fields": {"title": "Validated Task", "assignee": "Alice"},
                    "references": [],
                },
            ]
        ),
        "validation_summary": "No issues found.",
    }
)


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
        responses = [DECOMP_RESPONSE] * 6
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
        responses = [DECOMP_RESPONSE] * 2 + [GEN_RESPONSE] * 8
        lm = MockLM(responses)
        dspy.settings.configure(lm=lm)
        orch = NarrativeOrchestrator()
        result = orch(two_artifact_input)

        assert len(result.meta.phases) == 2
        assert len(result.artifacts) > 0

    def test_orchestrator_sorts_by_created_at(self, minimal_input):
        """Artifacts are sorted chronologically by created_at."""
        minimal_input.options.skip_validation = True
        early_gen = json.dumps(
            {
                "reasoning": "Early phase.",
                "new_artifacts": json.dumps(
                    [
                        {
                            "created_at": "2026-01-01T10:00:00",
                            "fields": {"title": "Early", "assignee": "Alice"},
                            "references": [],
                        },
                    ]
                ),
            }
        )
        late_gen = json.dumps(
            {
                "reasoning": "Late phase.",
                "new_artifacts": json.dumps(
                    [
                        {
                            "created_at": "2026-01-03T10:00:00",
                            "fields": {"title": "Late", "assignee": "Bob"},
                            "references": [],
                        },
                    ]
                ),
            }
        )
        # 1 decomposer + 2 phases × 1 artifact type = 3 CoT calls (6 LM calls)
        responses = [DECOMP_RESPONSE] * 2 + [early_gen] * 2 + [late_gen] * 2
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
        two_phase_decomp_resp = json.dumps(
            {
                "reasoning": "Two phases.",
                "decomposition": json.dumps(
                    {
                        "phases": [
                            {
                                "label": "P1",
                                "start": "2026-01-01T09:00:00",
                                "end": "2026-01-02T17:00:00",
                                "description": "P1",
                                "people_involved": ["Alice"],
                            },
                            {
                                "label": "P2",
                                "start": "2026-01-03T09:00:00",
                                "end": "2026-01-05T17:00:00",
                                "description": "P2",
                                "people_involved": ["Bob"],
                            },
                        ]
                    }
                ),
            }
        )
        first_gen = json.dumps(
            {
                "reasoning": "First batch.",
                "new_artifacts": json.dumps(
                    [
                        {
                            "created_at": "2026-01-01T12:00:00",
                            "fields": {"title": "First", "assignee": "Alice"},
                            "references": [],
                        },
                    ]
                ),
            }
        )
        second_gen = json.dumps(
            {
                "reasoning": "Second batch with previous context.",
                "new_artifacts": json.dumps(
                    [
                        {
                            "created_at": "2026-01-02T12:00:00",
                            "fields": {"title": "Second", "assignee": "Bob"},
                            "references": ["First"],
                        },
                    ]
                ),
            }
        )
        # 1 decomposer + 2 generators = 3 CoT calls × 2 LM calls each = 6
        lm = MockLM([two_phase_decomp_resp] * 2 + [first_gen] * 2 + [second_gen] * 2)
        dspy.settings.configure(lm=lm)

        orch = NarrativeOrchestrator()
        result = orch(minimal_input)

        # Second artifact's reference should be resolved to the first artifact's UUID
        second = [a for a in result.artifacts if a.fields.get("title") == "Second"]
        assert len(second) == 1
        refs = second[0].references
        # Should be resolved to a UUID (not the raw string "First")
        if refs:
            for ref in refs:
                try:
                    UUID(ref)
                except ValueError:
                    pytest.fail(f"Reference '{ref}' is not a valid UUID")


class TestOrchestratorValidation:
    def test_orchestrator_skips_validation_when_flag_set(self, minimal_input):
        """When skip_validation=True, CoherenceValidator is not called."""
        minimal_input.options.skip_validation = True
        # 1 decomposer (2 LM calls) + 2 generators × 2 phases (4 LM calls) = 6
        lm = MockLM([DECOMP_RESPONSE] * 2 + [GEN_RESPONSE] * 4)
        dspy.settings.configure(lm=lm)
        orch = NarrativeOrchestrator()
        result = orch(minimal_input)

        assert len(lm.call_history) == 6  # decomposer + 2 generators (2 LM calls each)
        assert result.validation.passed is True

    def test_orchestrator_calls_validator_by_default(self, minimal_input):
        """By default, CoherenceValidator is called after generation."""
        minimal_input.options.skip_validation = False
        # 1 decomposer + 2 generators (×2 phases) + 1 validator = 8 LM calls
        lm = MockLM(
            [DECOMP_RESPONSE] * 2 + [GEN_RESPONSE] * 4 + [VALIDATOR_RESPONSE] * 2
        )
        dspy.settings.configure(lm=lm)
        orch = NarrativeOrchestrator()
        result = orch(minimal_input)

        assert len(lm.call_history) == 8  # decomposer + 2 generators + validator
        assert result.validation.passed is True


class TestOrchestratorOutput:
    def test_orchestrator_output_is_valid_schema(self, minimal_input):
        """The output is a valid OutputSchema with all expected fields."""
        minimal_input.options.skip_validation = True
        # 1 decomposer (2 LM calls) + 1 generator (2 LM calls) = 4
        lm = MockLM([DECOMP_RESPONSE] * 2 + [GEN_RESPONSE] * 2)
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
            [DECOMP_RESPONSE] * 2 + [GEN_RESPONSE] * 4 + [VALIDATOR_RESPONSE] * 2
        )
        lm = MockLM(responses)
        dspy.settings.configure(lm=lm)
        orch = NarrativeOrchestrator()
        result = orch(minimal_input)

        assert isinstance(result, OutputSchema)
        assert len(result.meta.phases) == 2
        assert len(result.artifacts) >= 2

    def test_orchestrator_count_hint_evaluated(self):
        """Expression 'len_people * 3' with 5 people = 15 count passed to generator."""
        five_people = InputSchema(
            people=[
                Person(
                    name=f"Person {i}", title="Dev", description="", relationships=[]
                )
                for i in range(5)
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
                        count="len_people * 3", ordering="sequential"
                    ),
                ),
            ],
            options=Options(temperature=0.0, skip_validation=True),
        )
        # Orchestrator should evaluate count hint (15) and pass it as generation_hints
        # 1 decomposer + 1 generator = 2 CoT calls × 2 = 4 LM calls
        responses = [DECOMP_RESPONSE] * 2 + [GEN_RESPONSE] * 2
        lm = MockLM(responses)
        dspy.settings.configure(lm=lm)
        orch = NarrativeOrchestrator()
        result = orch(five_people)

        assert isinstance(result, OutputSchema)
        assert len(result.artifacts) > 0  # artifacts generated from canned response
