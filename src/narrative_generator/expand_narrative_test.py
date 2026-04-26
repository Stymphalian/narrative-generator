"""Tests for ExpandNarrative DSPy module and signature."""

import json
from datetime import datetime

import dspy
import pytest

from narrative_generator.expand_narrative import ExpandNarrative, expand_from_input
from narrative_generator.schemas import (
    ArtifactDefinition,
    InputSchema,
    Person,
    Timeframe,
)
from narrative_generator.signatures import ExpandNarrativeSignature

# ── Mock LM ─────────────────────────────────────────────────────────────────


class MockLM(dspy.BaseLM):
    """A mock LM that returns canned string responses."""

    def __init__(self, response: str):
        self.response = response
        self.kwargs = {}
        self.model = "mock"
        self.model_type = "chat"

    def forward(self, prompt=None, messages=None, **kwargs):
        return self.response

    def __call__(self, prompt=None, messages=None, **kwargs):
        return [self.response]


EXPANDED_RESPONSE = json.dumps(
    {
        "reasoning": (
            "The narrative spans one week. I'll break it into "
            "Day 1 and Day 2 with parallel tracks."
        ),
        "expanded_narrative": (
            "**Day 1 – Morning**\n\n"
            "Alice enters the Whispering Woods at dawn, her sword glinting "
            "in the pale light. She moves cautiously, scanning the treeline "
            "for signs of the troll bridge described in the old map.\n\n"
            "**Day 1 – Morning (parallel track)**\n\n"
            "Meanwhile, Yuki stays behind at the chapel ruins, meditating "
            "to sharpen her psychic senses. A faint whisper reaches her — "
            "the forest spirit is watching.\n\n"
            "**Interaction: Alice → Yuki**\n"
            "Alice signals Yuki via their linked rings — a flash of warmth "
            "against Yuki's finger. Yuki opens her eyes: 'The troll is near.'\n\n"
            "**Day 1 – Afternoon**\n\n"
            "At the troll bridge, Alice draws her ancestral sword while Yuki "
            "arrives just in time, using her telekinesis to distract the "
            "creature long enough for Alice to strike a decisive blow.\n\n"
            "**Interaction: Yuki → Alice**\n"
            "'Nice timing,' Alice grins. Yuki nods, silent but satisfied."
        ),
    }
)


# ── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def reset_dspy():
    """Reset DSPy configuration after each test."""
    yield
    dspy.settings.configure(lm=None)


@pytest.fixture
def sample_people() -> list[Person]:
    return [
        Person(
            name="Alice",
            title="Warrior",
            description="A brave fighter with an ancestral sword",
            relationships=["Partner of Yuki"],
        ),
        Person(
            name="Yuki",
            title="Esper",
            description="A quiet psychic with telekinetic powers",
            relationships=["Partner of Alice"],
        ),
    ]


@pytest.fixture
def sample_input_schema() -> InputSchema:
    return InputSchema(
        people=[
            Person(
                name="Alice",
                title="Warrior",
                description="A brave fighter",
                relationships=["Partner of Yuki"],
            ),
            Person(
                name="Yuki",
                title="Esper",
                description="A quiet psychic",
                relationships=["Partner of Alice"],
            ),
        ],
        timeframe=Timeframe(
            start=datetime(2000, 1, 1, 8, 0, 0),
            end=datetime(2000, 1, 3, 20, 0, 0),
        ),
        narrative="Alice and Yuki search the Whispering Woods for a lost crystal.",
        artifacts=[ArtifactDefinition(name="Quest", fields={"title": "str"})],
    )


# ── Signature tests ─────────────────────────────────────────────────────────


class TestExpandNarrativeSignature:
    def test_has_correct_input_fields(self):
        fields = ExpandNarrativeSignature.model_fields
        for name in ("people", "timeframe_start", "timeframe_end", "narrative"):
            assert name in fields, f"Missing input field: {name}"

    def test_has_correct_output_field(self):
        fields = ExpandNarrativeSignature.model_fields
        assert "expanded_narrative" in fields, "Missing output field"

    def test_expanded_narrative_is_output(self):
        extra = (
            ExpandNarrativeSignature.model_fields[
                "expanded_narrative"
            ].json_schema_extra
            or {}
        )
        assert extra.get("__dspy_field_type") == "output"


# ── Module tests with mock LM ───────────────────────────────────────────────


class TestExpandNarrativeModule:
    def test_returns_prediction(self, sample_people):
        """The module returns a DSPy Prediction with .expanded_narrative."""
        lm = MockLM(EXPANDED_RESPONSE)
        dspy.settings.configure(lm=lm)

        module = ExpandNarrative()
        result = module(
            people=sample_people,
            timeframe_start="2000-01-01T08:00:00",
            timeframe_end="2000-01-03T20:00:00",
            narrative="Alice and Yuki search the Whispering Woods.",
        )

        assert isinstance(result, dspy.Prediction)
        narrative = result.expanded_narrative
        assert isinstance(narrative, str)
        assert len(narrative) > 0
        assert "Whispering Woods" in narrative

    def test_includes_character_names(self, sample_people):
        """Expanded narrative should mention the people involved."""
        lm = MockLM(EXPANDED_RESPONSE)
        dspy.settings.configure(lm=lm)

        module = ExpandNarrative()
        result = module(
            people=sample_people,
            timeframe_start="2000-01-01T08:00:00",
            timeframe_end="2000-01-03T20:00:00",
            narrative="Alice and Yuki search the Whispering Woods.",
        )
        narrative = result.expanded_narrative

        assert "Alice" in narrative
        assert "Yuki" in narrative

    def test_includes_interactions(self, sample_people):
        """Expanded narrative should describe interactions between people."""
        lm = MockLM(EXPANDED_RESPONSE)
        dspy.settings.configure(lm=lm)

        module = ExpandNarrative()
        result = module(
            people=sample_people,
            timeframe_start="2000-01-01T08:00:00",
            timeframe_end="2000-01-03T20:00:00",
            narrative="Alice and Yuki search the Whispering Woods.",
        )
        narrative = result.expanded_narrative

        assert "Interaction" in narrative.lower() or "signals" in narrative.lower()

    def test_includes_chronological_events(self, sample_people):
        """Expanded narrative should contain chronological markers."""
        lm = MockLM(EXPANDED_RESPONSE)
        dspy.settings.configure(lm=lm)

        module = ExpandNarrative()
        result = module(
            people=sample_people,
            timeframe_start="2000-01-01T08:00:00",
            timeframe_end="2000-01-03T20:00:00",
            narrative="Alice and Yuki search the Whispering Woods.",
        )
        narrative = result.expanded_narrative

        assert "Day 1" in narrative or "Morning" in narrative

    def test_includes_parallel_storylines(self, sample_people):
        """Expanded narrative should mention parallel tracks."""
        lm = MockLM(EXPANDED_RESPONSE)
        dspy.settings.configure(lm=lm)

        module = ExpandNarrative()
        result = module(
            people=sample_people,
            timeframe_start="2000-01-01T08:00:00",
            timeframe_end="2000-01-03T20:00:00",
            narrative="Alice and Yuki search the Whispering Woods.",
        )
        narrative = result.expanded_narrative

        assert "parallel" in narrative.lower() or "meanwhile" in narrative.lower()


class TestExpandFromInput:
    def test_convenience_helper(self, sample_input_schema):
        """expand_from_input works from an InputSchema with a mock LM."""
        lm = MockLM(EXPANDED_RESPONSE)
        dspy.settings.configure(lm=lm)

        result = expand_from_input(sample_input_schema)

        assert isinstance(result, dspy.Prediction)
        narrative = result.expanded_narrative
        assert isinstance(narrative, str)
        assert len(narrative) > 0
        assert "Alice" in narrative
        assert "Yuki" in narrative
