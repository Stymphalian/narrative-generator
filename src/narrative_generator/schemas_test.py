"""Tests for Pydantic input/output/decomposition schemas."""

import json
from datetime import datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from narrative_generator.schemas import (
    ArtifactDefinition,
    ArtifactInstance,
    ConstraintViolation,
    DecompositionSchema,
    GenerationHints,
    InputSchema,
    Options,
    OutputMeta,
    OutputSchema,
    Person,
    Phase,
    Timeframe,
    ValidationReport,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _load_fixture(name: str) -> dict:
    with open(FIXTURES_DIR / name) as f:
        return json.load(f)


# ── Input Schema ────────────────────────────────────────────────────────────


class TestInputSchema:
    def test_valid_input_from_fixture(self):
        """startup_sprint.json validates as InputSchema."""
        data = _load_fixture("startup_sprint.json")
        schema = InputSchema.model_validate(data)
        assert len(schema.people) == 5
        assert len(schema.artifacts) == 3
        assert schema.narrative is not None

    def test_missing_people_raises(self):
        data = _load_fixture("invalid_missing_people.json")
        with pytest.raises(ValidationError):
            InputSchema.model_validate(data)

    def test_missing_narrative_raises(self):
        data = _load_fixture("invalid_missing_narrative.json")
        with pytest.raises(ValidationError):
            InputSchema.model_validate(data)

    def test_empty_people_raises(self):
        """people: [] should raise."""
        data = _load_fixture("valid_minimal.json")
        data["people"] = []
        with pytest.raises(ValidationError):
            InputSchema.model_validate(data)

    def test_empty_artifacts_raises(self):
        """artifacts: [] should raise."""
        data = _load_fixture("valid_minimal.json")
        data["artifacts"] = []
        with pytest.raises(ValidationError):
            InputSchema.model_validate(data)

    def test_timeframe_end_before_start_raises(self):
        data = _load_fixture("valid_minimal.json")
        data["timeframe"]["start"] = "2026-01-10T09:00:00"
        data["timeframe"]["end"] = "2026-01-05T17:00:00"
        with pytest.raises(ValidationError):
            InputSchema.model_validate(data)

    def test_temperature_out_of_range_raises(self):
        data = _load_fixture("valid_minimal.json")
        for bad_temp in [2.0, -0.5, 1.5, -0.1]:
            data["options"]["temperature"] = bad_temp
            with pytest.raises(ValidationError, match="temperature"):
                InputSchema.model_validate(data)

    def test_invalid_ordering_hint_raises(self):
        data = _load_fixture("valid_minimal.json")
        data["artifacts"][0]["generation_hints"]["ordering"] = "invalid_order"
        with pytest.raises(ValidationError):
            InputSchema.model_validate(data)

    def test_defaults_are_populated(self):
        """Omit options, constraints, hints — defaults should be used."""
        data = {
            "people": [
                {
                    "name": "Zoe",
                    "title": "Dev",
                    "description": "A dev",
                    "relationships": [],
                }
            ],
            "timeframe": {"start": "2026-01-01T09:00:00", "end": "2026-01-07T17:00:00"},
            "narrative": "Zoe works on a project.",
            "decomposition": None,
            "artifacts": [
                {
                    "name": "Task",
                    "fields": {"title": "str"},
                }
            ],
        }
        schema = InputSchema.model_validate(data)
        # Options defaults
        assert schema.options.temperature == 0.7
        assert schema.options.seed is None
        assert schema.options.model == "openai/deepseek-v4-flash"
        assert schema.options.skip_validation is False
        # Artifact constraints default
        for art in schema.artifacts:
            assert art.constraints == {}
        # GenerationHints defaults
        for art in schema.artifacts:
            assert art.generation_hints.count == "len_people"
            assert art.generation_hints.ordering == "interleaved"

    def test_all_valid_fixtures_validate(self):
        """All valid_*.json fixtures should pass InputSchema validation."""
        for path in sorted(FIXTURES_DIR.glob("valid_*.json")):
            data = json.loads(path.read_text())
            try:
                InputSchema.model_validate(data)
            except ValidationError as e:
                pytest.fail(f"{path.name}: {e}")

    def test_fantasy_quest_validates(self):
        data = _load_fixture("fantasy_quest.json")
        schema = InputSchema.model_validate(data)
        assert len(schema.people) == 2

    def test_valid_with_decomp_validates(self):
        data = _load_fixture("valid_with_decomp.json")
        schema = InputSchema.model_validate(data)
        assert schema.decomposition is not None
        assert len(schema.decomposition["phases"]) == 2

    def test_valid_no_decomp_validates(self):
        data = _load_fixture("valid_no_decomp.json")
        schema = InputSchema.model_validate(data)
        assert schema.decomposition is None

    def test_bad_type_for_people_raises(self):
        data = _load_fixture("invalid_bad_type.json")
        with pytest.raises(ValidationError):
            InputSchema.model_validate(data)

    def test_field_type_tokens_accepted(self):
        """All type tokens from spec §1a are accepted by InputSchema."""
        data = _load_fixture("valid_all_field_types.json")
        schema = InputSchema.model_validate(data)
        fields = schema.artifacts[0].fields
        assert "title" in fields
        assert "priority" in fields
        assert "score" in fields
        assert "is_active" in fields
        assert "due_at" in fields
        assert "tags" in fields
        assert "scores" in fields
        assert "metadata" in fields
        assert "comments" in fields


# ── Person ──────────────────────────────────────────────────────────────────


class TestPerson:
    def test_valid_person(self):
        p = Person(
            name="Alice",
            title="Dev",
            description="A dev",
            relationships=["Friend of Bob"],
        )
        assert p.name == "Alice"
        assert p.relationships == ["Friend of Bob"]

    def test_empty_relationships(self):
        p = Person(name="Bob", title="Dev", description="Solo", relationships=[])
        assert p.relationships == []


# ── Timeframe ───────────────────────────────────────────────────────────────


class TestTimeframe:
    def test_valid_timeframe(self):
        t = Timeframe(
            start=datetime(2026, 1, 1, 9, 0, 0),
            end=datetime(2026, 1, 7, 17, 0, 0),
        )
        assert t.start < t.end

    def test_end_before_start_raises(self):
        with pytest.raises(ValidationError):
            Timeframe(
                start=datetime(2026, 1, 10, 9, 0, 0),
                end=datetime(2026, 1, 5, 17, 0, 0),
            )

    def test_equal_start_and_end_raises(self):
        dt = datetime(2026, 1, 5, 12, 0, 0)
        with pytest.raises(ValidationError):
            Timeframe(start=dt, end=dt)


# ── GenerationHints ─────────────────────────────────────────────────────────


class TestGenerationHints:
    def test_defaults(self):
        h = GenerationHints()
        assert h.count == "len_people"
        assert h.ordering == "interleaved"

    def test_explicit_values(self):
        h = GenerationHints(count="5", ordering="sequential")
        assert h.count == "5"
        assert h.ordering == "sequential"

    def test_random_ordering(self):
        h = GenerationHints(count="3", ordering="random")
        assert h.ordering == "random"

    def test_invalid_ordering_raises(self):
        with pytest.raises(ValidationError):
            GenerationHints(count="3", ordering="invalid")  # type: ignore


# ── ArtifactDefinition ──────────────────────────────────────────────────────


class TestArtifactDefinition:
    def test_valid_artifact(self):
        a = ArtifactDefinition(
            name="Ticket",
            fields={"title": "str", "assignee": "str"},
            constraints={"assignee": "must_be_person"},
            generation_hints=GenerationHints(count="3", ordering="sequential"),
        )
        assert a.name == "Ticket"
        assert a.fields == {"title": "str", "assignee": "str"}

    def test_default_constraints(self):
        a = ArtifactDefinition(
            name="Task",
            fields={"title": "str"},
        )
        assert a.constraints == {}

    def test_default_generation_hints(self):
        a = ArtifactDefinition(name="Task", fields={"title": "str"})
        assert a.generation_hints.count == "len_people"
        assert a.generation_hints.ordering == "interleaved"


# ── Options ─────────────────────────────────────────────────────────────────


class TestOptions:
    def test_defaults(self):
        o = Options()
        assert o.temperature == 0.7
        assert o.seed is None
        assert o.model == "openai/deepseek-v4-flash"
        assert o.output == Path("./output.json")
        assert o.decomposition_output is None
        assert o.skip_validation is False

    def test_temperature_bounds(self):
        Options(temperature=0.0)
        Options(temperature=1.0)
        with pytest.raises(ValidationError):
            Options(temperature=1.5)
        with pytest.raises(ValidationError):
            Options(temperature=-0.1)

    def test_seed_none(self):
        o = Options(seed=None)
        assert o.seed is None

    def test_seed_int(self):
        o = Options(seed=42)
        assert o.seed == 42

    def test_skip_validation_true(self):
        o = Options(skip_validation=True)
        assert o.skip_validation is True

    def test_decomposition_output_path(self):
        o = Options(decomposition_output=Path("./decomp.json"))
        assert o.decomposition_output == Path("./decomp.json")


# ── Phase ───────────────────────────────────────────────────────────────────


class TestPhase:
    def test_valid_phase(self):
        p = Phase(
            label="Week 1",
            start=datetime(2026, 1, 1, 9, 0, 0),
            end=datetime(2026, 1, 5, 17, 0, 0),
            description="Planning phase",
            people_involved=["Alice", "Bob"],
        )
        assert p.label == "Week 1"
        assert p.people_involved == ["Alice", "Bob"]


# ── DecompositionSchema ─────────────────────────────────────────────────────


class TestDecompositionSchema:
    def test_valid_decomposition(self):
        decomp = DecompositionSchema(
            phases=[
                Phase(
                    label="Phase 1",
                    start=datetime(2026, 1, 1, 9, 0, 0),
                    end=datetime(2026, 1, 3, 17, 0, 0),
                    description="First phase",
                    people_involved=["Alice"],
                ),
            ]
        )
        assert len(decomp.phases) == 1

    def test_from_fixture(self):
        data = _load_fixture("decomposition_phases.json")
        decomp = DecompositionSchema.model_validate(data)
        assert len(decomp.phases) == 2
        assert decomp.phases[0].label == "Phase 1 — Planning"

    def test_empty_phases_raises(self):
        with pytest.raises(ValidationError):
            DecompositionSchema(phases=[])


# ── ArtifactInstance & Output Schema ────────────────────────────────────────


class TestArtifactInstance:
    def test_valid_instance(self):
        from uuid import uuid4

        a = ArtifactInstance(
            type="Ticket",
            id=uuid4(),
            created_at=datetime(2026, 1, 1, 12, 0, 0),
            fields={"title": "Fix bug"},
            references=[],
        )
        assert a.type == "Ticket"
        assert a.references == []

    def test_default_references(self):
        from uuid import uuid4

        a = ArtifactInstance(
            type="Ticket",
            id=uuid4(),
            created_at=datetime(2026, 1, 1, 12, 0, 0),
            fields={"title": "Fix bug"},
        )
        assert a.references == []


class TestOutputSchema:
    def test_valid_output(self):
        from uuid import uuid4

        output = OutputSchema(
            meta=OutputMeta(
                generated_at=datetime.now(),
                model="openai/deepseek-v4-flash",
                temperature=0.7,
                seed=42,
                phases=[
                    Phase(
                        label="Phase 1",
                        start=datetime(2026, 1, 1, 9, 0, 0),
                        end=datetime(2026, 1, 5, 17, 0, 0),
                        description="First",
                        people_involved=["Alice"],
                    )
                ],
            ),
            artifacts=[
                ArtifactInstance(
                    type="Ticket",
                    id=uuid4(),
                    created_at=datetime(2026, 1, 2, 12, 0, 0),
                    fields={"title": "Fix UI"},
                    references=[],
                ),
            ],
            validation=ValidationReport(
                passed=True,
                constraint_violations=[],
                coherence_changes=[],
                warnings=[],
            ),
        )
        assert output.validation.passed is True
        assert len(output.artifacts) == 1
        assert len(output.meta.phases) == 1


class TestConstraintViolation:
    def test_valid_violation(self):
        v = ConstraintViolation(
            artifact_id="abc-123",
            field="assignee",
            constraint="must_be_person",
            value="Unknown Person",
            severity="warning",
        )
        assert v.severity == "warning"
        assert v.constraint == "must_be_person"
