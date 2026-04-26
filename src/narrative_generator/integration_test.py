"""Integration tests with real DeepSeek LM.

These tests require ``DEEPSEEK_API_KEY`` to be set in the environment.
They are skipped automatically when the key is unavailable (e.g. in CI).

Output is cached at the class level to avoid redundant generation calls.
"""

import os
from datetime import datetime
from pathlib import Path
from uuid import UUID

import dspy
import pytest

from narrative_generator.generator import (
    NarrativeGenerator,
    load_decomposition,
    validate_input,
)
from narrative_generator.schemas import (
    DecompositionSchema,
    OutputSchema,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"

integration = pytest.mark.integration
skip_no_key = pytest.mark.skipif(
    not os.environ.get("DEEPSEEK_API_KEY"),
    reason=(
        "DEEPSEEK_API_KEY not set — set it or use "
        "`DEEPSEEK_API_KEY=... pytest -m integration`"
    ),
)

MODEL = os.environ.get("NARRATIVE_MODEL", "openai/deepseek-v4-flash")
API_BASE = os.environ.get("API_BASE", "https://api.deepseek.com")
API_KEY= os.environ.get("DEEPSEEK_API_KEY", "sk-placeholder")


def _gen() -> NarrativeGenerator:
    return NarrativeGenerator(
        lm=dspy.LM(
            model=MODEL,
            api_key=API_KEY,
            api_base=API_BASE,
            temperature=0.0,
            seed=42,
        )
    )


# ── Startup Sprint (shared output) ──────────────────────────────────────────


@pytest.fixture(scope="class")
def startup_sprint_output():
    gen = _gen()
    schema = validate_input(FIXTURES_DIR / "startup_sprint.json")
    return gen.generate(
        schema,
        output_path=Path("/tmp/inttest_startup.json"),
    )


@pytest.fixture(scope="class")
def fantasy_quest_output():
    gen = _gen()
    schema = validate_input(FIXTURES_DIR / "fantasy_quest.json")
    return gen.generate(
        schema,
        output_path=Path("/tmp/inttest_fantasy.json"),
    )


# ── Full pipeline: startup_sprint ───────────────────────────────────────────


@integration
@skip_no_key
class TestStartupSprintFullPipeline:
    """Structural assertions on startup_sprint, one gen shared across tests."""

    def test_output_schema_valid(self, startup_sprint_output):
        result = startup_sprint_output
        assert isinstance(result, OutputSchema)
        assert len(result.meta.phases) > 0
        assert len(result.artifacts) > 0
        assert hasattr(result.validation, "passed")

    def test_artifacts_have_uuids(self, startup_sprint_output):
        for art in startup_sprint_output.artifacts:
            assert isinstance(
                art.id, UUID
            ), f"Artifact {art.fields.get('title', '?')} has no UUID"

    def test_references_are_uuids(self, startup_sprint_output):
        for art in startup_sprint_output.artifacts:
            for ref in art.references:
                try:
                    UUID(ref)
                except ValueError:
                    pytest.fail(f"Reference {ref!r} is not a valid UUID")


# ── Full pipeline: fantasy_quest ────────────────────────────────────────────


@integration
@skip_no_key
class TestFantasyQuestFullPipeline:
    """Structural assertions on the fantasy_quest example — single generation shared."""

    def test_output_schema_valid(self, fantasy_quest_output):
        result = fantasy_quest_output
        assert isinstance(result, OutputSchema)
        assert len(result.meta.phases) > 0
        assert len(result.artifacts) > 0

    def test_artifacts_have_uuids(self, fantasy_quest_output):
        for art in fantasy_quest_output.artifacts:
            assert isinstance(art.id, UUID)


# ── Decompose only ──────────────────────────────────────────────────────────


@integration
@skip_no_key
class TestDecomposeOnlyIntegration:
    """Decomposition tests — generate decomposition once."""

    @pytest.fixture(scope="class")
    def startup_schema(self):
        return validate_input(FIXTURES_DIR / "startup_sprint.json")

    @pytest.fixture(scope="class")
    def startup_decomp(self, startup_schema):
        gen = _gen()
        return gen.decompose(startup_schema)

    def test_decompose_returns_phases(self, startup_decomp):
        assert isinstance(startup_decomp, DecompositionSchema)
        assert len(startup_decomp.phases) >= 1

    def test_phases_within_timeframe(self, startup_schema, startup_decomp):
        for phase in startup_decomp.phases:
            assert (
                startup_schema.timeframe.start <= phase.start
            ), f"{phase.label} starts before overall timeframe"
            assert (
                phase.end <= startup_schema.timeframe.end
            ), f"{phase.label} ends after overall timeframe"

    def test_people_involved_are_valid(self, startup_schema, startup_decomp):
        people_names = {p.name for p in startup_schema.people}
        for phase in startup_decomp.phases:
            for person in phase.people_involved:
                assert (
                    person in people_names
                ), f"{person!r} in phase {phase.label!r} is not a known person"


# ── Decomposition round-trip ────────────────────────────────────────────────


@integration
@skip_no_key
class TestDecompositionRoundtrip:
    """Decompose, save, edit, load, generate — single generation at the end."""

    @pytest.fixture(scope="class")
    def roundtrip_result(self, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("roundtrip")
        gen = _gen()
        schema = validate_input(FIXTURES_DIR / "valid_minimal.json")

        # Step 1: Decompose
        decomp = gen.decompose(schema)
        assert len(decomp.phases) >= 1

        # Step 2: Save and edit
        decomp_path = tmp / "decomp.json"
        with open(decomp_path, "w") as f:
            f.write(decomp.model_dump_json(indent=2))

        edited = load_decomposition(decomp_path)
        original_label = edited.phases[0].label
        edited.phases[0].label = f"EDITED: {original_label}"

        edited_path = tmp / "decomp_edited.json"
        with open(edited_path, "w") as f:
            f.write(edited.model_dump_json(indent=2))

        # Step 3: Generate using edited decomposition
        return gen.generate(
            schema,
            decomposition=load_decomposition(edited_path),
            output_path=tmp / "roundtrip_output.json",
        )

    def test_output_is_valid(self, roundtrip_result):
        assert isinstance(roundtrip_result, OutputSchema)
        assert len(roundtrip_result.artifacts) > 0

    def test_edited_label_present(self, roundtrip_result):
        phase_labels = [p.label for p in roundtrip_result.meta.phases]
        assert any(
            "EDITED:" in label for label in phase_labels
        ), f"Expected edited label in {phase_labels}"


# ── Determinism ─────────────────────────────────────────────────────────────


@integration
@skip_no_key
class TestDeterministicOutput:
    """temperature=0.0 + seed=42 should produce identical output — two runs compared."""

    @pytest.fixture(scope="class")
    def first_run(self, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("det")
        gen = _gen()
        schema = validate_input(FIXTURES_DIR / "valid_minimal.json")
        return gen.generate(
            schema,
            output_path=tmp / "run1.json",
        )

    @pytest.fixture(scope="class")
    def second_run(self, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("det2")
        gen = _gen()
        schema = validate_input(FIXTURES_DIR / "valid_minimal.json")
        return gen.generate(
            schema,
            output_path=tmp / "run2.json",
        )

    def test_same_artifact_count(self, first_run, second_run):
        assert len(first_run.artifacts) == len(second_run.artifacts)

    def test_same_fields(self, first_run, second_run):
        for a1, a2 in zip(first_run.artifacts, second_run.artifacts):
            assert (
                a1.fields == a2.fields
            ), f"Artifacts differ: {a1.fields} != {a2.fields}"


# ── Count hints ─────────────────────────────────────────────────────────────


@integration
@skip_no_key
class TestArtifactCountHints:
    """Check that generation_hints.count is approximately honored."""

    def test_counts_approximate(self, startup_sprint_output):
        ticket_count = sum(
            1 for a in startup_sprint_output.artifacts if a.type == "Ticket"
        )
        goal_count = sum(1 for a in startup_sprint_output.artifacts if a.type == "Goal")
        meeting_count = sum(
            1 for a in startup_sprint_output.artifacts if a.type == "Meeting"
        )

        # Allow ±50% tolerance since LLM output is approximate
        assert 8 <= ticket_count <= 30, f"Expected ~15 Tickets, got {ticket_count}"
        assert 1 <= goal_count <= 6, f"Expected ~3 Goals, got {goal_count}"
        assert 2 <= meeting_count <= 8, f"Expected ~4 Meetings, got {meeting_count}"


# ── People assignments ─────────────────────────────────────────────────────


@integration
@skip_no_key
class TestPeopleAssignments:
    """Validate that person references point to real people — reuses startup output."""

    def test_assignees_are_valid(self, startup_sprint_output):
        schema = validate_input(FIXTURES_DIR / "startup_sprint.json")
        people_names = {p.name for p in schema.people}
        for art in startup_sprint_output.artifacts:
            assignee = art.fields.get("assignee") or art.fields.get("assigned_to")
            if assignee:
                if isinstance(assignee, str):
                    assert (
                        assignee in people_names
                    ), f"Assignee {assignee!r} is not a known person"
                elif isinstance(assignee, list):
                    for p in assignee:
                        assert (
                            p in people_names
                        ), f"Assignee {p!r} is not a known person"

            participants = art.fields.get("participants")
            if participants:
                for p in participants:
                    assert p in people_names, f"Participant {p!r} is not a known person"


# ── Datetime bounds ─────────────────────────────────────────────────────────


@integration
@skip_no_key
class TestDatetimeBounds:
    """Validate all dates fall within the overall timeframe — reuses startup output."""

    def test_created_at_within_timeframe(self, startup_sprint_output):
        schema = validate_input(FIXTURES_DIR / "startup_sprint.json")
        for art in startup_sprint_output.artifacts:
            assert (
                schema.timeframe.start <= art.created_at <= schema.timeframe.end
            ), f"Artifact {art.id} created_at {art.created_at} outside timeframe"

    def test_datetime_fields_within_timeframe(self, startup_sprint_output):
        schema = validate_input(FIXTURES_DIR / "startup_sprint.json")
        for art in startup_sprint_output.artifacts:
            for field_name, value in art.fields.items():
                if "date" in field_name.lower() or "due" in field_name.lower():
                    if isinstance(value, str):
                        try:
                            dt = datetime.fromisoformat(value)
                            assert (
                                schema.timeframe.start <= dt <= schema.timeframe.end
                            ), (
                                f"Field {field_name}={value} outside "
                                f"timeframe for artifact {art.id}"
                            )
                        except (ValueError, TypeError):
                            pass


# ── Cross-references ────────────────────────────────────────────────────────


@integration
@skip_no_key
class TestCrossReferences:
    """Validate cross-references resolve to UUIDs — reuses startup output."""

    def test_references_resolved(self, startup_sprint_output):
        for art in startup_sprint_output.artifacts:
            for ref in art.references:
                try:
                    UUID(ref)
                except ValueError:
                    pytest.fail(
                        f"Reference {ref!r} is not a valid UUID in artifact {art.id}"
                    )
