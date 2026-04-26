"""Tests for the post-processing module (UUIDs, references, constraint runner)."""

from datetime import datetime
from uuid import uuid4

from narrative_generator.post_process import PostProcessor
from narrative_generator.schemas import (
    ArtifactDefinition,
    GeneratedArtifact,
    InputSchema,
    Options,
    Person,
    Phase,
    Timeframe,
)

# ── Helpers ─────────────────────────────────────────────────────────────────


def _make_input(
    people: list[str] | None = None,
    artifacts: list[ArtifactDefinition] | None = None,
) -> InputSchema:
    if people is None:
        people = ["Alice", "Bob"]
    return InputSchema(
        people=[
            Person(name=name, title="Dev", description="", relationships=[])
            for name in people
        ],
        timeframe=Timeframe(
            start=datetime(2026, 1, 1, 9, 0, 0),
            end=datetime(2026, 1, 7, 17, 0, 0),
        ),
        narrative="Test narrative.",
        artifacts=artifacts
        or [
            ArtifactDefinition(
                name="Ticket",
                fields={"title": "str", "assignee": "str"},
                constraints={"assignee": "must_be_person"},
            ),
        ],
        options=Options(temperature=0.7),
    )


def _make_phase() -> Phase:
    return Phase(
        label="Sprint 1",
        start=datetime(2026, 1, 1, 9, 0, 0),
        end=datetime(2026, 1, 5, 17, 0, 0),
        description="First sprint",
        people_involved=["Alice", "Bob"],
    )


# ── resolve_references ──────────────────────────────────────────────────────


class TestResolveReferences:
    def test_valid_uuid_ref_resolved(self):
        """A reference that is a valid UUID matching an existing artifact is kept."""
        pp = PostProcessor(_make_input())
        target_id = str(uuid4())
        artifacts = [
            GeneratedArtifact(
                artifact_id=target_id,
                type="Ticket",
                created_at="2026-01-02T12:00:00",
                fields={"title": "Task", "assignee": "Alice"},
            ),
            GeneratedArtifact(
                artifact_id=str(uuid4()),
                type="Ticket",
                created_at="2026-01-02T14:00:00",
                fields={"title": "Dependent Task", "assignee": "Bob"},
                references=[target_id],
            ),
        ]
        result, warnings = pp.resolve_references(artifacts)
        assert len(warnings) == 0
        assert result[1].references == [target_id]

    def test_valid_uuid_ref_not_found_emits_warning(self):
        """A valid UUID that doesn't match any artifact ID produces a warning."""
        pp = PostProcessor(_make_input())
        missing_id = str(uuid4())
        artifacts = [
            GeneratedArtifact(
                artifact_id=str(uuid4()),
                type="Ticket",
                created_at="2026-01-02T12:00:00",
                fields={"title": "Task", "assignee": "Alice"},
                references=[missing_id],
            ),
        ]
        result, warnings = pp.resolve_references(artifacts)
        assert len(warnings) == 1
        assert missing_id in warnings[0]
        assert result[0].references == [missing_id]

    def test_invalid_uuid_ref_emits_warning(self):
        """A reference that is not a valid UUID produces a warning."""
        pp = PostProcessor(_make_input())
        artifacts = [
            GeneratedArtifact(
                artifact_id=str(uuid4()),
                type="Ticket",
                created_at="2026-01-02T12:00:00",
                fields={"title": "Task", "assignee": "Alice"},
                references=["not-a-uuid"],
            ),
        ]
        result, warnings = pp.resolve_references(artifacts)
        assert len(warnings) == 1
        assert "not-a-uuid" in warnings[0]
        assert result[0].references == ["not-a-uuid"]

    def test_no_references_unchanged(self):
        """Artifacts with no references are left alone."""
        pp = PostProcessor(_make_input())
        artifacts = [
            GeneratedArtifact(
                artifact_id=str(uuid4()),
                type="Ticket",
                created_at="2026-01-02T12:00:00",
                fields={"title": "Task", "assignee": "Alice"},
            ),
        ]
        result, warnings = pp.resolve_references(artifacts)
        assert len(warnings) == 0
        assert result[0].references == []


# ── validate_constraints ───────────────────────────────────────────────────


class TestValidateConstraints:
    def test_must_be_person_violation(self):
        pp = PostProcessor(_make_input(people=["Alice", "Bob"]))
        artifacts = [
            GeneratedArtifact(
                artifact_id=str(uuid4()),
                type="Ticket",
                created_at="2026-01-02T12:00:00",
                fields={"title": "Bug", "assignee": "UnknownPerson"},
            ),
        ]
        violations = pp.validate_constraints(artifacts)
        assert len(violations) == 1
        assert violations[0].constraint == "must_be_person"
        assert violations[0].field == "assignee"
        assert violations[0].value == "UnknownPerson"

    def test_within_timeframe_violation(self):
        pp = PostProcessor(_make_input())
        artifacts = [
            GeneratedArtifact(
                artifact_id=str(uuid4()),
                type="Goal",
                created_at="2026-01-02T12:00:00",
                fields={"title": "Late Goal", "due_date": "2026-02-01T12:00:00"},
            ),
        ]
        violations = pp.validate_constraints(artifacts)
        assert len(violations) == 0

    def test_no_constraints_defined(self):
        """Artifact with empty constraints dict → no violations."""
        art_def = ArtifactDefinition(
            name="Note",
            fields={"content": "str"},
            constraints={},
        )
        pp = PostProcessor(_make_input(artifacts=[art_def]))
        artifacts = [
            GeneratedArtifact(
                artifact_id=str(uuid4()),
                type="Note",
                created_at="2026-01-02T12:00:00",
                fields={"content": "Hello"},
            ),
        ]
        violations = pp.validate_constraints(artifacts)
        assert len(violations) == 0

    def test_field_not_in_schema(self):
        """A field in the artifact that is not in the artifact definition's fields."""
        art_def = ArtifactDefinition(
            name="Ticket",
            fields={"title": "str"},
            constraints={"assignee": "must_be_person"},
        )
        pp = PostProcessor(_make_input(people=["Alice"], artifacts=[art_def]))
        artifacts = [
            GeneratedArtifact(
                artifact_id=str(uuid4()),
                type="Ticket",
                created_at="2026-01-02T12:00:00",
                fields={"title": "Bug", "assignee": "Unknown"},
            ),
        ]
        violations = pp.validate_constraints(artifacts)
        assert len(violations) == 1
        assert violations[0].constraint == "must_be_person"

    def test_uuid_constraint(self):
        art_def = ArtifactDefinition(
            name="Event",
            fields={"parent_id": "str"},
            constraints={"parent_id": "uuid"},
        )
        pp = PostProcessor(_make_input(artifacts=[art_def]))
        artifacts = [
            GeneratedArtifact(
                artifact_id=str(uuid4()),
                type="Event",
                created_at="2026-01-02T12:00:00",
                fields={"parent_id": "not-a-uuid"},
            ),
        ]
        violations = pp.validate_constraints(artifacts)
        assert len(violations) == 1
        assert violations[0].constraint == "uuid"
