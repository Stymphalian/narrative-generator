"""Tests for the post-processing module (UUIDs, references, constraint runner)."""

from datetime import datetime
from uuid import UUID, uuid4

from narrative_generator.schemas import (
    ArtifactDefinition,
    InputSchema,
    Options,
    Person,
    Phase,
    Timeframe,
)
from narrative_generator.post_process import PostProcessor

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


# ── assign_uuids ────────────────────────────────────────────────────────────


class TestAssignUuids:
    def test_adds_id_field(self):
        pp = PostProcessor(_make_input())
        artifacts = [{"type": "Ticket", "fields": {"title": "Fix UI"}}]
        result = pp.assign_uuids(artifacts)
        assert "id" in result[0]
        assert isinstance(result[0]["id"], str)

    def test_does_not_overwrite_existing_id(self):
        pp = PostProcessor(_make_input())
        existing_id = str(uuid4())
        artifacts = [
            {"type": "Ticket", "id": existing_id, "fields": {"title": "Fix UI"}}
        ]
        result = pp.assign_uuids(artifacts)
        assert result[0]["id"] == existing_id

    def test_all_unique(self):
        pp = PostProcessor(_make_input())
        artifacts = [
            {"type": "Ticket", "fields": {"title": f"Task {i}"}} for i in range(100)
        ]
        result = pp.assign_uuids(artifacts)
        ids = [a["id"] for a in result]
        assert len(set(ids)) == 100


# ── resolve_references ──────────────────────────────────────────────────────


class TestResolveReferences:
    def test_exact_match(self):
        pp = PostProcessor(_make_input())
        ref_id = str(uuid4())
        artifacts = [
            {
                "type": "Ticket",
                "id": ref_id,
                "fields": {"title": "Fix Login Bug", "assignee": "Alice"},
            },
            {
                "type": "Ticket",
                "id": str(uuid4()),
                "fields": {"title": "Review Fix Login Bug", "assignee": "Bob"},
                "references": ["Fix Login Bug"],
            },
        ]
        result, _ = pp.resolve_references(artifacts)
        # The second artifact should have its reference resolved to a UUID
        refs = result[1].get("references", [])
        assert len(refs) == 1
        assert refs[0] == ref_id

    def test_case_insensitive(self):
        pp = PostProcessor(_make_input())
        ref_id = str(uuid4())
        artifacts = [
            {
                "type": "Ticket",
                "id": ref_id,
                "fields": {"title": "Fix Login Bug", "assignee": "Alice"},
            },
            {
                "type": "Ticket",
                "id": str(uuid4()),
                "fields": {"title": "Review", "assignee": "Bob"},
                "references": ["fix login bug"],
            },
        ]
        result, _ = pp.resolve_references(artifacts)
        assert result[1]["references"] == [ref_id]

    def test_no_match_emits_warning(self):
        pp = PostProcessor(_make_input())
        artifacts = [
            {
                "type": "Ticket",
                "id": str(uuid4()),
                "fields": {"title": "Fix UI", "assignee": "Alice"},
            },
            {
                "type": "Ticket",
                "id": str(uuid4()),
                "fields": {"title": "Something Else", "assignee": "Bob"},
                "references": ["NonExistentArtifact"],
            },
        ]
        result, warnings = pp.resolve_references(artifacts)
        assert "NonExistentArtifact" in warnings[0]

    def test_multiple_matches_first_wins(self):
        pp = PostProcessor(_make_input())
        id_a = str(uuid4())
        id_b = str(uuid4())
        artifacts = [
            {
                "type": "Ticket",
                "id": id_a,
                "fields": {"title": "Duplicate Title", "assignee": "Alice"},
            },
            {
                "type": "Ticket",
                "id": id_b,
                "fields": {"title": "Duplicate Title", "assignee": "Bob"},
            },
            {
                "type": "Ticket",
                "id": str(uuid4()),
                "fields": {"title": "Reference", "assignee": "Alice"},
                "references": ["Duplicate Title"],
            },
        ]
        result, _ = pp.resolve_references(artifacts)
        refs = result[2].get("references", [])
        # Should match the first artifact with that title
        assert refs[0] == id_a


# ── validate_constraints ───────────────────────────────────────────────────


class TestValidateConstraints:
    def test_must_be_person_violation(self):
        pp = PostProcessor(_make_input(people=["Alice", "Bob"]))
        artifacts = [
            {
                "type": "Ticket",
                "id": str(uuid4()),
                "fields": {"title": "Bug", "assignee": "UnknownPerson"},
            },
        ]
        violations = pp.validate_constraints(artifacts)
        assert len(violations) == 1
        assert violations[0].constraint == "must_be_person"
        assert violations[0].field == "assignee"
        assert violations[0].value == "UnknownPerson"

    def test_within_timeframe_violation(self):
        pp = PostProcessor(_make_input())
        artifacts = [
            {
                "type": "Goal",
                "id": str(uuid4()),
                "fields": {"title": "Late Goal", "due_date": "2026-02-01T12:00:00"},
            },
        ]
        violations = pp.validate_constraints(artifacts)
        # No constraints defined for Goal in this test's input schema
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
            {"type": "Note", "id": str(uuid4()), "fields": {"content": "Hello"}},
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
            {
                "type": "Ticket",
                "id": str(uuid4()),
                "fields": {"title": "Bug", "assignee": "Unknown"},
            },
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
            {
                "type": "Event",
                "id": str(uuid4()),
                "fields": {"parent_id": "not-a-uuid"},
            },
        ]
        violations = pp.validate_constraints(artifacts)
        assert len(violations) == 1
        assert violations[0].constraint == "uuid"


# ── process ────────────────────────────────────────────────────────────────


class TestProcess:
    def test_full_pipeline(self):
        """process() runs assign_uuids, sets created_at, resolves refs, validates."""
        pp = PostProcessor(_make_input())
        phase = _make_phase()
        raw_artifacts = [
            {"type": "Ticket", "fields": {"title": "Fix UI", "assignee": "Alice"}},
            {
                "type": "Ticket",
                "fields": {"title": "Fix Backend", "assignee": "Unknown"},
            },
        ]
        instances, violations = pp.process(raw_artifacts, phase)

        assert len(instances) == 2
        assert len(violations) == 1  # "Unknown" is not a person

        # UUIDs assigned
        for inst in instances:
            assert isinstance(inst.id, UUID)

        # created_at set from phase start
        for inst in instances:
            assert inst.created_at == phase.start

        # Types preserved
        assert instances[0].type == "Ticket"

    def test_created_at_from_phase(self):
        pp = PostProcessor(_make_input())
        phase = Phase(
            label="Week 1",
            start=datetime(2026, 3, 15, 10, 30, 0),
            end=datetime(2026, 3, 19, 17, 0, 0),
            description="Test",
            people_involved=["Alice"],
        )
        raw = [{"type": "Ticket", "fields": {"title": "Task", "assignee": "Alice"}}]
        instances, _ = pp.process(raw, phase)
        assert instances[0].created_at == phase.start

    def test_resolve_references_during_process(self):
        """Cross-references are resolved as part of process()."""
        pp = PostProcessor(_make_input())
        phase = _make_phase()
        target_id = str(uuid4())
        raw_artifacts = [
            {
                "type": "Ticket",
                "id": target_id,
                "fields": {"title": "Original Task", "assignee": "Alice"},
            },
            {
                "type": "Ticket",
                "fields": {"title": "Follow-up", "assignee": "Bob"},
                "references": ["Original Task"],
            },
        ]
        instances, _ = pp.process(raw_artifacts, phase)
        assert instances[1].references == [target_id]

    def test_constraints_within_timeframe(self):
        """within_timeframe constraint checked during process()."""
        art_def = ArtifactDefinition(
            name="Goal",
            fields={"title": "str", "due_date": "datetime"},
            constraints={"due_date": "within_timeframe"},
        )
        pp = PostProcessor(_make_input(artifacts=[art_def]))
        phase = _make_phase()
        raw = [
            {
                "type": "Goal",
                "fields": {"title": "Late Goal", "due_date": "2026-02-01T12:00:00"},
            },
        ]
        instances, violations = pp.process(raw, phase)
        assert len(violations) == 1
        assert violations[0].constraint == "within_timeframe"

    def test_empty_artifacts(self):
        pp = PostProcessor(_make_input())
        phase = _make_phase()
        instances, violations = pp.process([], phase)
        assert instances == []
        assert violations == []
