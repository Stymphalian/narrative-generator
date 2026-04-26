"""Post-processing: UUID assignment, cross-reference resolution, constraint runner."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from narrative_generator.constraints import ConstraintContext, check_constraint
from narrative_generator.schemas import (
    ArtifactInstance,
    ConstraintViolation,
    InputSchema,
    Phase,
)


class PostProcessor:
    """Assigns UUIDs, resolves cross-references, and validates constraints."""

    def __init__(self, input_schema: InputSchema) -> None:
        self.people_names = {p.name for p in input_schema.people}
        self.t_start = input_schema.timeframe.start
        self.t_end = input_schema.timeframe.end
        # Index artifact definitions by name for fast lookup
        self.artifact_defs: dict[str, dict[str, Any]] = {
            ad.name: {
                "fields": ad.fields,
                "constraints": ad.constraints,
            }
            for ad in input_schema.artifacts
        }

    # ── UUID assignment ─────────────────────────────────────────────────

    def assign_uuids(self, artifacts: list[dict]) -> list[dict]:
        """Assign a valid UUID ``id`` to each artifact, replacing any invalid IDs."""
        for art in artifacts:
            existing = art.get("id")
            if existing:
                try:
                    UUID(existing)
                    continue  # already a valid UUID
                except (ValueError, AttributeError):
                    pass  # invalid — replace below
            art["id"] = str(uuid4())
        return artifacts

    # ── Cross-reference resolution ──────────────────────────────────────

    def resolve_references(
        self,
        artifacts: list[dict],
    ) -> tuple[list[dict], list[str]]:
        """Resolve named mentions in each artifact's ``references`` list to UUIDs.

        Matching is case-insensitive substring search against the ``title`` or ``name``
        field of other artifacts. If no match is found the reference string is kept
        as-is and a warning is emitted.

        Returns ``(artifacts, warnings)``.
        """
        # Build a lookup: (lowercase title/name) → id
        title_to_id: dict[str, str] = {}
        for art in artifacts:
            art_id = art.get("id")
            if art_id is None:
                continue
            fields = art.get("fields", {})
            for key in ("title", "name"):
                val = fields.get(key)
                if isinstance(val, str) and val.lower() not in title_to_id:
                    title_to_id[val.lower()] = art_id

        warnings: list[str] = []
        for art in artifacts:
            refs = art.get("references", [])
            if not refs:
                continue
            resolved: list[str] = []
            for ref in refs:
                # Already a valid UUID — keep it as-is, no name resolution needed
                try:
                    UUID(ref)
                    resolved.append(ref)
                    continue
                except (ValueError, AttributeError):
                    pass
                match = title_to_id.get(ref.lower())
                if match is not None:
                    resolved.append(match)
                else:
                    # Try substring matching
                    found = None
                    ref_lower = ref.lower()
                    for title_lower, art_id in title_to_id.items():
                        if ref_lower in title_lower or title_lower in ref_lower:
                            found = art_id
                            break
                    if found is not None:
                        resolved.append(found)
                    else:
                        warnings.append(
                            f"Unresolved reference {ref!r} in artifact "
                            f"'{art.get('fields', {}).get('title', art.get('id', '?'))}'"
                        )
                        resolved.append(ref)
            art["references"] = resolved

        return artifacts, warnings

    # ── Constraint validation ───────────────────────────────────────────

    def validate_constraints(self, artifacts: list[dict]) -> list[ConstraintViolation]:
        """Run all named constraint checkers and collect violations.

        Returns a list of ``ConstraintViolation`` instances (may be empty).
        """
        ctx = ConstraintContext(
            people_names=self.people_names,
            t_start=self.t_start,
            t_end=self.t_end,
        )
        violations: list[ConstraintViolation] = []

        for art in artifacts:
            art_type = art.get("type", "")
            defn = self.artifact_defs.get(art_type)
            if defn is None:
                continue  # unknown artifact type — skip

            constraints = defn["constraints"]
            if not constraints:
                continue

            fields = art.get("fields", {})
            art_id = art.get("id", "?")

            for field_name, constraint_name in constraints.items():
                value = fields.get(field_name)
                # Attempt to parse string datetimes for within_timeframe
                if constraint_name == "within_timeframe" and isinstance(value, str):
                    try:
                        value = datetime.fromisoformat(value)
                    except (ValueError, TypeError):
                        pass

                try:
                    passed = check_constraint(constraint_name, value, ctx)
                except (TypeError, ValueError):
                    passed = False

                if not passed:
                    violations.append(
                        ConstraintViolation(
                            artifact_id=art_id,
                            field=field_name,
                            constraint=constraint_name,
                            value=value,
                            severity="warning",
                        )
                    )

        return violations

    # ── Full pipeline ───────────────────────────────────────────────────

    def process(
        self,
        raw_artifacts: list[dict],
        phase: Phase,
    ) -> tuple[list[ArtifactInstance], list[ConstraintViolation]]:
        """Run the full post-processing pipeline.

        1. Assign UUIDs to artifacts without an ``id``.
        2. Set ``created_at`` from the phase start datetime.
        3. Resolve cross-references.
        4. Validate constraints.

        Returns ``(artifacts, violations)``.
        """
        artifacts = self.assign_uuids(raw_artifacts)
        artifacts, ref_warnings = self.resolve_references(artifacts)

        # Set created_at from phase
        for art in artifacts:
            art["created_at"] = phase.start

        violations = self.validate_constraints(artifacts)

        # Convert to ArtifactInstance objects
        instances = []
        for art in artifacts:
            instances.append(
                ArtifactInstance(
                    type=art.get("type", ""),
                    id=UUID(art["id"]),
                    created_at=art["created_at"],
                    fields=art.get("fields", {}),
                    references=art.get("references", []),
                )
            )

        return instances, violations
