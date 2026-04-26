"""Post-processing: UUID assignment, cross-reference resolution, constraint runner."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from narrative_generator.constraints import ConstraintContext, check_constraint
from narrative_generator.schemas import (
    ConstraintViolation,
    GeneratedArtifact,
    InputSchema,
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

    # ── Cross-reference resolution ──────────────────────────────────────

    def resolve_references(
        self,
        artifacts: list[GeneratedArtifact],
    ) -> tuple[list[GeneratedArtifact], list[str]]:
        """Validate that all references point to valid artifact IDs.

        Each reference must be a valid UUID that matches an existing
        artifact's ``artifact_id``. Invalid or unresolvable references
        are kept as-is and a warning is emitted.

        Returns ``(artifacts, warnings)``.
        """
        valid_ids: set[str] = {art.artifact_id for art in artifacts if art.artifact_id}

        warnings: list[str] = []
        for art in artifacts:
            refs = art.references
            if not refs:
                continue
            resolved: list[str] = []
            for ref in refs:
                try:
                    UUID(ref)
                except (ValueError, AttributeError):
                    warnings.append(
                        f"Invalid reference {ref!r} in artifact {art.artifact_id}"
                    )
                    resolved.append(ref)
                    continue

                if ref in valid_ids:
                    resolved.append(ref)
                else:
                    warnings.append(
                        f"Unresolved reference {ref!r} in artifact {art.artifact_id}"
                    )
                    resolved.append(ref)
            art.references = resolved

        return artifacts, warnings

    # ── Constraint validation ───────────────────────────────────────────

    def validate_constraints(
        self, artifacts: list[GeneratedArtifact]
    ) -> list[ConstraintViolation]:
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
            art_type = art.type
            defn = self.artifact_defs.get(art_type)
            if defn is None:
                continue  # unknown artifact type — skip

            constraints = defn["constraints"]
            if not constraints:
                continue

            fields = art.fields
            art_id = art.artifact_id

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
