"""NarrativeOrchestrator — DSPy Module wiring decomposition, generation, post-processing, and validation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from uuid import UUID

import structlog

log = structlog.get_logger()

import dspy

from narrative_generator.post_process import PostProcessor
from narrative_generator.schemas import (
    ArtifactInstance,
    ConstraintViolation,
    DecompositionSchema,
    InputSchema,
    OutputMeta,
    OutputSchema,
    Phase,
    ValidationReport,
)
from narrative_generator.signatures import (
    ArtifactGenerator,
    CoherenceValidator,
    NarrativeDecomposer,
)


class NarrativeOrchestrator(dspy.Module):
    """Orchestrates the full narrative generation pipeline.

    Steps:
    1. Decompose the narrative into time‑bound phases (or use a provided decomposition).
    2. For each phase × artifact type, call the artifact generator with accumulated context.
    3. Post‑process each batch (UUIDs, created_at, references, constraints).
    4. Sort artifacts chronologically.
    5. Optionally run coherence validation.
    6. Return an ``OutputSchema``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.decomposer = dspy.ChainOfThought(NarrativeDecomposer)
        self.generator = dspy.ChainOfThought(ArtifactGenerator)
        self.validator = dspy.ChainOfThought(CoherenceValidator)

    def forward(
        self,
        input_data: InputSchema,
        decomposition: DecompositionSchema | dict | None = None,
    ) -> OutputSchema:
        # ── 1. Resolve decomposition ─────────────────────────────────────
        if decomposition is None:
            phases = self._decompose(input_data)
        elif isinstance(decomposition, dict):
            phases = DecompositionSchema.model_validate(decomposition).phases
        else:
            phases = decomposition.phases

        # ── 2. Per‑phase generation ──────────────────────────────────────
        all_raw: list[dict] = []
        all_violations: list[ConstraintViolation] = []
        days = (input_data.timeframe.end - input_data.timeframe.start).days
        len_people = len(input_data.people)

        for phase in phases:
            log.info(f"  Phase: {phase.label} ({len(phase.people_involved)} people)")
            for art_def in input_data.artifacts:
                # Evaluate count hint
                count_expr = art_def.generation_hints.count
                try:
                    count = eval(count_expr, {"__builtins__": {}}, {"len_people": len_people, "days": days})
                except Exception:
                    count = 1

                log.info(f"    Generating {art_def.name} (count={count})...")

                # Serialise previous artifacts as context for the LLM
                prev_json = json.dumps(all_raw, default=str)

                new_raw = self._generate(phase, art_def, count, prev_json)

                if new_raw:
                    log.info(f"    -> {len(new_raw)} {art_def.name}(s) generated")
                    # Assign UUIDs and created_at immediately
                    pp = PostProcessor(input_data)
                    new_raw = pp.assign_uuids(new_raw)
                    for art in new_raw:
                        art["created_at"] = phase.start
                    all_raw.extend(new_raw)
                else:
                    log.warning(f"    -> No {art_def.name}(s) generated")

        # ── 3. Global post-processing ────────────────────────────────────
        log.info(f"  Post-processing {len(all_raw)} total artifacts...")
        pp = PostProcessor(input_data)
        all_raw = pp.resolve_references(all_raw)
        all_violations = pp.validate_constraints(all_raw)
        if all_violations:
            log.warning(f"  {len(all_violations)} constraint violation(s) found")
        else:
            log.info("  No constraint violations")
        all_artifacts = []
        for art in all_raw:
            all_artifacts.append(
                ArtifactInstance(
                    type=art.get("type", ""),
                    id=UUID(art["id"]),
                    created_at=art["created_at"],
                    fields=art.get("fields", {}),
                    references=art.get("references", []),
                )
            )

        # ── 4. Sort by created_at ────────────────────────────────────────
        all_artifacts.sort(key=lambda a: a.created_at)

        # ── 4. Validation ────────────────────────────────────────────────
        validation = ValidationReport(
            passed=True,
            constraint_violations=all_violations,
            coherence_changes=[],
            warnings=[],
        )

        if not input_data.options.skip_validation and all_artifacts:
            artifacts_json = json.dumps([a.model_dump(mode="json") for a in all_artifacts], default=str)
            warnings_json = json.dumps(
                [v.model_dump() for v in all_violations], default=str
            )

            try:
                val_result = self.validator(
                    narrative=input_data.narrative,
                    timeframe_start=input_data.timeframe.start.isoformat(),
                    timeframe_end=input_data.timeframe.end.isoformat(),
                    people_json=json.dumps(
                        [p.model_dump() for p in input_data.people], default=str
                    ),
                    artifacts_json=artifacts_json,
                    constraint_warnings=warnings_json,
                )

                corrected = json.loads(val_result.corrected_artifacts)
                summary = val_result.validation_summary

                if corrected:
                    all_artifacts = [
                        ArtifactInstance(**a) if isinstance(a, dict) else a
                        for a in corrected
                    ]
                if summary:
                    validation.warnings.append(summary)
                    validation.coherence_changes.append(summary)
            except Exception as e:
                log.warning(f"  Validation skipped: {e}")

        # ── 5. Build output ──────────────────────────────────────────────
        meta = OutputMeta(
            generated_at=datetime.now(timezone.utc),
            model=input_data.options.model,
            temperature=input_data.options.temperature,
            seed=input_data.options.seed,
            phases=phases,
        )

        return OutputSchema(
            meta=meta,
            artifacts=all_artifacts,
            validation=validation,
        )

    # ── Internal helpers ──────────────────────────────────────────────

    def _decompose(self, input_data: InputSchema) -> list[Phase]:
        """Call the decomposer LM and return a list of Phase objects."""
        result = self.decomposer(
            narrative=input_data.narrative,
            timeframe_start=input_data.timeframe.start.isoformat(),
            timeframe_end=input_data.timeframe.end.isoformat(),
            people=json.dumps([p.model_dump() for p in input_data.people], default=str),
            artifact_definitions=json.dumps(
                [a.model_dump() for a in input_data.artifacts], default=str
            ),
        )
        decomp_dict = json.loads(result.decomposition)
        return DecompositionSchema.model_validate(decomp_dict).phases

    def _generate(
        self,
        phase: Phase,
        art_def: "ArtifactDefinition",  # noqa: F821
        count: int,
        previous_artifacts: str,
    ) -> list[dict]:
        """Call the generator LM and return raw artifact dicts."""
        hints = {
            "count": str(count),
            "ordering": art_def.generation_hints.ordering,
        }
        try:
            result = self.generator(
                phase_label=phase.label,
                phase_description=phase.description,
                phase_start=phase.start.isoformat(),
                phase_end=phase.end.isoformat(),
                people_involved=json.dumps(phase.people_involved),
                artifact_name=art_def.name,
                field_schema=json.dumps(art_def.fields, default=str),
                generation_hints=json.dumps(hints),
                previous_artifacts=previous_artifacts,
            )
            raw = json.loads(result.new_artifacts)
            if isinstance(raw, list):
                for item in raw:
                    item["type"] = art_def.name
                return raw
        except Exception:
            pass
        return []
