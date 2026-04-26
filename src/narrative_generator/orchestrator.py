"""Orchestrates decomposition, generation, post-processing, and validation."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

import structlog

log = structlog.get_logger()

import dspy

from narrative_generator.expand_narrative import ExpandNarrative
from narrative_generator.post_process import PostProcessor
from narrative_generator.schemas import (
    ArtifactDefinition,
    ArtifactInstance,
    DecompositionSchema,
    GeneratedArtifact,
    GenerationHints,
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
    2. For each phase x artifact type, call the generator with accumulated context.
    3. Post‑process each batch (UUIDs, created_at, references, constraints).
    4. Sort artifacts chronologically.
    5. Optionally run coherence validation.
    6. Return an ``OutputSchema``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.expander = ExpandNarrative()
        self.decomposer = dspy.ChainOfThought(NarrativeDecomposer)
        self.generator = dspy.ChainOfThought(ArtifactGenerator)
        self.validator = dspy.ChainOfThought(CoherenceValidator)

    def forward(
        self,
        input_data: InputSchema,
    ) -> OutputSchema:
        # ── 0. Expand narrative ─────────────────────────────────────────
        expansion = self.expander(
            people=input_data.people,
            timeframe_start=input_data.timeframe.start.isoformat(),
            timeframe_end=input_data.timeframe.end.isoformat(),
            narrative=input_data.narrative,
        )
        input_data.narrative = expansion.expanded_narrative
        log.info("  Narrative expanded")

        # ── 1. Decompose ────────────────────────────────────────────────
        phases = self._decompose(input_data)

        # ── 2. Per‑phase generation ──────────────────────────────────────
        generated_artifacts: list[GeneratedArtifact] = []

        for phase in phases:
            log.info(f"  Phase: {phase.label} ({len(phase.people_involved)} people)")
            for art_def in input_data.artifacts:
                # Build per-person counts for this artifact type from the phase.
                person_counts: dict[str, int] = {
                    person: phase.artifact_counts.get(person, {}).get(art_def.name, 0)
                    for person in phase.people_involved
                }
                # Filter out people with zero count
                person_counts = {k: v for k, v in person_counts.items() if v > 0}
                # Fallback: if no counts defined, give 1 to each person
                if not person_counts:
                    person_counts = {p: 1 for p in phase.people_involved}

                total = sum(person_counts.values())
                log.info(
                    f"    Generating {art_def.name} (total={total}, "
                    f"per-person={person_counts})..."
                )

                new_raw: list[GeneratedArtifact] = self._generate(
                    phase,
                    art_def,
                    person_counts,
                    generated_artifacts,
                    retries=input_data.options.generation_retries,
                )

                if new_raw:
                    log.info(f"    -> {len(new_raw)} {art_def.name}(s) generated")
                    generated_artifacts.extend(new_raw)
                else:
                    log.warning(f"    -> No {art_def.name}(s) generated")

        # ── 3. Global post-processing ────────────────────────────────────
        log.info(f"  Post-processing {len(generated_artifacts)} total artifacts...")
        pp = PostProcessor(input_data)
        generated_artifacts, ref_warnings = pp.resolve_references(generated_artifacts)
        for w in ref_warnings:
            log.warning(f"  Reference warning: {w}")
        all_violations = pp.validate_constraints(generated_artifacts)
        if all_violations:
            log.warning(f"  {len(all_violations)} constraint violation(s) found")
        else:
            log.info("  No constraint violations")
        all_artifacts: list[ArtifactInstance] = []
        for art in generated_artifacts:
            all_artifacts.append(
                ArtifactInstance(
                    type=art.type,
                    id=uuid.UUID(art.artifact_id),
                    created_at=datetime.fromisoformat(art.created_at),
                    fields=art.fields,
                    references=art.references,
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
            try:
                val_result = self.validator(
                    narrative=input_data.narrative,
                    timeframe_start=input_data.timeframe.start.isoformat(),
                    timeframe_end=input_data.timeframe.end.isoformat(),
                    people=input_data.people,
                    artifacts=all_artifacts,
                    constraint_violations=all_violations,
                )

                corrected = val_result.corrected_artifacts
                summary = val_result.validation_summary

                if corrected:
                    all_artifacts = [
                        a if isinstance(a, ArtifactInstance) else ArtifactInstance(**a)
                        for a in corrected
                    ]
                    all_artifacts.sort(key=lambda a: a.created_at)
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
            people=input_data.people,
            artifact_definitions=input_data.artifacts,
        )
        # DSPy's JSON adapter parses the output into a DecompositionSchema.
        decomp: DecompositionSchema = result.decomposition
        return decomp.phases

    def _generate(
        self,
        phase: Phase,
        art_def: ArtifactDefinition,
        person_counts: dict[str, int],
        previous_artifacts: list[GeneratedArtifact],
        retries: int = 2,
    ) -> list[GeneratedArtifact]:
        """Call the generator LM and return pre-processed artifact models.

        Retries up to *retries* times if the LM response cannot be parsed.
        """
        hints = GenerationHints(
            artifact_counts=person_counts,
            ordering=art_def.generation_hints.ordering,
        )

        for attempt in range(retries + 1):
            result = None
            try:
                kwargs = dict(
                    phase_label=phase.label,
                    phase_description=phase.description,
                    phase_start=phase.start.isoformat(),
                    phase_end=phase.end.isoformat(),
                    people_involved=phase.people_involved,
                    artifact_name=art_def.name,
                    field_schema=art_def.fields,
                    generation_hints=hints,
                    previous_artifacts=previous_artifacts,
                )

                if attempt > 0:
                    kwargs["config"] = json.dumps({"rollout_id": str(attempt)})
                    log.warning(f"    Retry {attempt}/{retries} for {art_def.name}...")

                result = self.generator(**kwargs)
                raw: list[GeneratedArtifact] = result.new_artifacts

                if not isinstance(raw, list):
                    if attempt < retries:
                        log.warning(
                            f"    Parse failed for {art_def.name}, "
                            f"attempt {attempt + 1}/{retries + 1}"
                        )
                        log.warning(
                            "    Raw type=%s, preview=%s",
                            type(raw).__name__,
                            str(raw)[:200],
                        )
                    else:
                        log.warning(f"    All retries exhausted for {art_def.name}")
                    continue

                # Good response — assign type and artifact_id for post-processing
                for ga in raw:
                    ga.type = art_def.name
                    ga.artifact_id = str(uuid.uuid4())
                return raw

            except Exception as e:
                if result is not None:
                    raw_val = getattr(result, "new_artifacts", "N/A")
                    raw_type = type(raw_val).__name__
                    preview = (
                        str(raw_val)[:200]
                        if isinstance(raw_val, (str, list, dict))
                        else str(raw_val)
                    )
                    log.warning(f"  raw type={raw_type}, preview={preview}")
                log.warning(
                    f"_generate failed for {art_def.name} (attempt {attempt + 1}): {e}"
                )

                if attempt >= retries:
                    return []

        return []
