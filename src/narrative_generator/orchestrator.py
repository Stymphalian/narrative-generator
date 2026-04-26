"""Orchestrates decomposition, generation, post-processing, and validation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

import structlog

log = structlog.get_logger()

import dspy

from narrative_generator.post_process import PostProcessor
from narrative_generator.schemas import (
    ArtifactDefinition,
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


def _parse_artifact_list(raw: Any) -> list | None:
    """Try to parse *raw* as a list of artifact dicts.

    Handles various formats the LM might return:
    - Already a Python list (parsed by DSPy JSON adapter)
    - Valid JSON string (double quotes)
    - Markdown code-fenced JSON (```json ... ```)
    - Python repr string (single quotes)
    - A JSON object wrapping the array under keys like "artifacts"
    """
    if isinstance(raw, list):
        return raw
    if not isinstance(raw, str):
        return None

    text = raw.strip()

    # ── Strip markdown code fences ─────────────────────────────────────
    import re

    if text.startswith("```"):
        # Remove opening fence (possibly ```json, ```python, or just ```)
        text = re.sub(r"^```[a-z]*\s*\n?", "", text)
        # Remove closing fence
        text = re.sub(r"\n?```\s*$", "", text)
        text = text.strip()

    # ── Strip leading/trailing whitespace and control characters ───────
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)

    # ── Try valid JSON first ───────────────────────────────────────────
    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
    except json.JSONDecodeError:
        pass

    # ── Handle Python repr (single quotes) for both lists and objects ──
    def _convert_py_repr_to_json(s: str) -> str | None:
        """Convert Python repr-style single-quoted strings to valid JSON."""
        try:
            # 1. Replace single-quoted keys:  {'key': → {"key":
            converted = re.sub(r"'(\w+)'\s*:", r'"\1":', s)
            # 2. Replace single-quoted string values:  : 'value' → : "value"
            converted = re.sub(r":\s*'([^']*)'", r': "\1"', converted)
            # 3. Replace remaining single quotes with double (covers other cases)
            converted = converted.replace("'", '"')
            return converted
        except re.error:
            return None

    # Try object-wrapping patterns: the LM may return a dict like
    # {"artifacts": [...]} or {"new_artifacts": [...]} instead of bare array
    def _unwrap_object(text: str) -> str | None:
        """If text is a JSON object, try to extract a top-level array value."""
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                for key in ("artifacts", "new_artifacts", "items", "data", "result"):
                    val = obj.get(key)
                    if isinstance(val, list):
                        return json.dumps(val)
                    if isinstance(val, str):
                        # The value might itself be a JSON-encoded string
                        inner = val.strip()
                        if inner.startswith("["):
                            return inner
        except json.JSONDecodeError:
            pass
        return None

    unwrapped = _unwrap_object(text)
    if unwrapped is not None:
        return json.loads(unwrapped)

    # For object-like text, try the Python repr conversion then unwrap
    if text.startswith("{") and (text.endswith("}") or text.endswith("}]")):
        converted = _convert_py_repr_to_json(text)
        if converted:
            try:
                unwrapped = _unwrap_object(converted)
                if unwrapped is not None:
                    return json.loads(unwrapped)
            except (json.JSONDecodeError, TypeError):
                pass

    # Try Python repr conversion for bare arrays
    if text.startswith("[") and text.endswith("]"):
        converted = _convert_py_repr_to_json(text)
        if converted:
            try:
                result = json.loads(converted)
                if isinstance(result, list):
                    return result
            except json.JSONDecodeError:
                pass

    # ── Last resort: try python literal eval for complex repr patterns ─
    try:
        import ast

        parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            for key in ("artifacts", "new_artifacts", "items", "data", "result"):
                val = parsed.get(key)
                if isinstance(val, list):
                    return val
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        pass

    return None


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
        self.decomposer = dspy.ChainOfThought(NarrativeDecomposer)
        self.generator = dspy.ChainOfThought(ArtifactGenerator)
        self.validator = dspy.ChainOfThought(CoherenceValidator)

    def forward(
        self,
        input_data: InputSchema,
        decomposition: DecompositionSchema | dict | None = None,
        decompose_only: bool = False,
    ) -> OutputSchema:
        # ── 1. Resolve decomposition ─────────────────────────────────────
        if decomposition is None:
            phases = self._decompose(input_data)
        elif isinstance(decomposition, dict):
            phases = DecompositionSchema.model_validate(decomposition).phases
        else:
            phases = decomposition.phases

        # ── 1.5 Decompose-only early exit ──────────────────────────────
        if decompose_only:
            meta = OutputMeta(
                generated_at=datetime.now(timezone.utc),
                model=input_data.options.model,
                temperature=input_data.options.temperature,
                seed=input_data.options.seed,
                phases=phases,
            )
            return OutputSchema(
                meta=meta,
                artifacts=[],
                validation=ValidationReport(passed=True),
            )

        # ── 2. Per‑phase generation ──────────────────────────────────────
        all_raw: list[dict] = []
        all_violations: list[ConstraintViolation] = []
        days = (input_data.timeframe.end - input_data.timeframe.start).days
        len_people = len(input_data.people)

        for phase in phases:
            log.info(f"  Phase: {phase.label} ({len(phase.people_involved)} people)")
            for art_def in input_data.artifacts:
                count = self._eval_count(
                    art_def.generation_hints.count, len_people, days
                )
                log.info(f"    Generating {art_def.name} (count={count})...")

                prev_json = json.dumps(all_raw, default=str)

                new_raw = self._generate(
                    phase,
                    art_def,
                    count,
                    prev_json,
                    retries=input_data.options.generation_retries,
                )

                if new_raw:
                    log.info(f"    -> {len(new_raw)} {art_def.name}(s) generated")
                    for art in new_raw:
                        art.setdefault("created_at", phase.start.isoformat())
                        art["type"] = art_def.name
                    all_raw.extend(new_raw)
                else:
                    log.warning(f"    -> No {art_def.name}(s) generated")

        # ── 3. Global post-processing ────────────────────────────────────
        log.info(f"  Post-processing {len(all_raw)} total artifacts...")
        pp = PostProcessor(input_data)
        all_raw = pp.assign_uuids(all_raw)
        all_raw, ref_warnings = pp.resolve_references(all_raw)
        for w in ref_warnings:
            log.warning(f"  Reference warning: {w}")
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
            artifacts_json = json.dumps(
                [a.model_dump(mode="json") for a in all_artifacts], default=str
            )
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

    @staticmethod
    def _eval_count(count_expr: str, len_people: int, days: int) -> int:
        """Evaluate a count expression safely."""
        try:
            return eval(
                count_expr,
                {"__builtins__": {}},
                {"len_people": len_people, "days": days},
            )
        except Exception:
            return 1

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
        art_def: ArtifactDefinition,  # noqa: F821
        count: int,
        previous_artifacts: str,
        retries: int = 2,
    ) -> list[dict]:
        """Call the generator LM and return raw artifact dicts.

        Retries up to *retries* times if the LM response cannot be parsed.
        """
        hints = {
            "count": str(count),
            "ordering": art_def.generation_hints.ordering,
        }

        for attempt in range(retries + 1):
            result = None
            try:
                kwargs = dict(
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

                if attempt > 0:
                    kwargs["config"] = json.dumps({"rollout_id": str(attempt)})
                    log.warning(f"    Retry {attempt}/{retries} for {art_def.name}...")

                result = self.generator(**kwargs)
                raw = result.new_artifacts

                parsed = _parse_artifact_list(raw)
                if parsed is not None:
                    for item in parsed:
                        item["type"] = art_def.name
                    return parsed

                if attempt < retries:
                    raw_preview = (
                        str(raw)[:300] if isinstance(raw, str) else str(raw)[:300]
                    )
                    log.warning(
                        (
                            f"    Parse failed for {art_def.name}, "
                            f"attempt {attempt + 1}/{retries + 1}"
                        )
                    )
                    log.warning(f"    Raw preview: {raw_preview}")
                else:
                    log.warning(f"    All retries exhausted for {art_def.name}")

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
