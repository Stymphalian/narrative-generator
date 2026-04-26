"""Pydantic models for input validation, output serialisation, and decomposition."""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

# ── Input Models ────────────────────────────────────────────────────────────


class Person(BaseModel):
    """A person involved in the narrative."""

    name: str = Field(description="Unique identifier for the person")
    title: str = Field(description="Short label, e.g. 'CEO', 'Warrior'")
    description: str = Field(description="Freeform one-liner describing the person")
    relationships: list[str] = Field(
        default_factory=list, description="Freeform relationship strings"
    )


class Timeframe(BaseModel):
    """Start and end datetime for the overall narrative."""

    start: datetime
    end: datetime

    @model_validator(mode="after")
    def _start_before_end(self) -> Timeframe:
        if self.start >= self.end:
            raise ValueError("timeframe.start must be before timeframe.end")
        return self


class GenerationHints(BaseModel):
    """Hints controlling per-person counts and temporal style."""

    count: str = Field(
        default="len_people",
        deprecated=True,
        description="(Deprecated — use artifact_counts instead)",
    )
    artifact_counts: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Per-person generation counts for this artifact type, "
            "e.g. {\"Alice\": 3, \"Bob\": 2}"
        ),
    )
    ordering: Literal["sequential", "interleaved", "random"] = Field(
        default="interleaved",
        description="How artifacts are ordered across people",
    )


class ArtifactDefinition(BaseModel):
    """Definition of one artifact type to generate."""

    name: str = Field(description="PascalCase identifier, e.g. Ticket, Goal, Meeting")
    fields: dict[str, str] = Field(description="Map of field name → type token")
    constraints: dict[str, str] = Field(
        default_factory=dict,
        description="Map of field name → constraint name",
    )
    generation_hints: GenerationHints = Field(
        default_factory=GenerationHints,
        description="Generation hints for quantity and style",
    )


class Options(BaseModel):
    """Configuration options for the generation process."""

    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Temperature (0.0 = deterministic, 1.0 = most creative)",
    )
    seed: int | None = Field(default=None, description="Random seed (null = random)")
    model: str = Field(
        default="openai/deepseek-v4-flash",
        description="DSPy LM model string",
    )
    max_tokens: int | None = Field(
        default=None,
        ge=256,
        le=131072,
        description="Maximum tokens per LM response (None = model maximum/unlimited)",
    )
    output: Path = Field(
        default=Path("./output.json"), description="Path for output JSON"
    )
    skip_validation: bool = Field(
        default=False,
        description="Skip the CoherenceValidator pass",
    )
    generation_retries: int = Field(
        default=2,
        ge=0,
        le=10,
        description=(
            "Number of times to retry artifact generation "
            "if JSON parsing fails (0 = no retries)"
        ),
    )


class InputSchema(BaseModel):
    """Top-level input model for the narrative generator."""

    people: list[Person] = Field(
        min_length=1, description="People involved in the narrative"
    )
    timeframe: Timeframe
    narrative: str = Field(min_length=1, description="Freeform prose narrative")
    decomposition: dict | None = Field(
        default=None,
        description="Pre-computed decomposition (null → run decomposer)",
    )
    artifacts: list[ArtifactDefinition] = Field(
        min_length=1,
        description="Artifact type definitions to generate",
    )
    options: Options = Field(
        default_factory=Options,
        description="Generation options",
    )


# ── Decomposition Models ────────────────────────────────────────────────────


class Phase(BaseModel):
    """A single phase in the decomposed narrative.

    In addition to temporal bounds, each phase carries an ``artifact_counts``
    mapping — ``{person_name: {artifact_type_name: count}}`` — that the
    decomposer LLM decides based on the narrative and artifact definitions.
    These per-person, per-type counts drive artifact generation.
    """

    label: str = Field(
        description="Short human-readable label, e.g. 'Week 1 — Research'"
    )
    start: datetime = Field(description="Phase start datetime (ISO-8601)")
    end: datetime = Field(description="Phase end datetime (ISO-8601)")
    description: str = Field(
        description="Freeform prose describing what happens in this phase"
    )
    people_involved: list[str] = Field(
        description="Names of people active in this phase"
    )
    artifact_counts: dict[str, dict[str, int]] = Field(
        default_factory=dict,
        description=(
            "Per-person, per-artifact-type generation counts. "
            "Format: {person_name: {artifact_type_name: count}}"
        ),
    )


class DecompositionSchema(BaseModel):
    """Breakdown of the narrative into chronological phases."""

    phases: list[Phase] = Field(min_length=1)


# ── Output Models ────────────────────────────────────────────────────────────


class GeneratedArtifact(BaseModel):
    """A raw generated artifact before UUID assignment and post-processing.

    This is the intermediate representation produced by the ArtifactGenerator
    LM signature.  The :attr:`type` is filled in by the orchestrator after
    generation; the :attr:`id` (UUID) is assigned later by the PostProcessor.
    """

    type: str = Field(
        default="",
        description="Artifact type name, filled by orchestrator",
    )
    artifact_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier, filled by orchestrator after generation",
    )
    created_at: str = Field(description="ISO-8601 datetime string")
    fields: dict[str, Any] = Field(default_factory=dict)
    references: list[str] = Field(
        default_factory=list,
        description="List of previous artifact IDs referenced by this artifact",
    )


class ConstraintViolation(BaseModel):
    """A single constraint violation found during post-processing."""

    artifact_id: str
    field: str
    constraint: str
    value: Any
    severity: str


class ArtifactInstance(BaseModel):
    """A single generated artifact."""

    type: str
    id: UUID
    created_at: datetime
    fields: dict[str, Any]
    references: list[str] = Field(default_factory=list)


class ValidationReport(BaseModel):
    """Report on validation of generated artifacts."""

    passed: bool
    constraint_violations: list[ConstraintViolation] = Field(default_factory=list)
    coherence_changes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class OutputMeta(BaseModel):
    """Metadata about the generation run."""

    generated_at: datetime
    model: str
    temperature: float
    seed: int | None
    phases: list[Phase]


class OutputSchema(BaseModel):
    """Top-level output model for the narrative generator."""

    meta: OutputMeta
    artifacts: list[ArtifactInstance]
    validation: ValidationReport

    def save(self, path: str | Path) -> None:
        """Serialize this output to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write(self.model_dump_json(indent=2))
