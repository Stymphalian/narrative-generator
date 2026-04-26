"""DSPy Signatures for narrative decomposition, generation, and validation.

All structured-data fields now use Pydantic model types from
:mod:`narrative_generator.schemas` instead of plain ``str``, so that DSPy's
built-in JSON adapter handles serialisation and deserialisation automatically.
"""

from __future__ import annotations

import dspy

from narrative_generator.schemas import (
    ArtifactDefinition,
    ArtifactInstance,
    ConstraintViolation,
    DecompositionSchema,
    GeneratedArtifact,
    GenerationHints,
    Person,
)


class NarrativeDecomposer(dspy.Signature):
    """Break a narrative into chronological phases. Each phase spans a time window
    within the overall timeframe. Assign people to phases based on
    their roles/relationships and the narrative content.
    """

    narrative: str = dspy.InputField(desc="Full prose narrative from the Author")
    timeframe_start: str = dspy.InputField(desc="Overall start datetime (ISO-8601)")
    timeframe_end: str = dspy.InputField(desc="Overall end datetime (ISO-8601)")
    people: list[Person] = dspy.InputField(desc="People involved in the narrative")
    artifact_definitions: list[ArtifactDefinition] = dspy.InputField(
        desc="Artifact type definitions (name, fields, hints)"
    )

    decomposition: DecompositionSchema = dspy.OutputField(
        desc="Chronological breakdown of the narrative into phases. "
        "Each phase must include an 'artifact_counts' field — "
        "a dict mapping each person's name to a dict of "
        "{artifact_type_name: number_of_instances_to_generate}. "
        "Use the artifact_definitions to determine which types exist. "
        "Distribute counts based on each person's role and activity "
        "in that phase."
    )


class ArtifactGenerator(dspy.Signature):
    """Generate realistic artifact instances for one phase of a narrative.
    Each artifact must conform to the field schema. Use the phase description,
    people involved, and previously generated artifacts as context."""

    phase_label: str = dspy.InputField()
    phase_description: str = dspy.InputField()
    phase_start: str = dspy.InputField()
    phase_end: str = dspy.InputField()
    people_involved: list[str] = dspy.InputField(
        desc="People active in this phase (by name)"
    )
    artifact_name: str = dspy.InputField(
        desc="Name of artifact type to generate (e.g. 'Ticket')"
    )
    field_schema: dict[str, str] = dspy.InputField(
        desc="Map of field name → type token"
    )
    generation_hints: GenerationHints = dspy.InputField(
        desc=(
            "Per-person artifact_counts and temporal ordering. "
            "Generate exactly the requested number of artifacts per person, "
            "distributing them as indicated."
        )
    )
    previous_artifacts: list[GeneratedArtifact] = dspy.InputField(
        desc=(
            "Previously generated artifacts, use these as context for generating "
            "new artifacts. "
            "Each has an 'artifact_id' (UUID) use them when creating cross-references "
            "in the new artifacts, use the 'artifact_id' of the target artifact, "
            "NOT its title or name."
        )
    )

    new_artifacts: list[GeneratedArtifact] = dspy.OutputField(
        desc=(
            "New artifact instances. Each must have: created_at (ISO-8601), "
            "fields (object), and references (list of artifact_id UUIDs that "
            "this artifact relates to). IMPORTANT: the 'references' list must "
            "contain only valid 'artifact_id' UUIDs from previous_artifacts, "
            "never titles or names. The total count of artifacts should match "
            "the sum of artifact_counts."
        )
    )


class ExpandNarrativeSignature(dspy.Signature):
    """Expand a short narrative summary into a rich, detailed prose account.
    Describe events/plot-points chronologically through the full timeframe,
    including what each person does and how people interact during each event.
    Where appropriate, note parallel storylines that happen simultaneously."""

    people: list[Person] = dspy.InputField(desc="People involved in the narrative")
    timeframe_start: str = dspy.InputField(desc="Overall start datetime (ISO-8601)")
    timeframe_end: str = dspy.InputField(desc="Overall end datetime (ISO-8601)")
    narrative: str = dspy.InputField(
        desc="Short prose summary of the narrative to expand"
    )

    expanded_narrative: str = dspy.OutputField(
        desc="Rich expanded prose narrative describing chronological "
        "events/plot-points, each person's actions for every event, "
        "and interactions between people. Include parallel storylines "
        "where they occur simultaneously."
    )


class CoherenceValidator(dspy.Signature):
    """Review all generated artifacts for consistency. Check that references resolve,
    dates are within the timeframe, people assignments are valid, and the overall
    timeline makes sense given the narrative. Fix any issues found."""

    narrative: str = dspy.InputField()
    timeframe_start: str = dspy.InputField()
    timeframe_end: str = dspy.InputField()
    people: list[Person] = dspy.InputField(desc="People involved in the narrative")
    artifacts: list[ArtifactInstance] = dspy.InputField(
        desc="All generated artifacts (fully processed)"
    )
    constraint_violations: list[ConstraintViolation] = dspy.InputField(
        desc="Structural constraint violations found by post‑processor"
    )

    corrected_artifacts: list[ArtifactInstance] = dspy.OutputField(
        desc="Artifacts with inconsistencies resolved"
    )
    validation_summary: str = dspy.OutputField(
        desc="Summary of changes made and remaining warnings"
    )
