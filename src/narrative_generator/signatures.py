"""DSPy Signatures for narrative decomposition, generation, and validation."""

import dspy


class NarrativeDecomposer(dspy.Signature):
    """Break a narrative into chronological phases. Each phase spans a time window
    within the overall timeframe. Assign people to phases based on
    their roles/relationships and the narrative content.
    """

    narrative: str = dspy.InputField(desc="Full prose narrative from the Author")
    timeframe_start: str = dspy.InputField(desc="Overall start datetime (ISO-8601)")
    timeframe_end: str = dspy.InputField(desc="Overall end datetime (ISO-8601)")
    people: str = dspy.InputField(
        desc="JSON list of people with name, title, description, relationships"
    )
    artifact_definitions: str = dspy.InputField(
        desc="JSON list of artifact definitions (name, fields, hints)"
    )

    decomposition: str = dspy.OutputField(
        desc="JSON object with a 'phases' array. "
        "Each phase: label, start, end, description, people_involved"
    )


class ArtifactGenerator(dspy.Signature):
    """Generate realistic artifact instances for one phase of a narrative.
    Each artifact must conform to the field schema. Use the phase description,
    people involved, and previously generated artifacts as context."""

    phase_label: str = dspy.InputField()
    phase_description: str = dspy.InputField()
    phase_start: str = dspy.InputField()
    phase_end: str = dspy.InputField()
    people_involved: str = dspy.InputField(
        desc="JSON array of people active in this phase"
    )
    artifact_name: str = dspy.InputField(
        desc="Name of artifact type to generate (e.g. 'Ticket')"
    )
    field_schema: str = dspy.InputField(
        desc="JSON schema of fields for this artifact type"
    )
    generation_hints: str = dspy.InputField(desc="JSON: count, ordering")
    previous_artifacts: str = dspy.InputField(
        desc="JSON array of already‑generated artifacts (for cross‑referencing)"
    )

    new_artifacts: str = dspy.OutputField(
        desc="JSON array of new artifact instances. "
        "Each has: created_at (ISO-8601), fields (object), "
        "references (list of artifact titles/names for cross-referencing)"
    )


class ExpandNarrativeSignature(dspy.Signature):
    """Expand a short narrative summary into a rich, detailed prose account.
    Describe events/plot-points chronologically through the full timeframe,
    including what each person does and how people interact during each event.
    Where appropriate, note parallel storylines that happen simultaneously."""

    people: str = dspy.InputField(
        desc="JSON list of people with name, title, description, relationships"
    )
    timeframe_start: str = dspy.InputField(
        desc="Overall start datetime (ISO-8601)"
    )
    timeframe_end: str = dspy.InputField(
        desc="Overall end datetime (ISO-8601)"
    )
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
    people_json: str = dspy.InputField()
    artifacts_json: str = dspy.InputField(
        desc="Full JSON array of all generated artifacts"
    )
    constraint_warnings: str = dspy.InputField(
        desc="Structural constraint violations found by post‑processor"
    )

    corrected_artifacts: str = dspy.OutputField(
        desc="JSON array of artifacts with inconsistencies resolved"
    )
    validation_summary: str = dspy.OutputField(
        desc="Summary of changes made and remaining warnings"
    )
