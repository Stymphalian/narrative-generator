"""Narrative Artifact Generator.

A Python library + CLI that uses DSPy to generate structured artifacts
from narrative descriptions.
"""

from narrative_generator.constraints import (
    CONSTRAINT_CHECKERS,
    ConstraintContext,
    check_constraint,
    register_constraint,
)
from narrative_generator.generator import (
    NarrativeGenerator,
    validate_input,
)
from narrative_generator.orchestrator import NarrativeOrchestrator
from narrative_generator.post_process import PostProcessor
from narrative_generator.schemas import (
    ArtifactDefinition,
    ArtifactInstance,
    ConstraintViolation,
    DecompositionSchema,
    GenerationHints,
    InputSchema,
    Options,
    OutputMeta,
    OutputSchema,
    Person,
    Phase,
    Timeframe,
    ValidationReport,
)
from narrative_generator.signatures import (
    ArtifactGenerator,
    CoherenceValidator,
    NarrativeDecomposer,
)

__all__ = [
    "CONSTRAINT_CHECKERS",
    "ConstraintContext",
    "check_constraint",
    "register_constraint",
    "ArtifactGenerator",
    "CoherenceValidator",
    "NarrativeDecomposer",
    "NarrativeGenerator",
    "NarrativeOrchestrator",
    "validate_input",
    "PostProcessor",
    "ArtifactDefinition",
    "ArtifactInstance",
    "ConstraintViolation",
    "DecompositionSchema",
    "GenerationHints",
    "InputSchema",
    "Options",
    "OutputMeta",
    "OutputSchema",
    "Person",
    "Phase",
    "Timeframe",
    "ValidationReport",
]
