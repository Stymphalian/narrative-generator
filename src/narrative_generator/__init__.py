"""Narrative Artifact Generator — a Python library + CLI for generating structured artifacts from narrative descriptions."""

from narrative_generator.constraints import ConstraintContext, check_constraint, register_constraint, CONSTRAINT_CHECKERS
from narrative_generator.post_process import PostProcessor
from narrative_generator.orchestrator import NarrativeOrchestrator
from narrative_generator.signatures import (
    ArtifactGenerator,
    CoherenceValidator,
    NarrativeDecomposer,
)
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

__all__ = [
    "CONSTRAINT_CHECKERS",
    "ConstraintContext",
    "check_constraint",
    "register_constraint",
    "ArtifactGenerator",
    "CoherenceValidator",
    "NarrativeDecomposer",
    "NarrativeOrchestrator",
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
