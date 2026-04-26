"""NarrativeGenerator — public API for narrative artifact generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import dspy

from narrative_generator.orchestrator import NarrativeOrchestrator
from narrative_generator.schemas import (
    InputSchema,
    OutputSchema,
)


class NarrativeGenerator:
    """Main entry point for the narrative artifact generator.

    Args:
        lm: A fully configured ``dspy.LM`` instance. The caller is
            responsible for setting the model, API key, base URL,
            temperature, seed, and any other LM parameters.
    """

    def __init__(self, lm: dspy.BaseLM) -> None:
        dspy.configure(lm=lm)
        self.orchestrator = NarrativeOrchestrator()

    # ── Public API ─────────────────────────────────────────────────────

    def generate(
        self,
        input_data: dict | InputSchema,
        output_path: str | Path | None = None,
    ) -> OutputSchema:
        """Run the full pipeline: decompose → generate → validate.

        Args:
            input_data: Raw dict or ``InputSchema`` instance.
            output_path: Override the output path from options (optional).

        Returns:
            An ``OutputSchema`` instance.
        """
        if isinstance(input_data, dict):
            schema = InputSchema.model_validate(input_data)
        else:
            schema = input_data

        # Override output path if provided
        if output_path is not None:
            schema.options.output = Path(output_path)

        result = cast(OutputSchema, self.orchestrator(schema))

        # Save output
        output_file = schema.options.output
        result.save(output_file)

        return result


# ── Standalone helpers ──────────────────────────────────────────────────────


def validate_input(path: str | Path) -> InputSchema:
    """Load and validate an input JSON file.

    Args:
        path: Path to a JSON input file.

    Returns:
        An ``InputSchema`` instance.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValidationError: If the input fails schema validation.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    with open(path) as f:
        data = json.load(f)
    return InputSchema.model_validate(data)
