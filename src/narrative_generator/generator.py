"""NarrativeGenerator — public API for narrative artifact generation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import dspy

from narrative_generator.orchestrator import NarrativeOrchestrator
from narrative_generator.schemas import (
    DecompositionSchema,
    InputSchema,
    OutputSchema,
)


class NarrativeGenerator:
    """Main entry point for the narrative artifact generator.

    Args:
        model: DSPy LM model string (default ``"openai/deepseek-v4-flash"``).
        temperature: Sampling temperature (0.0–1.0, default 0.7).
        seed: Random seed for deterministic output (default ``None``).
        max_tokens: Maximum tokens per LM response (default 16384).
    """

    def __init__(
        self,
        model: str = "openai/deepseek-v4-flash",
        temperature: float = 0.7,
        seed: int | None = None,
        max_tokens: int = 16384,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.seed = seed

        # Configure the DSPy LM
        api_key = os.environ.get("DEEPSEEK_API_KEY", "sk-placeholder")
        lm = dspy.LM(
            model=model,
            api_key=api_key,
            api_base="https://api.deepseek.com",
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )
        dspy.configure(lm=lm)

        self.orchestrator = NarrativeOrchestrator()

    # ── Public API ─────────────────────────────────────────────────────

    def generate(
        self,
        input_data: dict | InputSchema,
        decomposition: DecompositionSchema | dict | None = None,
        output_path: str | Path | None = None,
    ) -> OutputSchema:
        """Run the full pipeline: decompose → generate → validate.

        Args:
            input_data: Raw dict or ``InputSchema`` instance.
            decomposition: Optional pre-computed decomposition.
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

        # Resolve decomposition
        decomp: DecompositionSchema | dict | None = decomposition
        if isinstance(decomposition, dict):
            decomp = DecompositionSchema.model_validate(decomposition)

        result = self.orchestrator.forward(schema, decomposition=decomp)

        # Save output
        output_file = schema.options.output
        result.save(output_file)

        return result

    def decompose(
        self,
        input_data: dict | InputSchema,
    ) -> DecompositionSchema:
        """Run only the decomposition stage.

        Args:
            input_data: Raw dict or ``InputSchema`` instance.

        Returns:
            A ``DecompositionSchema`` instance.
        """
        if isinstance(input_data, dict):
            schema = InputSchema.model_validate(input_data)
        else:
            schema = input_data

        result = self.orchestrator.forward(schema, decompose_only=True)
        return DecompositionSchema(phases=result.meta.phases)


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


def load_decomposition(path: str | Path) -> DecompositionSchema:
    """Load and validate a decomposition JSON file.

    Args:
        path: Path to a JSON decomposition file.

    Returns:
        A ``DecompositionSchema`` instance.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValidationError: If the decomposition fails schema validation.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Decomposition file not found: {path}")
    with open(path) as f:
        data = json.load(f)
    return DecompositionSchema.model_validate(data)
