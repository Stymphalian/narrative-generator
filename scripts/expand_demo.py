#!/usr/bin/env python3
"""Quick CLI test script for ExpandNarrative.

Usage:
    uv run python scripts/expand_demo.py examples/fantasy_quest.json
    uv run python scripts/expand_demo.py examples/startup_sprint.json

Requires DEEPSEEK_API_KEY (or the appropriate env var for your model).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import dspy

from narrative_generator.expand_narrative import expand_from_input
from narrative_generator.generator import validate_input


def main() -> None:
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <input.json>", file=sys.stderr)
        sys.exit(1)

    input_path = Path(sys.argv[1])
    if not input_path.exists():
        print(f"Error: file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    # Load and validate input
    print(f"Loading input from {input_path}...")
    schema = validate_input(input_path)

    print(f"  People: {', '.join(p.name for p in schema.people)}")
    print(f"  Timeframe: {schema.timeframe.start} → {schema.timeframe.end}")
    print(f"  Narrative summary: {schema.narrative[:100]}...")
    print()

    # Configure LM
    api_key = os.environ.get("DEEPSEEK_API_KEY", "sk-placeholder")
    api_base = os.environ.get("API_BASE", None)
    lm_args: dict = {
        "model": schema.options.model,
        "api_key": api_key,
        "temperature": schema.options.temperature,
        "seed": schema.options.seed,
    }
    if api_base is not None:
        lm_args["api_base"] = api_base
    if schema.options.max_tokens is not None:
        lm_args["max_tokens"] = schema.options.max_tokens

    lm = dspy.LM(**lm_args)
    dspy.configure(lm=lm)

    # Expand
    print("Expanding narrative...")
    print("=" * 60)
    result = expand_from_input(schema)
    print(result)
    print("=" * 60)

    # Optionally save
    # out_path = input_path.parent / f"{input_path.stem}_expanded.txt"
    # out_path.write_text(result)
    # print(f"\nSaved expanded narrative to {out_path}")


if __name__ == "__main__":
    main()
