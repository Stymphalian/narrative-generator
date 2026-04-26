"""Click CLI for the Narrative Artifact Generator.

Configuration (model, temperature, seed, output path, skip_validation, etc.)
is read from the ``options`` block inside the input JSON file. CLI flags can
override those values at runtime.

# How to Invoke
python -m narrative_generator.cli path/to/input.json
"""

from __future__ import annotations

import sys
from pathlib import Path

import click
import structlog

from narrative_generator.generator import NarrativeGenerator, load_decomposition, validate_input


@click.command()
@click.argument("input_file", type=click.Path(exists=False, path_type=Path), required=False)
@click.option("-o", "--output", type=click.Path(path_type=Path), help="Output JSON path (overrides input options.output)")
@click.option("-d", "--decomp", type=click.Path(path_type=Path), help="Save/load decomposition JSON to/from PATH")
@click.option("-m", "--model", help="DSPy model string (overrides input options.model)")
@click.option("-t", "--temperature", type=float, help="Temperature 0.0–1.0 (overrides input options.temperature)")
@click.option("-s", "--seed", type=int, help="Random seed (overrides input options.seed)")
@click.option("--validate-only", is_flag=True, help="Validate input, do not generate")
@click.option("--decompose-only", is_flag=True, help="Only run decomposition, save to --decomp or options.decomposition_output")
@click.option("--from-decomp", type=click.Path(exists=True, path_type=Path),
              help="Skip decomposition, use this decomposition file")
@click.option("--skip-validation", is_flag=True, help="Skip the CoherenceValidator pass")
@click.option("--verbose", is_flag=True, help="Print generation progress")
def main(
    input_file: Path | None,
    output: Path | None,
    decomp: Path | None,
    model: str | None,
    temperature: float | None,
    seed: int | None,
    validate_only: bool,
    decompose_only: bool,
    from_decomp: Path | None,
    skip_validation: bool,
    verbose: bool,
) -> None:
    """Generate narrative artifacts from INPUT_FILE (JSON).

    INPUT_FILE is a JSON file matching the Narrative Generator input schema.
    All configuration is read from the ``options`` block inside the JSON file.
    CLI flags override individual options at runtime.
    """
    # ── Validate mutually exclusive flags ───────────────────────────────
    if validate_only and decompose_only:
        click.echo("Error: --validate-only and --decompose-only cannot be used together.", err=True)
        sys.exit(1)

    # ── Load input ─────────────────────────────────────────────────────
    if input_file is None:
        click.echo("Error: INPUT_FILE is required.", err=True)
        sys.exit(1)

    if not input_file.exists():
        click.echo(f"Error: Input file not found: {input_file}", err=True)
        sys.exit(1)

    try:
        schema = validate_input(input_file)
    except Exception as e:
        click.echo(f"Error validating input: {e}", err=True)
        sys.exit(1)

    # ── Configure structlog ─────────────────────────────────────────────
    structlog.configure(
        processors=[structlog.dev.ConsoleRenderer()],
        wrapper_class=structlog.BoundLogger,
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # ── Apply CLI overrides ────────────────────────────────────────────
    if output is not None:
        schema.options.output = output
    if model is not None:
        schema.options.model = model
    if temperature is not None:
        schema.options.temperature = temperature
    if seed is not None:
        schema.options.seed = seed
    if skip_validation:
        schema.options.skip_validation = True

    if verbose:
        click.echo(
            f"Loaded input: {len(schema.people)} people, "
            f"{len(schema.artifacts)} artifact types"
        )

    # ── Validate only ──────────────────────────────────────────────────
    if validate_only:
        click.echo("Input is valid.")
        sys.exit(0)

    # ── Create generator ───────────────────────────────────────────────
    if verbose:
        click.echo(f"Initializing generator (model={schema.options.model}, temperature={schema.options.temperature})")

    gen = NarrativeGenerator(
        model=schema.options.model,
        temperature=schema.options.temperature,
        seed=schema.options.seed,
    )

    # ── Resolve decomposition ──────────────────────────────────────────
    decomposition = None
    if from_decomp is not None:
        decomposition = load_decomposition(from_decomp)
        if verbose:
            click.echo(f"Loaded decomposition from {from_decomp}")
    elif decomp is not None and decomp.exists():
        decomposition = load_decomposition(decomp)
        if verbose:
            click.echo(f"Loaded existing decomposition from {decomp}")

    # ── Decompose only ─────────────────────────────────────────────────
    if decompose_only:
        output_path = decomp or schema.options.decomposition_output or Path("./decomposition.json")
        decomp_result = gen.decompose(schema)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(decomp_result.model_dump_json(indent=2))
        if verbose:
            click.echo(f"Decomposition saved to {output_path}")
        sys.exit(0)

    # ── Full generation ────────────────────────────────────────────────
    if verbose:
        click.echo("Starting generation...")

    result = gen.generate(schema, decomposition=decomposition)

    if verbose:
        phases = len(result.meta.phases)
        artifacts = len(result.artifacts)
        violations = len(result.validation.constraint_violations)
        click.echo(
            f"Generated {artifacts} artifacts across {phases} phases "
            f"({violations} constraint violations)"
        )
        click.echo(f"Output saved to {schema.options.output}")

    sys.exit(0)


if __name__ == "__main__":
    main()
