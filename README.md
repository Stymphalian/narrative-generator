# Narrative Artifact Generator

A Python library + CLI tool that uses **DSPy** to recursively generate structured, realistic
**artifacts** (work items, goals, meetings, quests, events, etc.) from a high-level narrative description.

## Features

- **Two-stage pipeline:** Decompose a prose narrative into time-bound phases, then generate artifacts per phase.
- **Deterministic mode:** `temperature=0.0` + `seed=<int>` for fully reproducible output.
- **Constraint validation:** Post-generation checks for person references, date bounds, UUIDs, etc.
- **Decomposition round-trip:** Save, edit, and re-load decomposition JSON — skip LLM costs on re-runs.
- **CLI + Python API:** Use it from the command line or import as a library.

## Installation

```bash
pip install narrative-generator
```

Requires Python 3.12+. Set your DeepSeek API key:

```bash
export DEEPSEEK_API_KEY="sk-..."
```

## Quick Start

### CLI

```bash
# Validate input
narrative-gen examples/startup_sprint.json --validate-only

# Generate with progress output
narrative-gen examples/startup_sprint.json -o output.json --verbose

# Decompose only
narrative-gen examples/startup_sprint.json --decompose-only -d phases.json

# Generate from pre-computed decomposition
narrative-gen examples/startup_sprint.json --from-decomp phases.json -o output.json

# Override model and temperature
narrative-gen examples/fantasy_quest.json -m openai/deepseek-chat -t 0.5 -o output.json
```

### Python

```python
from narrative_generator import NarrativeGenerator

gen = NarrativeGenerator(model="openai/deepseek-v4-flash", temperature=0.0, seed=42)
output = gen.generate("input.json", output_path="output.json")

print(f"Generated {len(output.artifacts)} artifacts across {len(output.meta.phases)} phases")
```

## CLI Reference

```
Usage: narrative-gen [OPTIONS] [INPUT_FILE]

Options:
  -o, --output PATH        Output JSON path (overrides input options.output)
  -d, --decomp PATH        Save/load decomposition JSON to/from PATH
  -m, --model TEXT         DSPy model string (overrides input options.model)
  -t, --temperature FLOAT  Temperature 0.0–1.0 (overrides input options.temperature)
  -s, --seed INTEGER       Random seed (overrides input options.seed)
  --validate-only          Validate input, do not generate
  --decompose-only         Only run decomposition, save to --decomp or
                           options.decomposition_output
  --from-decomp PATH       Skip decomposition, use this decomposition file
  --skip-validation        Skip the CoherenceValidator pass
  --verbose                Print generation progress
  --help                   Show this message and exit.
```

## Python API Reference

| Export | Purpose |
|--------|---------|
| `NarrativeGenerator` | Main entry point |
| `InputSchema` | Pydantic model for input validation |
| `OutputSchema` | Pydantic model for output serialisation |
| `DecompositionSchema` | Pydantic model for the decomposition intermediate JSON |
| `validate_input(path)` | Standalone input file validator |
| `load_decomposition(path)` | Load and validate a decomposition JSON file |

## Testing

```bash
# Run all unit tests (fast, no API calls)
pytest src

# Run integration tests (requires DEEPSEEK_API_KEY + explicit opt-in)
pytest src -m integration -v

# Run a specific integration test
pytest src -m integration -k "TestStartupSprintFullPipeline" -v
```

Integration tests are marked with `@pytest.mark.integration` and are skipped by default.
Run them explicitly with `pytest -m integration`.

## Project Structure

```
src/narrative_generator/
├── __init__.py          # Public API exports
├── cli.py               # Click CLI
├── generator.py         # NarrativeGenerator class
├── schemas.py           # Pydantic models
├── signatures.py        # DSPy Signatures
├── orchestrator.py      # DSPy Module
├── constraints.py       # Named constraint checkers
├── post_process.py      # UUIDs, references, constraint runner
├── fixtures/            # Test fixtures
├── integration_test.py  # Real LLM integration tests
├── ..._test.py          # Unit tests (co-located)
docs/
├── usage.md             # Detailed usage guide
examples/
├── startup_sprint.json  # Work-domain example
├── fantasy_quest.json   # Fantasy-domain example
```

## How it Works

1. **Decompose:** The narrative is split into time-bound phases by an LLM call.
2. **Generate:** For each phase × artifact type, the LLM generates instances with field values driven by the narrative context.
3. **Post-process:** UUIDs are assigned, cross-references resolved, constraints validated.
4. **Validate (optional):** A coherence pass checks for consistency and fixes issues.

## Determinism

| temperature | seed | Behaviour |
|-------------|------|-----------|
| `0.0` | `<int>` | Fully deterministic |
| `0.0` | `null` | Deterministic sampling, random seed |
| `>0.0` | `<int>` | Reproducible but stochastic |
| `>0.0` | `null` | Fully random (default) |
