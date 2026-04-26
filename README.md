# Narrative Artifact Generator

A Python library + CLI that uses **DSPy** to generate structured artifacts from narrative descriptions.

## Setup

```bash
pip install narrative-generator
export DEEPSEEK_API_KEY="sk-..."
```

## CLI

```bash
# Validate input
narrative-gen input.json --validate-only
# Run full pipeline
narrative-gen input.json
# Decompose only (save phases to edit first)
narrative-gen input.json --decompose-only
# Generate from pre-computed decomposition
narrative-gen input.json --from-decomp phases.json
```

## Python API

```python
from narrative_generator import NarrativeGenerator

gen = NarrativeGenerator(model="openai/deepseek-v4-flash", temperature=0.0, seed=42)
output = gen.generate("input.json")
```

## Testing

```bash
pytest src                           # unit tests
pytest -m integration                # integration tests (requires DEEPSEEK_API_KEY)
```

See `docs/usage.md` for detailed walkthroughs of the example inputs.
