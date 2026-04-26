# AGENTS.md

## Project Overview

**Narrative Artifact Generator** — a DSPy-based Python library + CLI that generates structured artifacts (Tickets, Goals, Meetings, Events, Quests, etc.) from prose narrative descriptions using an LLM.

## Architecture

Pipeline: **Input → Decompose → Generate → Post-Process → Validate → Output**

```
specs/narrative-generator.md          ← product spec
tasks/implementation-plan.md          ← phased TDD plan (all phases done)
examples/*.json                       ← example inputs (startup_sprint, fantasy_quest)

src/narrative_generator/
├── schemas.py          ← Pydantic models: InputSchema, OutputSchema, DecompositionSchema, etc.
├── constraints.py      ← Named constraint checker registry (must_be_person, within_timeframe, uuid, …)
├── signatures.py        ← DSPy Signatures: NarrativeDecomposer, ArtifactGenerator, CoherenceValidator
├── orchestrator.py      ← DSPy Module that wires the full pipeline (per-phase × per-artifact-type generation)
├── generator.py         ← Public API: NarrativeGenerator class + validate_input / load_decomposition helpers
├── post_process.py      ← PostProcessor: UUID assignment, cross-reference resolution, constraint validation
├── cli.py               ← Click CLI (narrative-gen command)
├── fixtures/            ← Test fixture JSON files (valid/invalid inputs, decomposition)
├── conftest.py          ← Shared pytest config + integration marker definition

src/narrative_generator/*_test.py     ← Co-located unit tests (one per module)
src/narrative_generator/integration_test.py  ← Integration tests (real LLM, requires DEEPSEEK_API_KEY)
```

**Key dependency**: [`DSPy`](https://dspy.ai) orchestrates LLM calls via `ChainOfThought` on typed signatures; the default model is `openai/deepseek-v4-flash`.

## Tests

Tests are co-located (`foo.py` ↔ `foo_test.py`) and were written TDD-style. 
Integration tests use the `@pytest.mark.integration` marker and are **skipped by default**.

```bash
uv run pytest src                          # all unit tests (skips integration)
uv run pytest src -m integration -v        # integration tests (needs DEEPSEEK_API_KEY)
uv run pytest src -m integration -k "TestName" -v  # single integration test class
uv run pytest src/narrative_generator/schemas_test.py -v  # single test file
```

## Useful Commands

```bash
uv sync                                   # install deps
uv run python -m narrative_generator.cli <input.json>   # run generator
uv run python -m narrative_generator.cli <input.json> --decompose-only  # decompose only
uv run python -m narrative_generator.cli <input.json> --from-decomp decomp.json  # skip decomposition
uv run black .                            # format
uv run flake8 .                           # lint
uv run pyright .                          # type-check
```

## Environment

Requires `DEEPSEEK_API_KEY` in `.envrc.local` (or `.envrc`). Python ≥3.12.3.
