# Narrative Artifact Generator

A Python library + CLI that uses **DSPy** to generate structured artifacts from narrative descriptions.

## CLI

```bash
uv run python -m narrative_generator.cli examples/fantasy_quest.json
uv run python -m narrative_generator.cli examples/startup_sprint.json
```

## Testing Commands

```bash
# Run all unit tests
uv run pytest src

# Run integration tests (requires DEEPSEEK_API_KEY)
uv run pytest src -m integration -v

# Run a specific integration test class
uv run pytest src -m integration -k "TestStartupSprintFullPipeline" -v

# Run a single test by node ID
uv run pytest src/narrative_generator/integration_test.py::TestStartupSprintFullPipeline::test_output_schema_valid -v
```

## Setup

```bash
uv sync                           # install dependencies
cp .envrc .envrc.local            # add DEEPSEEK_API_KEY to .envrc.local
```

## Usage

```bash
uv run python main.py             # run the generator
uv run black .                    # format
uv run flake8 .                   # lint
uv run pyright .                  # type check
```

## Pi coding agent

```bash
# launch pi in Docker (alias: jpi)
.pi/container/pi-docker.sh

# pass args through (e.g. --provider openai ...)
.pi/container/pi-docker.sh <args>

# Open a new bash session
docker exec -it pi-agent /usr/local/bin/docker-entrypoint.sh bash

# Run the pi coding agent
npx --prefix .pi pi         
```
