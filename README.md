# Narrative Generator

LLM-based story generation using [DSPy](https://github.com/stanfordnlp/dspy).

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
.pi/container/pi-docker.sh        # launch pi in Docker (alias: jpi)
.pi/container/pi-docker.sh <args> # pass args through (e.g. --provider openai ...)
```
