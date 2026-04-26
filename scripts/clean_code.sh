#!/usr/bin/env bash
set -e
uv run black .
uv run flake8 .
uv run pyright 
uv run isort .