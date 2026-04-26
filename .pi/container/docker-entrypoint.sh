#!/usr/bin/env bash
set -e

WORKDIR="${WORKDIR:-/workspace}"

# UV_PROJECT_ENVIRONMENT is set in the Dockerfile to /workspace/.venv-docker so uv
# never touches the host's pyenv-backed .venv.
VENV_DIR="${UV_PROJECT_ENVIRONMENT:-${WORKDIR}/.venv-docker}"

# Sync the container-specific venv on every start.
# uv reads .python-version natively — no explicit --python flag needed.
if [ -f "${WORKDIR}/pyproject.toml" ]; then
    echo "Syncing Python virtual environment (${VENV_DIR})…"
    cd "${WORKDIR}"
    uv sync
fi

# Activate the venv so that `python`, `pip`, and installed scripts are on PATH
# when the pi agent runs bash commands inside the container.
if [ -d "${VENV_DIR}" ]; then
    export VIRTUAL_ENV="${VENV_DIR}"
    export PATH="${VIRTUAL_ENV}/bin:${PATH}"
fi

if [ -f "${WORKDIR}/.envrc" ]; then
    # Allow the .envrc so direnv exec will load it (safe inside an ephemeral container)
    direnv allow "${WORKDIR}"
    # Execute the requested command with the .envrc environment applied
    exec direnv exec "${WORKDIR}" "$@"
else
    exec "$@"
fi
