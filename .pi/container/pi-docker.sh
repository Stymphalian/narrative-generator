#!/usr/bin/env bash
# Build (once) and run pi inside Docker with direnv support.
# Usage:
#   ./pi-docker.sh              – launch pi interactively
#   ./pi-docker.sh <pi args>    – pass arguments straight through to pi
#       e.g.  ./pi-docker.sh --provider anthropic "explain this code"

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Project root is two levels up from .pi/container/
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
IMAGE_NAME="pi-agent"
CONTAINER_NAME="pi-agent"

# Build the image if it doesn't exist yet (or pass --build to force a rebuild).
# Build context is the project root so COPY instructions resolve against it.
if [[ "$1" == "--build" ]]; then
    shift
    docker build -f "${SCRIPT_DIR}/Dockerfile" -t "${IMAGE_NAME}" "${PROJECT_ROOT}"
elif ! docker image inspect "${IMAGE_NAME}" &>/dev/null; then
    echo "Image '${IMAGE_NAME}' not found – building now…"
    docker build -f "${SCRIPT_DIR}/Dockerfile" -t "${IMAGE_NAME}" "${PROJECT_ROOT}"
fi

# Ensure .pi/agent exists so pi can write settings and sessions immediately.
# (PI_CODING_AGENT_DIR=/workspace/.pi/agent is baked into the image.)
mkdir -p "${PROJECT_ROOT}/.pi/agent"

# Remove any stale container with the same name so we can start fresh.
docker rm -f "${CONTAINER_NAME}" 2>/dev/null || true

# -it  : interactive TUI
# --name : fixed container name for easy re-attachment
# -v   : mount the project directory as /workspace (settings, sessions, code all persist)
# -w   : set working directory inside the container
exec docker run --name "${CONTAINER_NAME}" -it \
    -v "${PROJECT_ROOT}:/workspace" \
    -w /workspace \
    "${IMAGE_NAME}" \
    npx --prefix .pi pi -c "$@"
