FROM node:22-bookworm-slim

ARG USER_UID=1000
ARG USER_GID=1000

# Install system tools available to the agent
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        direnv \
        fd-find \
        git \
        ripgrep \
    && rm -rf /var/lib/apt/lists/* \
    && ln -s "$(which fdfind)" /usr/local/bin/fd

# Install uv (Python package manager + version management)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Install the Python version declared in .python-version into a shared, world-readable
# location and create stable symlinks so `python` / `python3` always resolve correctly.
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python
COPY .python-version /tmp/.python-version
RUN PY_VERSION=$(cat /tmp/.python-version) \
    && PY_MINOR=$(echo "$PY_VERSION" | cut -d. -f1-2) \
    && uv python install "$PY_VERSION" \
    && ln -sf "$(uv python find "$PY_VERSION")" "/usr/local/bin/python${PY_MINOR}" \
    && ln -sf "/usr/local/bin/python${PY_MINOR}" /usr/local/bin/python3 \
    && ln -sf /usr/local/bin/python3 /usr/local/bin/python \
    && chmod -R a+rX /opt/uv-python

# Create a non-root user/group when UID/GID != 0 (skip if already exists in base image)
RUN if [ "$USER_GID" != "0" ] && ! getent group "$USER_GID" > /dev/null 2>&1; then \
        groupadd -g "$USER_GID" piuser; \
    fi && \
    if [ "$USER_UID" != "0" ] && ! getent passwd "$USER_UID" > /dev/null 2>&1; then \
        useradd -m -u "$USER_UID" -g "$USER_GID" -s /bin/bash piuser; \
    fi

# Copy and register the entrypoint
COPY .pi/container/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

# Redirect all pi config (global settings, auth, sessions) into the mounted workspace
# so nothing is lost when the container is removed.
#   ~/.pi/agent  →  /workspace/.pi/agent   (via PI_CODING_AGENT_DIR)
#   .pi/         →  /workspace/.pi/        (pi's default project-local lookup from cwd)
ENV PI_CODING_AGENT_DIR=/workspace/.pi/agent

# Use a container-specific venv so the host's pyenv-backed .venv is never touched.
ENV UV_PROJECT_ENVIRONMENT=/workspace/.venv-docker

WORKDIR /workspace

USER ${USER_UID}:${USER_GID}

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]

# Default command – resolved against the mounted node_modules at runtime
CMD ["bash"]
