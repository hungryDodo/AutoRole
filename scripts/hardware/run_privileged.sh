#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONTAINER_IMAGE="${AUTOROLE_HARDWARE_DOCKER_IMAGE:-nvidia/cuda:13.2.1-base-ubuntu24.04}"

exec docker run --rm --privileged \
  -v /dev:/dev \
  -v "${PROJECT_ROOT}:${PROJECT_ROOT}" \
  -v "${HOME}/.local/share/uv/python:${HOME}/.local/share/uv/python:ro" \
  -w "${PROJECT_ROOT}" \
  "${CONTAINER_IMAGE}" \
  "${PROJECT_ROOT}/.venv/bin/python" "$@"
