#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONTAINER_IMAGE="${AUTOROLE_HARDWARE_DOCKER_IMAGE:-nvidia/cuda:13.2.1-base-ubuntu24.04}"
HOST_UID="$(id -u)"
HOST_GID="$(id -g)"

DOCKER_ARGS=(
  run --rm --privileged
  --user "${HOST_UID}:${HOST_GID}"
  --group-add 0
)
while IFS= read -r device_gid; do
  if [[ -n "${device_gid}" && "${device_gid}" != "${HOST_GID}" && "${device_gid}" != "0" ]]; then
    DOCKER_ARGS+=(--group-add "${device_gid}")
  fi
done < <(find /dev -maxdepth 1 -type c -name 'ttyACM*' -printf '%G\n' | sort -nu)

exec docker "${DOCKER_ARGS[@]}" \
  -v /dev:/dev \
  -v "${PROJECT_ROOT}:${PROJECT_ROOT}" \
  -v "${HOME}/.local/share/uv/python:${HOME}/.local/share/uv/python:ro" \
  -w "${PROJECT_ROOT}" \
  "${CONTAINER_IMAGE}" \
  "${PROJECT_ROOT}/.venv/bin/python" "$@"
