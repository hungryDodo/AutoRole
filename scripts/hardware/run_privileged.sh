#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONTAINER_IMAGE="${AUTOROLE_HARDWARE_DOCKER_IMAGE:-nvidia/cuda:13.2.1-base-ubuntu24.04}"
HOST_UID="$(id -u)"
HOST_GID="$(id -g)"
OPENOCD_ROOT="${HOME}/.cache/autorole/openocd"
HARDWARE_TMP_REQUESTED="${AUTOROLE_HARDWARE_TMP_ROOT:-/tmp/autorole_board_farm}"
mkdir -p "${HARDWARE_TMP_REQUESTED}"
HARDWARE_TMP_ROOT="$(readlink -f "${HARDWARE_TMP_REQUESTED}")"
case "${HARDWARE_TMP_ROOT}" in
  /tmp/autorole_*) ;;
  *)
    echo "error: hardware tmp root must resolve below /tmp/autorole_*" >&2
    exit 2
    ;;
esac

DOCKER_ARGS=(
  run --rm --privileged
  --user "${HOST_UID}:${HOST_GID}"
  --group-add 0
  -e "HOME=${HOME}"
)
while IFS= read -r device_gid; do
  if [[ -n "${device_gid}" && "${device_gid}" != "${HOST_GID}" && "${device_gid}" != "0" ]]; then
    DOCKER_ARGS+=(--group-add "${device_gid}")
  fi
done < <(find /dev -maxdepth 1 -type c -name 'ttyACM*' -printf '%G\n' | sort -nu)

if [[ -d "${OPENOCD_ROOT}" ]]; then
  DOCKER_ARGS+=(-v "${OPENOCD_ROOT}:${OPENOCD_ROOT}:ro")
fi
DOCKER_ARGS+=(-v "${HARDWARE_TMP_ROOT}:${HARDWARE_TMP_ROOT}")

exec docker "${DOCKER_ARGS[@]}" \
  -v /dev:/dev \
  -v "${PROJECT_ROOT}:${PROJECT_ROOT}" \
  -v "${HOME}/.local/share/uv/python:${HOME}/.local/share/uv/python:ro" \
  -w "${PROJECT_ROOT}" \
  "${CONTAINER_IMAGE}" \
  "${PROJECT_ROOT}/.venv/bin/python" "$@"
