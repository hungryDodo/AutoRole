#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV_BIN="${UV_BIN:-$(command -v uv || true)}"
if [[ -z "${UV_BIN}" ]]; then
  UV_BIN="${HOME}/.local/bin/uv"
fi
if [[ ! -x "${UV_BIN}" ]]; then
  echo "error: uv is not installed" >&2
  exit 2
fi

CACHE_BASE="${AUTOROLE_CACHE_ROOT:-${XDG_CACHE_HOME:-${HOME}/.cache}/autorole}"
ZEPHYR_WORKSPACE="${CACHE_BASE}/zephyrproject-3.7"
ZEPHYR_BASE_PATH="${ZEPHYR_WORKSPACE}/zephyr"
SDK_ROOT="${CACHE_BASE}/zephyr-sdk-0.16.8"
SDK_ARCHIVE="${CACHE_BASE}/sdk-downloads/zephyr-sdk-0.16.8_linux-x86_64_minimal.tar.xz"
OPENOCD_ROOT="${CACHE_BASE}/openocd/xpack-openocd-0.12.0-7"

cd "${PROJECT_ROOT}"
"${UV_BIN}" sync --frozen

mkdir -p "${ZEPHYR_WORKSPACE}" "$(dirname "${SDK_ARCHIVE}")" "$(dirname "${OPENOCD_ROOT}")"
if [[ ! -d "${ZEPHYR_BASE_PATH}/.git" ]]; then
  git clone --depth 1 --branch v3.7.0 https://github.com/zephyrproject-rtos/zephyr "${ZEPHYR_BASE_PATH}"
fi
if [[ ! -d "${ZEPHYR_WORKSPACE}/.west" ]]; then
  (cd "${ZEPHYR_WORKSPACE}" && "${PROJECT_ROOT}/.venv/bin/west" init -l zephyr)
fi
(cd "${ZEPHYR_WORKSPACE}" && "${PROJECT_ROOT}/.venv/bin/west" update -n -o=--depth=1 cmsis cmsis-nn hal_nordic)

if [[ ! -f "${SDK_ARCHIVE}" ]]; then
  curl -fL --retry 3 -o "${SDK_ARCHIVE}" \
    https://github.com/zephyrproject-rtos/sdk-ng/releases/download/v0.16.8/zephyr-sdk-0.16.8_linux-x86_64_minimal.tar.xz
fi
if [[ ! -x "${SDK_ROOT}/setup.sh" ]]; then
  mkdir -p "${SDK_ROOT}"
  tar -xJf "${SDK_ARCHIVE}" -C "${SDK_ROOT}" --strip-components=1
fi
if [[ ! -x "${SDK_ROOT}/arm-zephyr-eabi/bin/arm-zephyr-eabi-gcc" || ! -x "${SDK_ROOT}/sysroots/x86_64-pokysdk-linux/usr/bin/dtc" ]]; then
  (cd "${SDK_ROOT}" && PATH="${PROJECT_ROOT}/.venv/bin:${PATH}" ./setup.sh -t arm-zephyr-eabi -h -c)
fi

if [[ ! -x "${OPENOCD_ROOT}/bin/openocd" ]]; then
  OPENOCD_ARCHIVE="${CACHE_BASE}/openocd/xpack-openocd-0.12.0-7-linux-x64.tar.gz"
  curl -fL --retry 3 -o "${OPENOCD_ARCHIVE}" \
    https://github.com/xpack-dev-tools/openocd-xpack/releases/download/v0.12.0-7/xpack-openocd-0.12.0-7-linux-x64.tar.gz
  tar -xzf "${OPENOCD_ARCHIVE}" -C "$(dirname "${OPENOCD_ROOT}")"
fi

echo "Zephyr toolchain ready. Export these variables before firmware builds:"
echo "export ZEPHYR_BASE=${ZEPHYR_BASE_PATH}"
echo "export ZEPHYR_SDK_INSTALL_DIR=${SDK_ROOT}"
echo "export ZEPHYR_TOOLCHAIN_VARIANT=zephyr"
echo "export AUTOROLE_OPENOCD_ROOT=${OPENOCD_ROOT}"
