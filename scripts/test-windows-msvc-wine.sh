#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
export MSVC_ROOT=${1:-${MSVC_ROOT:?Pass the MSVC directory or set MSVC_ROOT}}
command -v wine >/dev/null || { echo 'wine is required' >&2; exit 1; }
if [[ ! -f "$MSVC_ROOT/bin/x64/cl" || ! -x "$MSVC_ROOT/bin/x64/cl" ]]; then
    echo "Missing executable cl wrapper: $MSVC_ROOT/bin/x64/cl" >&2
    exit 1
fi
export WINEPREFIX=${WINEPREFIX:-"$root/build/wine-prefix-msvc"}
export WINEDEBUG=${WINEDEBUG:--all}
export WINEDLLOVERRIDES=${WINEDLLOVERRIDES:-"mscoree,mshtml="}
export PATH="$MSVC_ROOT/bin/x64:$PATH"
build="$root/build/windows-msvc"
cmake -S "$root" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_SYSTEM_PROCESSOR=AMD64 \
    -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl \
    -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded \
    -DCMAKE_CROSSCOMPILING_EMULATOR="$(command -v wine)"
cmake --build "$build" -j3
# CTest also builds and runs the base-only and full installed consumers.
ctest --test-dir "$build" --output-on-failure
