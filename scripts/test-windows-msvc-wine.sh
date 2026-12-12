#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
export MSVC_ROOT=${1:-${MSVC_ROOT:-/mnt/slow/opt/msvc4}}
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
ctest --test-dir "$build" --output-on-failure

cmake --install "$build" --prefix "$build/prefix"
cmake -S "$root/tests/standalone_math" -B "$build/consumer" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_SYSTEM_PROCESSOR=AMD64 \
    -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl \
    -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded \
    -DCMAKE_CROSSCOMPILING_EMULATOR="$(command -v wine)" \
    -DCMAKE_PREFIX_PATH="$build/prefix"
cmake --build "$build/consumer" -j3
ctest --test-dir "$build/consumer" --output-on-failure
