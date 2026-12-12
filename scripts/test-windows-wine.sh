#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
export XWIN_ROOT=${1:-${XWIN_ROOT:?Pass the xwin SDK directory or set XWIN_ROOT}}
export WINEPREFIX=${WINEPREFIX:-"$root/build/wine-prefix"}
export WINEDEBUG=${WINEDEBUG:--all}
export WINEDLLOVERRIDES=${WINEDLLOVERRIDES:-"mscoree,mshtml="}
build="$root/build/windows"
cmake -S "$root" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="$root/cmake/xwin-clang-cl.cmake" \
    -DCMAKE_CROSSCOMPILING_EMULATOR="$(command -v wine)" -DXWIN_ROOT="$XWIN_ROOT"
cmake --build "$build" -j3
ctest --test-dir "$build" --output-on-failure

cmake --install "$build" --prefix "$build/prefix"
cmake -S "$root/tests/standalone_math" -B "$build/consumer" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE="$root/cmake/xwin-clang-cl.cmake" \
    -DCMAKE_CROSSCOMPILING_EMULATOR="$(command -v wine)" -DXWIN_ROOT="$XWIN_ROOT" \
    -DCMAKE_PREFIX_PATH="$build/prefix"
cmake --build "$build/consumer" -j3
ctest --test-dir "$build/consumer" --output-on-failure
