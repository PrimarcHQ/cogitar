# Cogitar

[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue)](LICENSE)
[![Release](https://img.shields.io/github/v/release/PrimarcHQ/cogitar)](https://github.com/PrimarcHQ/cogitar/releases)
![C++23](https://img.shields.io/badge/C%2B%2B-23-blue)

![Cogitar: a C++23 maths library with correctly rounded, bit-identical results on every platform](docs/images/cogitar-banner.jpg)

Cogitar is a C++23 math (maths) library with SIMD vectors, matrices and quaternions for games, graphics and simulation. Its sin, cos, tan, asin, acos, atan, atan2 and pow are correctly rounded, and results are bit-identical on Linux, macOS and Windows.

## Why Cogitar

- `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2` and `pow` in f32 and f64, and f32 `exp` and `log`, are correctly rounded. f64 `exp` and `log` are not.
- Results are bit-identical on Linux, macOS and Windows, and across the scalar, NEON, SSE4.2, AVX2 and AVX-512 kernels. The library builds with floating-point contraction and fast-math off, so no result depends on fused multiply-add, and the functions keep no mutable state, so threads cannot change a result.
- The opt-in `hx::math::fast` namespace trades exactness for speed ([f32](docs/fast-f32.md), [f64](docs/fast-f64.md)).

The exact limits are in the [release notes](CHANGELOG.md).

## What's in it

- f32 and f64 vectors, 4×4 and affine 3×4 matrices, quaternions and transforms
- [Packed 3×3 matrices](docs/mat3.md) for linear maps, normal transforms and symmetric eigendecomposition
- [Oriented boxes](docs/obb.md) for overlap, culling and picking
- [Euler angles](docs/euler.md) in all six axis orders
- [Packed integer vectors, grid arithmetic and lane masks](docs/integer-vectors.md)
- Reversed-Z cameras for Vulkan and Metal, and origin rebasing for large worlds
- Geometry: ray and overlap tests, a dynamic AABB tree, 3D convex hulls, triangulation, convex clipping and Voronoi cells
- 2D rotations, transforms, boxes and 2x2 matrices
- Convex hulls that build in caller-provided storage, with no heap allocation
- Batch transforms, skinning and frustum culling
- Transcendentals in scalar and span forms
- SIMD kernels chosen at runtime

```cpp
#include <cogitar/math/vec.hpp>
auto distance = hx::math::length(hx::math::Vec3{3, 4, 0}); // 5
```

## Use from CMake

With an installed package on `CMAKE_PREFIX_PATH`:

```cmake
find_package(cogitar 1.4 CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE cogitar::cogitar)
```

For types, configuration, CPU support and assertion hooks without maths, install
with `cmake --install build --component base` and use:

```cmake
find_package(cogitar CONFIG REQUIRED COMPONENTS base)
target_link_libraries(my_app PRIVATE cogitar::base)
```

Or fetch the source:

```cmake
include(FetchContent)
FetchContent_Declare(cogitar GIT_REPOSITORY https://github.com/PrimarcHQ/cogitar.git
    GIT_TAG v1.4.0)
FetchContent_MakeAvailable(cogitar)
target_link_libraries(my_app PRIVATE cogitar::cogitar)
```

Headers under `detail/` are not public API.

## Build and test

Cogitar needs CMake 3.25 or newer.

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release
```

| Option | Default | Effect |
| --- | --- | --- |
| `COGITAR_BUILD_TESTS` | ON at top level | Build the tests |
| `COGITAR_BUILD_EXAMPLES` | ON at top level | Build the examples |
| `COGITAR_SANITIZE` | OFF | ASan and UBSan on Linux and macOS |
| `COGITAR_SCALAR_ONLY` | OFF | Build without SIMD kernels |
| `COGITAR_X86_LEVEL` | 1 | Lowest x86-64 level assumed, 1 or 3 |
| `COGITAR_SANITIZE_FLOAT_CAST` | OFF | Check float-to-integer casts |

See [docs/build.md](docs/build.md) for details and Windows builds.

CI runs CTest on pull requests and pushes to `development` and `production`.
It forces each SIMD tier supported by the runner. To run the same checks
without local timing reports, configure with `-DCOGITAR_TEST_TIMINGS=OFF`.

## Platforms

| Platform | Compiler |
| --- | --- |
| Linux x64 and arm64 (aarch64) | Clang, GCC |
| macOS x64 and arm64 | Clang, Apple Clang |
| Windows x64 | MSVC and clang-cl (tested under Wine; Git Bash required for tier tests on Windows) |

## Licence

MIT. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for bundled code.
