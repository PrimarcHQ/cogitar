# Release notes

## Unreleased

### Fixes & hardening

- **Nearly opposite rotations:** `nlerp` now preserves the direction of a nonzero `Rot2`
  chord even when its squared length would round to zero.
- **Frustum culling:** `classify` now accepts aligned `Obb` values whose endpoints exceed
  the `f32` range without trying to fit them into an `Aabb`.
- **Extreme screen positions:** `view_ray_direction` now returns a unit direction even
  when projecting or squaring a finite screen coordinate would overflow.

## 1.5.1

### Fixes & hardening

- **Loop vectorisation with FP contraction:** Loops over fast f32 `log`, `asin`, `acos` and
  `atan` and fast f64 `asin`, `acos` and `atan` auto-vectorise again in consumer builds that
  enable FP contraction, without bringing back the clang 20 and 22 crash. `log` needs
  no contraction barrier; the others keep each product rounded with a barrier the vectoriser
  accepts. Results are bit-identical to 1.5.0, including when the consumer clamps the input
  first.
- **Finite-math flags:** The fast headers now refuse `-ffinite-math-only` (`__FINITE_MATH_ONLY__`)
  as they refuse `-ffast-math`; define `COGITAR_FAST_F32_OUT_OF_LINE` /
  `COGITAR_FAST_F64_OUT_OF_LINE` to opt out. `-fno-honor-nans` is documented as unsupported.

## 1.5.0

### Speed-ups

- **Zero-FMA fast transcendentals:** Fast f32 and f64 scalar and SIMD paths now share
  unfused kernels (`fast_f32_polynomials.inc` and `fast_f64_polynomials.inc`) with zero
  explicit FMA across scalar, SSE4.2, AVX2, AVX-512 and NEON. Fast f32 `tan` uses an
  exact-integer `[5/4]` Padé rational and `atan2` uses a 7-term Estrin polynomial; fast f64
  `tan` evaluates the 15-term minimax polynomial via 4-level Estrin; `fast::exp(f64)` forwards
  to strict `math::exp`, while the exact-integer `[6/6]` Padé exponential serves `fast::pow(f64)`.
  Fast f64 scalar paths are inlined alongside fast f32.
- **Zero-FMA strict batch and inline scalar transcendentals:** All 20 strict f32 and f64
  `std::span` batch kernels now run unfused (zero FMA) across every SIMD tier using leaf loops,
  exact Veltkamp-Dekker binary64 products, and transposed table loads in place of gathers.
  Under `HX_FP_CONTRACT_OFF`, strict f32 `exp`, `log`, `asin`, `acos`, `atan`, `atan2`, `pow`
  and Arm f64 `exp`/`log` inline with cold fallbacks, while vendored binary64 `cos`, `asin`,
  `acos` and `atan` return canonical quiet NaN directly to enable tail calls.
- **Linear maps and quaternions:** Added AVX2 inline `Mat4x4d::inverse` and `Quatd::slerp`
  (packed `sqrt`/`div` and 2-lane `sin_pair`), 6-term SSE2 `quat_from_axis_angle`, 3-addsub
  `Quat` multiply, and a constant unit-`w` skip in `Mat4x4 * Vec4` while preserving all
  bit-identical simulation results and replay digests.

### Fixes & hardening

- **clang 20 and 22 crash:** Added a workaround for a compiler crash on clang 20 and 22
  when building the library and its tests.
- **`quat_from_axis_angle`:** No longer raises `FE_INVALID` for inputs that do not need it.

- **FP contraction and non-IEEE flags:** Public headers now check for `__ASSOCIATIVE_MATH__`
  and `__RECIPROCAL_MATH__` alongside `__FAST_MATH__` and document that `-fassociative-math`
  and `-freciprocal-math` must not be enabled on inline consumers.
- **Quaternion slerp:** Hardened the `Quatd::slerp` fast-path gate against NaN inputs even
  when `HX_ASSERT_LEVEL=0`.
- **Tests:** Added `-march=x86-64-v3` consumer coverage (`cogitar_v3_consumer`), an opt-in
  inline-versus-fallback sweep (`cogitar_sweep_inline_vs_fallback`), and fixed-input tests
  pinning every patched `strict_f32` hard-to-round exception.

### Known limits

- Loops over f32 `log`, `asin`, `acos` and `atan` and f64 `asin`, `acos` and `atan` do not
  auto-vectorise in consumer builds that enable FP contraction. Fixed in 1.5.1.

## 1.4.0

### API additions

- **Convex clipping:** `<cogitar/math/convex_clip.hpp>` adds `clip_convex`, which
  keeps the nonpositive side of a `Planed` on a `ConvexPolyhedrond`, and
  `voronoi_cells`, which builds bounded Voronoi cells for a span of `Vec3d` seeds
  inside a `ConvexPolyhedrond` or an `Aabbd`. `box_hull` builds a hull from a
  box. All of it is double precision and uses no FMA. Cells follow seed order;
  duplicate and exterior seeds get empty slots and do not cut other cells.
- **2D maths:** `Rot2` stores a rotation as cosine and sine, with
  `rot2_from_angle` (radians), `integrate`, `mul`, `inv_mul`, `inverse`,
  `rotate`, `inv_rotate`, `relative_angle` (signed, wrapped to [-pi, pi]) and
  `nlerp`. Composition does not renormalise. `Transform2` and `Transform2d`
  hold a translation and a `Rot2`, with `transform_point` and
  `inv_transform_point`; in `Transform2d` the translation stays double until
  the subtraction. `Aabb2` adds `aabb_union`, `overlaps`, `contains` (point or
  box) and `perimeter`.
- **2x2 matrices:** `Mat2` is column-major, with `operator*`, `inverse` (traps on
  a singular matrix or an unrepresentable inverse), `try_inverse` (returns
  `std::nullopt` instead), `inverse_or_zero` and `solve` (both give zero for a
  singular matrix). Intermediates are double, so tiny invertible blocks are
  not mistaken for singular ones.
- **2D vector forms:** `left_perp`, `right_perp`, and `cross` for two `Vec2`
  values, a `Vec2` and a scalar, and a scalar and a `Vec2`.

### Known limits

- `voronoi_cells` sorts neighbours nearest-first for every seed, so it costs
  O(N^2 log N): about 20 ms at 512 seeds on a Ryzen 7 5700G. That suits offline
  cooks. A spatial index is a planned follow-up and must keep the input-index
  tie break.

## 1.3.0

### API additions

- **Convex hulls:** `convex_hull_sizes` and `build_convex_hull_into` build directly
  into caller storage without heap allocation. The caller-memory pattern pairs a
  size query with a span-based builder and an `IntoError` ending in
  `scratch_exhausted` and `output_too_small`. A smaller workspace can be retried
  at the queried size without changing the vertex limit.

### Speed-ups

- **Polygon triangulation:** Ear clipping tracks only corners that can block a cut,
  preserving triangle order as the outline shrinks.
- **Linear maps:** Double-precision matrix inversion shares intermediate products
  with its determinant check. Matrix transpose, `Mat4x4`/`Mat4x4d` inversion,
  `Mat4x4` multiplication, `Vec3` cross product, and quaternion product, rotation
  and axis-angle construction now use faster SIMD and guarded fast paths while
  preserving bit-identical simulation results.
- **Fast f32 transcendentals:** Scalar `sin`, `cos`, `exp` and `pow` now use
  compact read-only lookup tables with shorter-depth polynomials. `sin` and
  `cos` add a table-free small-angle path below pi/4. Scalar `log` uses a
  factored symmetric rational approximation with no tables and handles
  subnormals inline. These cut single-call latency while staying unfused and
  within the 4-ULP ceiling. The fast f32 SIMD paths use IEEE division, and
  NaN edge cases are pinned by tests.

### Fixes

- **NEON:** the bit-cast helpers are now defined before their first use, which
  fixes the Linux arm64 and macOS builds.
- **Warnings:** the library's own tests now build without `-Wdouble-promotion`
  warnings under GCC. The library itself is unchanged.

### Documentation

- The test machines are described by hardware, and the fast-path notes match
  the new kernels.

## 1.2.0

- **Platforms:** Linux arm64 (aarch64) is now supported with Clang and GCC.
  NEON is detected at run time through the kernel's hardware capabilities.
- **Continuous integration:** a GitHub Actions workflow builds and runs the tests
  on every push and pull request.
- **BVH:** `Bvh::build` now produces the same node layout across standard
  libraries, including when many boxes share a centre.
- **Symmetric eigendecomposition:** `eigen_symmetric` returns descending
  eigenvalues and a right-handed orthonormal basis for `Mat3` and `Mat3d`.
  `Mat3f` is an alias for `Mat3`. See [Linear maps](docs/mat3.md).
- **Warnings:** the public headers are clean under `-Wdouble-promotion`, for users who
  build with warnings as errors.

## 1.1.0

- **Linear maps:** `Mat3` and `Mat3d` store 3×3 matrices without padding, with
  products, `inverse`, `inverse_transpose` for normals and a non-trapping
  `try_inverse`. `linear` and `mat3x4_from` convert to and from affine matrices.
  See [Linear maps](docs/mat3.md).
- **Euler angles:** `EulerAngles` and `EulerAnglesd` convert to and from
  quaternions and `Mat3` in all six product orders, in f32 and f64. Extraction
  has a canonical range and an optional hint that keeps curves continuous. See
  [Euler angles](docs/euler.md).
- **Oriented boxes:** `Obb` supports affine transforms, containment, box overlap,
  ray hits and frustum classification. `enclosing_aabb` rounds outwards, so the
  box it returns always contains the oriented box. See [Oriented boxes](docs/obb.md).
- **Integer vectors:** signed and unsigned 2-, 3- and 4-lane vectors, packed
  `Vec3i16` and `Vec4u8` storage, floor division and modulo for grids, lane
  comparisons returning masks, and `select`, `any` and `all`. Overflow wraps and
  invalid division traps. See [Integer vectors](docs/integer-vectors.md).
- **Performance:** the correctly rounded f32 `acos` and f64 `atan2` are faster. Results are
  unchanged, bit for bit, and both stay correctly rounded.
- **Packaging:** the installed package has a `base` component. Use
  `find_package(cogitar CONFIG REQUIRED COMPONENTS base)` and link `cogitar::base`
  to depend on the base library alone. `cogitar::cogitar` links it for you. The
  base objects now live in their own `hx_base` archive, so builds that link
  `libcogitar` directly, without CMake, must link `libhx_base` as well.
- **Tests:** new regression coverage for rounding, rotation, convex hull splits,
  tier selection and concave ear order. Polygon triangulation builds its ear
  blocker runs iteratively instead of recursively. Installed base-only and full
  consumers are now tested through CTest.
- **Windows:** `scripts/test-windows-msvc-wine.sh` checks for its MSVC
  prerequisites and reads `MSVC_ROOT`; see [Building](docs/build.md).
- Public headers gain new API only; existing functions and types are unchanged.

## 1.0.3

- **Performance:** scalar f64 `tan` is faster for multi-turn arguments, and the
  scalar f32 `sin`, `cos`, `asin` and `acos` take shorter ordinary paths. The f64
  `mat4` inverse is faster in Clang builds at x86-64-v3. Results are unchanged, bit
  for bit, on every tier, and correctly rounded functions stay correctly rounded.
- **Tests:** new coverage for both f64 inverse rejection paths and for NaN exits.
- No API or ABI changes.

## 1.0.2

- **Performance:** polygon triangulation (ear clipping), BVH frustum queries and
  batched position rebasing are faster. Quaternion products, `Vec3` normalisation
  and `mat4` inverse are faster for f32 and f64. The correctly rounded f64 `tan`,
  `atan2` and `pow` span (batch) functions are faster. Results are unchanged, bit
  for bit, on every tier, and correctly rounded functions stay correctly rounded.
- **Tests:** new coverage for each faster path, including NaN and infinity handling
  in the quaternion product.
- No API or ABI changes.

## 1.0.1

- **Performance:** the opt-in `hx::math::fast` f32 scalar functions are now faster
  than the ordinary ones. On x86-64 with AVX2, `sin`, `exp`, `pow` and `atan2` drop
  by 20-45%, and the fast `mat4` product by about 45%. Under clang-cl on Windows,
  fast scalar f32 functions were up to 10x slower than on Linux; they now match.
  Ordinary results are unchanged, bit for bit. Fast results stay within the
  documented four-step ceiling.
- **Docs:** `llms.txt` and `CITATION.cff` were added; the README opening and the
  docs titles are clearer.
- No API or ABI changes.

## 1.0.0

Cogitar is a C++23 maths library for simulation, graphics and geometry.

### Using the library

- With CMake 3.25 or later, use `find_package(cogitar 1.0 CONFIG REQUIRED)` and
  link `cogitar::cogitar`. CMake accepts the requested version or a newer one
  with the same major version. See the [README](README.md) for FetchContent. Installed
  `detail/` headers and the internal CPU tier helpers are not public API.
  `kernel_tier_rank`, `parse_kernel_tier_name`, `clamp_kernel_tier` and
  `kernel_tier_supported_on_host` were removed from the installed `cogitar/base/cpu.hpp`.
- **Upgrading from a development build:** recompile objects built against older
  headers on macOS arm64 and x86-64. In SIMD builds `hx::math::multiply_dispatched`
  is now inline. The old archive symbol is gone, so relinking is not enough.
- Development builds were tested on macOS arm64 with Apple Clang. Linux x86-64
  builds with Clang and GCC were tested before each merge; there is no public CI.
  Windows x64 tests and installed consumers built with clang-cl and MSVC ran under
  Wine, not on native Windows.
- `COGITAR_SCALAR_ONLY` omits SIMD dispatch objects and exports the scalar setting
  to consumers. On Linux and macOS, `COGITAR_SANITIZE` enables ASan, UBSan and
  vector container checks for in-tree consumers. Installed consumers inherit the
  runtime link requirements, not instrumentation.

### Maths and geometry

- f32 and f64 vectors, column-major 4×4 and affine 3×4 matrices, quaternions,
  shortest-arc interpolation, matrix inverses and binary16 conversion. Compose,
  decompose and interpolate translation, rotation and scale.
- Finite and infinite reversed-Z perspective, including off-axis views, reversed-Z
  orthographic projection, analytic inverses, look-at and jitter for Vulkan and
  Metal. `WorldPosition` supports relative coordinates and grid-based origin
  rebasing. A rebase cannot recover precision lost in f32 storage.
- AABBs, spheres, planes and frusta, with overlap, ray and affine box queries.
  Batch culling returns classifications, visibility masks or compact indices.
  It matches scalar `classify` on the stored f32 planes, not an ideal clip volume.
- A dynamic AABB tree with bulk construction, incremental edits and spatial queries.
  3D Quickhull returns polygon faces, planes and half-edge adjacency.
- 2D polygon triangulation with holes and Delaunay triangulation with optional
  constraints. Both use exact-sign predicates. See [the coordinate limits and
  input rules](include/cogitar/math/triangulation.hpp).
- Batched f32 point and direction transforms on interleaved or separate components,
  parent-first matrix composition and four-influence skinning. Linear blend skinning
  does not support non-uniform scale for normals and tangents. Dual-quaternion
  skinning requires rigid joints: no scale, shear or reflections.

### SIMD and replay

`COGITAR_FORCE_TIER=scalar|neon|sse42|avx2|avx512` can lower runtime dispatch.
It does not change direct `Mat4x4::operator*`. In x86-64 SIMD builds, the f32 product uses SSE
and the f64 inverse evaluates cofactors in SSE2 pairs. Non-NaN results retain
their previous bits; NaN payloads may differ.

Simulation matrix products preserve scalar order, including signed zeros and
subnormals. Inline products on x86-64 and arm64 stay unfused even with
`-ffp-contract=fast`. Fast matrix products may fuse. Batch transforms and both
skinning paths match the unfused scalar reference for finite inputs and
intermediates. Replay tests also pin selected f64 results. Use the CMake target's
strict floating-point flags or equivalent, with contraction off, round-to-nearest
and gradual underflow. These guarantees apply to specific operations, not entire applications.

### Transcendentals

Ordinary f32 and f64 `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `exp`,
`log` and `pow` have scalar and span forms. Spans match scalar results lane by
lane and do not allow partial overlap. Ordinary f64 `pow` and `atan2` run scalar
per lane. Some f64 trig and inverse trig paths, and f32 `pow`, need hardware FMA
to vectorize. Floating-point exception flags are unspecified.

CORE-MATH supplies correctly rounded trig, inverse trig, `pow` and f32 `exp` and
`log`. Its wrappers canonicalize NaNs. Ordinary f64 `exp` and `log` use Arm
Optimized Routines and do not guarantee correct rounding.
The MPFR fixtures require exact matches for `tan`, inverse trig
and `pow`; the `sin`, `cos`, `exp` and `log` fixtures allow one step for f32 and
two for f64. On x86-64, scalar CORE-MATH kernels can use hardware FMA at AVX2 and
above. `COGITAR_X86_LEVEL=3` builds only the hardware-FMA copy and rejects older
CPUs at startup.

### Fast approximations

`hx::math::fast` offers all ten functions separately for use outside simulation.
Results may vary by tier and between vector lanes and scalar tails. Inputs outside
the approximation domains use ordinary Cogitar. The test ceiling is four
representable steps from ordinary Cogitar, **not** a uniform real-error bound.
The [f32 sweeps](docs/fast-f32.md) covered every in-domain unary input on Apple M2 Max
(arm64, macOS) scalar and NEON, but only slices of `atan2` and `pow`. The [f64 sweeps](docs/fast-f64.md)
sampled all ten domains, with a smaller AVX-512 sample under Intel SDE.

The table shows inclusive fast domains and observed maximum steps from ordinary
Cogitar. The last column instead reports the worst observed error against a
200-bit reference on Apple M2 Max. The f32 column covers its scalar and NEON tiers; the f64
column covers scalar, NEON, SSE4.2 and AVX2.

| Function | f32 domain | f64 domain | f32 | f64 | f64 AVX-512 (SDE) | f64 error (ULP) |
|---|---|---|---:|---:|---:|---:|
| sin | `abs(x) <= 32` radians | same | 2 | 1 | 1 | 1.33 |
| cos | `abs(x) <= 32` radians | same | 2 | 1 | 1 | 1.45 |
| tan | `abs(x) <= 32` radians | same | 3 | 3 | 3 | 2.23 |
| asin | `abs(x) <= 1` | same | 2 | 2 | 2 | 2.08 |
| acos | `abs(x) <= 1` | same | 1 | 1 | 1 | 1.15 |
| atan | finite `x` | same | 3 | 2 | 2 | 1.91 |
| atan2 | both arguments normal | same | 3 | 3 | 3 | 2.56 |
| exp | `abs(x) <= 80` | `-708 <= x <= 0x1.62e42fefa39efp+9` | 1 | 1 | 1 | 1.00 |
| log | positive normal `x` | same | 2 | 2 | 2 | 1.96 |
| pow | `0.4f <= x <= 2.5f`, `abs(y) <= 2` | `0.5 <= x <= 2`, `abs(y) <= 1` | 3 | 2 | 1 | 1.50 |

Fast f32 scalar calls match unfused scalar spans even with contraction enabled
in consumer code. The fast header rejects `__FAST_MATH__` unless consumers define
`COGITAR_FAST_F32_OUT_OF_LINE` consistently. Link a normally built library.

Cogitar is [MIT licensed](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md)
for the numerical kernels and geometry adaptations, including earcut.hpp,
Shewchuk's predicates and delaunator-cpp.
