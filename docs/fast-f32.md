# Fast f32 functions: accuracy and speed

Use `cogitar/math/fast_transcendental.hpp` only outside simulation. There is
no mode switch on the ordinary API: it keeps its existing kernels and
results. Fast span dispatch shares its ISA selector, not its function table.
No transcendental API takes a `Determinism` argument. All fast f32 scalar and
SIMD kernels run unfused (zero explicit FMA across scalar, SSE4.2, AVX2,
AVX-512 and NEON) and share `include/cogitar/math/detail/fast_f32_polynomials.inc`,
so scalar and every SIMD tier produce bit-identical results. Contraction remains off.
Inputs outside the fast domains, including NaNs and infinities, use the ordinary functions.
Mixed blocks use scalar fast calls so ordinary fallback stays per input.

## Evidence (read 2026-12-11)

- **SLEEF 3.9.0** (`906ca7512ee483296780a81a21b9ca715d40dfe1`, Boost).
  `docs/aarch64.xhtml:147–224,255–332,687–819,850–927,1120–1143,1662–2063`
  gives the u35/u10 accuracy tiers (pow and exp use u10).
  `src/libm/sleefsimdsp.c:598–675,736–881,975–1015,1641–1678` shows split
  trig reduction, table-backed large-argument reduction and the u10
  double-float residual. `1749–1979` shows inverse-trig argument folding;
  `1990–2048,2274–2304,2366–2387` shows log's mantissa reduction, exp's
  split-ln2 reduction and pow's higher-precision log/exp composition.
- **DirectXMath** (`93e6399d6d15e1e57f80b5cea04d5a8eb892d693`, MIT).
  `Inc/DirectXMathMisc.inl:2195–2220` (`XMScalarSinEst`) and
  `Inc/DirectXMathVector.inl:5142–5183` (`XMVectorSinEst`) reduce modulo
  2π, reflect to ±π/2, then use a degree-7 minimax polynomial. This is an
  estimate, not evidence of a 4-ULP bound near nonzero multiples of π.
- **Arm Optimized Routines** (`864fb5e16e6fea44e74fd0f05bcd334e5d38c7ed`,
  MIT OR Apache-2.0). `math/sinf.c:12–16,31–63` and `math/cosf.c:13–17,29–59`
  report 0.5607 ULP and switch from small to large reduction. `math/expf.c:12–20,68–83`
  reports 0.502 ULP with table scaling; `math/logf.c:12–19,49–73` reports
  0.818 ULP with table-based mantissa reduction; `math/powf.c:12–20,25–105`
  reports 0.82 ULP using table-based log2/exp2 and wider intermediates.

The kernels use series coefficients and split constants derived from the
mathematical formulas, not upstream code or coefficient tables. Bounded fast
domains avoid a large-argument reducer and limit pow's logarithm error.
The π split truncates π/2 and then its residual to 17 significant bits,
rounds the remaining residual to binary32, and doubles the three parts
for reduction modulo π. The ln2 pair truncates ln2 to 17 significant bits
and rounds its residual to binary32. The truncated terms let the small
integer quotients multiply them exactly without FMA.
Intrinsic semantics were checked against Apple Clang 21.0.0's resource headers:
`arm_neon.h:40786,41027,50216,54363` (round, FMA, divide, mask reduction);
`smmintrin.h:223`, `avx2intrin.h:689`, `fmaintrin.h:532` and
`avx512fintrin.h:3407` (SSE rounding, AVX2 compare/FMA, AVX-512 masked blend).

## Reproduce

Run `cogitar_unit` with `--test-case="fast f32*,ordinary f32 batches*"` under the
desired `COGITAR_FORCE_TIER`. Each function uses at least 1,048,579 seeded
value samples; unary cases add exponent-stratified input words where applicable
and neighbours of endpoints and trig zeros/poles. Atan2 adds 1,048,579 signed
normal pairs spanning the exponent range. The check counts representable f32
steps from ordinary Cogitar and retains a 4-step limit.

Build and run the opt-in sweep from the Cogitar worktree (not part of CTest):

```bash
cmake -S . -B build/sweep -DCMAKE_BUILD_TYPE=Release
cmake --build build/sweep --target cogitar_sweep_fast_f32 cogitar_tier_probe -j8
for tier in scalar sse42 avx2 avx512 neon; do
    if time scripts/run_unit_forced_tier.sh "$tier" build/sweep/tests/cogitar_tier_probe \
        build/sweep/tests/cogitar_sweep_fast_f32; then
        continue
    else
        status=$?
        if [ "$status" -ne 77 ]; then exit "$status"; fi
    fi
done
```

Choose the build parallelism to suit the machine. The sweep uses six workers and prints the selected
tier, count, maximum and first argmax in API argument order. A maximum above
4 steps fails the run; unsupported forced tiers are skipped by the probe.
Each unary sweep includes every binary32 in its fast domain, including both
zeros and both signs where allowed. Batch calls are padded with the final
valid input when necessary, so the last domain value is tested on SIMD.
The scalar run also measures the scalar code used for SIMD tails.
On scalar, the sweep additionally checks that the public inline unary and pow
results have exactly the same bits as the unfused C span kernels.

The binary sweeps are exhaustive along one axis, not over both inputs:

- `pow(x,y)`: every f32 base in `[0.4f, 2.5f]` at `y = -2 + i/8`
  for `i = 0..32` (733,583,796 pairs), plus a separate seeded dense sweep over both arguments
  in `cogitar_unit`. Ordinary f32 `pow` uses correctly rounded CORE-MATH.
  Its oracle budget is 0 ULP against the rounded MPFR results in
  `tests/unit/math/test_pow.cpp`, not zero error against the unrounded real value.
- `atan2(y,x)`: all 4,261,412,864 signed normal f32 `y` values for each of
  the 16 `x` values formed by taking both signs of
  `0x1p-126`, `0x1.6a09e6p-90`, `0x1.555556p-54`, `0x1.8p-18`, `0x1p0`,
  `0x1.aaaaaap36`, `0x1.4p82`, and `0x1.fffffep127` (68,182,605,824 pairs).

Build and run `cogitar_perf_fast_f32` in Release. It reports median ns/element
from seven interleaved trials of 200 calls on 4,096-element spans. Both APIs
see the same inputs inside their fast domains; optional argument `sin` (or
another function name) reports only that row. Fallback-heavy inputs are not
represented by these timings.
With `sin scalar` (or `cos`, `tan` or `pow` followed by `scalar`), it calls the
scalar API directly in a loop with a volatile output. Set `COGITAR_PROFILE=1`
to extend each trial for sampling. `pow wide` times both APIs on scalar and
span inputs in the expanded domain.

## Original Apple M2 Max (arm64, macOS) result

Apple M2 Max, Apple Clang 21.0.0, arm64 Release. Both sweep runs exited 0.
Maxima count representable f32 steps
from ordinary Cogitar, with argument tuples in API order.

| Function | Inputs per tier | Scalar max / argmax | NEON max / argmax |
|---|---:|---|---|
| sin | 2,214,592,514 | 2 / `0x1.42fa3p+0` | 2 / `0x1.6a11e4p+0` |
| cos | 2,214,592,514 | 2 / `0x1.f5a7ap+2` | 2 / `0x1.f5a7ap+2` |
| tan | 2,214,592,514 | 3 / `0x1.7ee65p-1` | 3 / `0x1.0a9506p+0` |
| asin | 2,130,706,434 | 2 / `0x1.000004p-1` | 2 / `0x1.000008p-1` |
| acos | 2,130,706,434 | 1 / `0x1.110b48p-26` | 1 / `0x1.110b48p-26` |
| atan | 4,278,190,080 | 3 / `0x1.a8fe16p-2` | 3 / `0x1.ae8fdep-2` |
| atan2 | 68,182,605,824 | 3 / `(0x1.2c0adp-91, 0x1.6a09e6p-90)` | 3 / `(0x1.2c0adp-91, 0x1.6a09e6p-90)` |
| exp | 2,235,564,034 | 1 / `0x1p-24` | 1 / `0x1p-24` |
| log | 2,130,706,432 | 2 / `0x1.4924fep-1` | 2 / `0x1.4924fep-1` |
| pow | 553,648,161 | 3 / `(0x1.27713ep-1, 0x1.ep+0)` | 3 / `(0x1.2461e2p-1, -0x1.ep+0)` |

The eight unary maxima are exhaustive on these tiers. For `atan2` and `pow`,
4 ULP is an empirical target with one step of margin over the measured
slices, not a guaranteed bound for every pair. SSE4.2 and AVX2 matched these
maxima at `90eff69` on the original `pow` domain.

## Scalar inline path and wider pow

The public C++ inline path and the C scalar kernel share the same
polynomials. If the compiler provides [`__builtin_assoc_barrier`][gcc-barrier],
the inline path uses it on each product to block contraction even after
inlining. Clang on x86-64 (including clang-cl) has no such builtin; it uses the
two barriers described under the call-free paths below. Other compilers without
the builtin, including native MSVC, use the unfused library kernel.
[Clang documents][clang-fp] that `-ffp-contract=fast`
overrides `contract(off)`. On Apple Clang 21, marking only the product strict
prevented inlining, and forcing it to inline reintroduced the fused instruction.

With `__FAST_MATH__` or `__FINITE_MATH_ONLY__` set, the header requires
`COGITAR_FAST_F32_OUT_OF_LINE` to opt out of inline arithmetic.
`-fassociative-math`, `-freciprocal-math` and `-fno-honor-nans` are not
supported either, but Clang defines no macro for them alone, so the header
cannot detect them. Define it consistently for the consumer
build and link Cogitar built with its normal flags. The ordinary and simulation
paths are unchanged. See [fast f64](fast-f64.md) for the double-precision API.

`ctest -R cogitar_fast_f32_consumer -V` compares 8,192 inputs per function
against the forced-scalar spans with `-ffp-contract=fast` and `on`
([`/fp:contract`][msvc-fp] on native MSVC). These test targets take only the library's
link dependencies ([CMake CMP0131][cmake-link-only]), not its FP flags.
Compiler and CMake references checked 2026-12-12.

[gcc-barrier]: https://gcc.gnu.org/onlinedocs/gcc/Other-Builtins.html#index-_005f_005fbuiltin_005fassoc_005fbarrier
[clang-fp]: https://clang.llvm.org/docs/LanguageExtensions.html#extensions-to-specify-floating-point-flags
[cmake-link-only]: https://cmake.org/cmake/help/latest/policy/CMP0131.html
[msvc-fp]: https://learn.microsoft.com/en-us/cpp/build/reference/fp-specify-floating-point-behavior#fpcontract

The old pow domain was `0.5f <= x <= 2.0f` and `|y| <= 2`. On 4,194,304
seeded pairs with word-uniform bases in `[2^-8, 2^8]` and `|y| <= 2`, the
existing composition missed by 17 ULP. Replacing only exp with a double
exp rounded to f32 still missed by 17 ULP; the exp core alone was within
1 ULP of that reconstruction at the same rounded argument. Even replacing
the log/product with the double result rounded to f32 before exp missed
by 8 ULP. The limiting error is upstream of reconstruction: reducing log
and the product to f32 loses too much absolute precision as `|y log(x)|`
grows. The smaller expansion uses `0.4f <= x <= 2.5f` and `|y| <= 2` with
the same polynomial and a 4-ULP empirical ceiling against ordinary pow.
Across all 733,583,796 pairs on each tier of Apple M2 Max (arm64, macOS), the
maximum stayed at 3 ULP on scalar and NEON; the first argmax was `(0x1.e9b3c6p-2, -0x1.ep+0)` on
both. Both sweeps exited 0, with all other
maxima and first argmaxes unchanged and no scalar/span bit mismatches.

## Scalar reduction and atan fit (2026-12-12)

On x86-64, Clang 23.1.5 previously called the baseline C kernel even in
AVX2 consumers. `perf record -e cycles:u` and disassembly showed a call
to `nearbyintf` with live values spilled across it. Under clang-cl and Wine
the CRT read the rounding mode and took a software rounding path. For
trig, exp and pow, the scalar quotient magnitude stays below 116. Adding
`0x1.8p23f` rounds it to unit spacing; subtracting the bias recovers the
integer and the biased word already contains its low bits. This requires
round-to-nearest-even. SIMD still uses the original rounding instructions.

Scalar `atan` and `atan2` now approximate the entire reduced interval
`[0,1]`, avoiding the second division after the ratio. For `z = x²`,
interpolate `(atan(√z) − √z) / z^(3/2)` at ten nodes
`z = (1 + cos(π(k + 1/2)/10))/2`, `k = 0..9`. Use binary64 nodes and
80-decimal-digit Newton divided differences. Evaluate atan at the nodes
as twice the first 110 terms of the odd alternating series at
`√z / (1 + √(1 + z))`. Round the monomial coefficients to binary32 and
evaluate the even and odd powers of `z` separately. SIMD retains the
original folded series.

The Linux x86-64 Release scalar sweep above found maxima of 2, 2, 3, 2,
1, 3, 1 and 2 steps for sin, cos, tan, asin, acos, atan, exp and log,
respectively. The atan2 and pow slices both peaked at 3 steps. The new
first maxima for atan and atan2 were `0x1.000ccep+0` and
`(0x1.000ccep-126, 0x1p-126)`. No inline/scalar-span mismatches were
reported.

## Minimax polynomials and leaf SIMD loops (2026-12-14)

All fast f32 approximations now use minimax polynomials derived independently
by interpolating each residual function at Chebyshev nodes
`centre + radius * cos(π(k + 1/2)/n)` (`k = 0..n-1`) in 80-decimal-digit
arithmetic with Newton divided differences, then rounding the monomial
coefficients to binary32 and evaluating via Estrin's scheme:

| Residual function | Interval | Nodes |
|---|---|---:|
| `(sin(√z) - √z) / z^(3/2)` (shared by `sin` and half-integer reduced `cos`) | `0 <= z <= (π/2)²` | 5 |
| `(tan(√z) - √z) / z^(3/2)` | `0 <= z <= (π/4)²` | 6 |
| `(asin(√z) - √z) / z^(3/2)` | `0 <= z <= 1/4` | 5 |
| `acos(a) / √(1 - a)` (exact `c0 = π/2`) | `0 <= a <= 1` | 9 |
| `(atan(√z) - √z) / z^(3/2)` (scalar 3-interval fold) | `0 <= z <= tan²(π/8)` | 5 |
| `(atan(√z) - √z) / z^(3/2)` (SIMD `atan`, all `atan2`) | `0 <= z <= 1` | 8 |
| `(exp(r) - 1 - r) / r²` | `|r| <= ln(2)/2` | 5 |
| `(log(1 + u) - u) / u²` (division-free, exact `u = fraction - 1`) | `√2/2 - 1 <= u <= √2 - 1` | 9 |

On the call-free inline scalar paths (`asin`, `acos`, `atan`, `log`, and the
f64 `asin`, `acos`, `atan`), loops auto-vectorize even when the consumer
enables contraction. `log` needs no barrier: its rational products feed only
products or the division, and its `e * ln2` products are exact. The others
keep each product rounded with `__builtin_assoc_barrier` on GCC. On Clang x86
they use `p < inf ? p : inf`, which is one `minss`/`minps`. Here `inf` passes
through an empty inline-assembly statement, so Clang cannot fold the select
even when it proves `p` is not NaN (for example after the consumer clamps the
input). The statement is loop-invariant, so loops hoist it and still vectorize. Clang has no
`__builtin_assoc_barrier`, and SLP-packed `__builtin_canonicalizef` crashes
Clang 20 and 22 on x86. Kernels with a fallback call (`sin`, `cos`, `tan`,
`exp`, `atan2`, `pow`, and f64 `log`) use an empty inline-assembly register
barrier on the product itself: their loops cannot vectorize past the call, and
that barrier costs no instruction. Native MSVC uses the unfused out-of-line
scalar kernel. All SIMD divisions use IEEE correctly rounded
`div_ps`. Pass an optional sample cap to `cogitar_sweep_fast_f32` (for example
`cogitar_sweep_fast_f32 16777216`) for strided runs under emulation; omitting
it runs the full exhaustive sweep.

Exhaustive x86-64 Linux Release sweeps (all 2.13B–4.28B unary inputs, 68.18B
`atan2` pairs, 733.6M `pow` pairs) and a 2²⁴-sample-per-function AVX-512 sweep
under Intel SDE `-spr` exited 0 with zero scalar/span bit mismatches:

| Function | Scalar max (exhaustive) | AVX2 max (exhaustive) | AVX-512 max (2²⁴ under SDE) |
|---|---:|---:|---:|
| sin | 2 | 2 | 2 |
| cos | 2 | 2 | 2 |
| tan | 3 | 3 | 3 |
| asin | 3 | 3 | 2 |
| acos | 4 | 4 | 4 |
| atan | 3 | 3 | 2 |
| exp | 1 | 1 | 1 |
| log | 1 | 1 | 1 |
| atan2 | 3 | 3 | 2 |
| pow | 3 | 3 | 3 |

## Table-assisted scalar sin, cos, exp, log and pow (2026-12-14)

To shorten scalar dependent-chain latency while staying unfused and bit-identical between inline
scalar calls and `fast_f32_scalar.c`, the scalar paths for `sin`, `cos`, `exp`, `log` and `pow`
use small read-only tables defined once in `src/math/fast_f32_scalar.c` (SIMD batch kernels are
unchanged):

- `sin` and `cos` share an 80-entry binary64 table of `sin(k * π / 32)` (`cos` shifts the index
  by 16), reducing modulo `π / 32` in binary64 so `|r| <= π / 64` and a degree-3 minimax fit
  suffices. The rounding uses the `0x1.8p52` bias trick, whose low bits give the table index
  directly. Arguments with `|x| < 0x1.921fb6p-1` skip the table and binary64 reduction through a
  small-angle path: a degree-7 odd polynomial for `sin` (factored so `-0.0f` is preserved) and a
  degree-6 even polynomial for `cos`.
- `exp` uses a 64-entry binary32 table of `2^(k / 64)` with two-part binary32 reduction modulo
  `ln(2) / 64` (`|r| <= ln(2) / 128`) and a degree-2 polynomial.
- `log` uses no table: it reduces to `m` in `[√2/2, √2]` and evaluates the residual form
  `u - u² (m + a1)(m + a2) / ((m + 1)(m + q1)(m + q2))` of a symmetric `[2/3]` minimax rational
  (all roots negative, so the factored numerator and denominator need no polynomial chain),
  followed by an exact split-`ln(2)` addition of the exponent. `pow` still composes the binary64
  scalar logarithm (65-entry reciprocal and logarithm tables at `1 + i / 64`, exact endpoints at
  `1` and `2`, degree-3 polynomial) with a 64-entry binary64 `2^(k / 64)` reconstruction.
- Where SSE4.1 is available, `exp` and `pow` scalar rounding uses `roundsd`/`roundss`
  (`cvtsd2si`/`cvtss2si` on SSE2), which is bit-identical to the `0x1.8p52`/`0x1.8p23f` bias path
  on these domains.

Exhaustive Linux x86-64 Release scalar sweep (`COGITAR_FORCE_TIER=scalar`) exited 0 with zero
inline/span bit mismatches:

| Function | Tested | Scalar max (exhaustive) | First argmax |
|---|---:|---:|---|
| sin | 2,214,592,514 | 2 | `0x1.fb0f2ep-4` |
| cos | 2,214,592,514 | 2 | `0x1.84fde6p-3` |
| tan | 2,214,592,514 | 3 | `0x1.8e195ep+0` |
| asin | 2,130,706,434 | 3 | `0x1.002022p-1` |
| acos | 2,130,706,434 | 4 | `0x1.15ad74p-1` |
| atan | 4,278,190,080 | 3 | `0x1.a857c6p-2` |
| exp | 2,235,564,034 | 2 | `0x1.0a31a6p-6` |
| log | 2,130,706,432 | 1 | `0x1.00000cp-126` |
| atan2 | 68,182,605,824 | 3 | `(0x1.038d92p-126, 0x1p-126)` |
| pow | 733,583,796 | 1 | `(0x1.9999cp-2, -0x1p+1)` |

## Unified zero-FMA kernels and `[5/4]` Padé tan (2026-12-16)

All explicit FMA instructions were removed from the AVX2, AVX-512 and NEON fast f32
kernels, and the separate scalar lookup tables were deleted so that scalar inline calls,
`fast_f32_scalar.c` and every SIMD tier execute the exact same unfused arithmetic from
`include/cogitar/math/detail/fast_f32_polynomials.inc`:

- `tan` replaces the 6-term polynomial with the exact-integer `[5/4]` Padé rational
  `r * ((z - 105) * z + 945) / ((15 * z - 420) * z + 945)` on `[-π/4, π/4]`, sharing
  its single division with odd quadrants.
- `atan2` evaluates a 7-term odd minimax polynomial (`atan_unit`) on `[0, 1]` via Estrin's
  scheme (at most 3 ULP on `[0, 1]`; fast `atan2` reaches at most 4 ULP across normal pairs,
  e.g. `(0x1.86a0ap-91, 0x1.6a09e6p-90)`).
- `log` retains the table-free factored symmetric `[2/3]` rational and inline subnormal scaling;
  `asin`, `acos` and `atan` remain branchless inline and across SIMD lanes.
- Under `HX_FP_CONTRACT_OFF`, inline scalar paths omit redundant per-product barriers while
  retaining contraction barriers for callers compiled with `-ffp-contract=fast/on`. Consumers
  must not pass `-ffast-math`, `-fassociative-math` or `-freciprocal-math` (the header checks
  `__FAST_MATH__`, `__ASSOCIATIVE_MATH__` and `__RECIPROCAL_MATH__`; opt out with
  `COGITAR_FAST_F32_OUT_OF_LINE`).

Linux x86-64 Release sweeps (`cogitar_sweep_fast_f32 67108864`) on `scalar`, `sse42` and
`avx2` (`avx512` skipped with exit 77 on Zen 3) all exited 0 with identical maxima and
argmaxes across every tier and zero scalar/span bit mismatches (a separate exhaustive sweep
of `fast::tan(f32)` across all 1,107,296,257 values in `[0, 32]` also peaked at 4 ULP with
zero scalar/span mismatches):

| Function | Tested per tier | Scalar max | SSE4.2 max | AVX2 max | First argmax (2²⁶ run) |
|---|---:|---:|---:|---:|---|
| sin | 67,108,865 | 2 | 2 | 2 | `0x1.4308d4p+0` |
| cos | 67,108,865 | 2 | 2 | 2 | `0x1.508034p-15` |
| tan | 67,108,865 | 4 | 4 | 4 | `-0x1.f5f378p+1` |
| asin | 68,732,466 | 3 | 3 | 3 | `-0x1.002022p-1` |
| acos | 68,732,466 | 3 | 3 | 3 | `0x1.32b3aep-5` |
| atan | 67,907,780 | 3 | 3 | 3 | `0x1.a983eep-2` |
| exp | 67,744,365 | 1 | 1 | 1 | `0x1.5dff88p-17` |
| log | 68,732,466 | 1 | 1 | 1 | `0x1.00250ep-126` |
| atan2 | 67,108,864 | 3 | 3 | 3 | `(0x1.6651cp-126, 0x1p-126)` |
| pow | 73,358,406 | 2 | 2 | 2 | `(0x1.9a6906p-2, -0x1p+1)` |
