# Fast f64 functions: accuracy and speed

Use `cogitar/math/fast_transcendental.hpp` outside simulation only. The spans
share the ordinary ISA selector and have their own kernel table. All fast f64
scalar and SIMD kernels run unfused (zero explicit FMA across scalar, SSE4.2,
AVX2, AVX-512 and NEON) and share `include/cogitar/math/detail/fast_f64_polynomials.inc`,
so scalar and every SIMD tier produce bit-identical results. Contraction remains
off. Results assume round-to-nearest and gradual underflow. Mixed blocks
use scalar fast entries; inputs outside the fast domain use ordinary Cogitar.

Opt in explicitly for **each precision**. For example, `hx::math::fast::sin(1.0)`
calls the inlined unfused f64 approximation (or `cogitar_fast64_scalar_sin` when
`COGITAR_FAST_F64_OUT_OF_LINE` is defined), whereas
`hx::math::sin(1.0)` always calls ordinary Cogitar. Selecting fast f32 overloads
or fast matrix multiplication does not switch f64 scalar or span calls.

The oracle is the ordinary Cogitar API. CORE-MATH supplies correctly rounded
trig, inverse trig and `pow`. Ordinary f64 `pow` has a 0 ULP budget against
the rounded MPFR results in `tests/unit/math/test_pow.cpp`. Ordinary `exp`
and `log` use Arm Optimized Routines, not a correctly rounded algorithm
(`src/math/transcendental.cpp`).

The empirical ceiling is four representable steps from the oracle. For trig,
inverse trig and `pow`, that means four steps from the correctly rounded
result. Rounding itself can introduce up to half an ULP of error, and step
sizes change at binade boundaries. The sweep does not prove a uniform bound
against the unrounded real value.

## Evidence (read 2026-12-11)

- [SLEEF 3.9.0](https://github.com/shibatch/sleef/tree/906ca7512ee483296780a81a21b9ca715d40dfe1)
  (Boost), `docs/aarch64.xhtml` (`float64x2_t` entries): u35 and u10 for trig,
  inverse trig and `log`; `exp` and `pow` use u10. `src/libm/sleefsimddp.c:366–569,
  1501–1740,1874–2060,2083–2165,2255–2380` shows split trig reduction, wider
  residuals for u10, inverse-trig folding, and exp/log composition for `pow`.
- [Arm Optimized Routines](https://github.com/ARM-software/optimized-routines/tree/864fb5e16e6fea44e74fd0f05bcd334e5d38c7ed)
  (MIT OR Apache-2.0), `math/exp.c:26–54,128–145`, `math/log.c:28–88,101–147`,
  `math/pow.c:12–17,30–109`: table-assisted reduction, a separate near-one
  `log` path and a residual for `pow`'s logarithm. `pl/math/atan_2u5.c:19–67`
  and `pl/math/atan2_2u5.c:21–45,116–154` use folded odd polynomials and
  quadrant reconstruction.
- [DirectXMath](https://github.com/microsoft/DirectXMath/tree/93e6399d6d15e1e57f80b5cea04d5a8eb892d693)
  (MIT), `Inc/DirectXMathMisc.inl:2195–2220` and
  `Inc/DirectXMathVector.inl:5142–5183`: the f32 `SinEst` entry points reflect
  into ±π/2 for a low-degree minimax estimate. They are not f64 or ULP evidence.

No upstream code or coefficient tables were copied. Sine and cosine use
Taylor series through degrees 17 and 16, respectively. For the other
polynomials, interpolate the following functions in the specified variable
at `centre + radius * cos(π(k + 1/2)/n)` for `k = 0..n-1`. The fits used
85-decimal-digit arithmetic for the series and Newton divided differences,
binary64 cosines for node placement, and binary64 rounding of the monomial
coefficients at the end.

| Residual function | Interval | Nodes | Series used at the nodes |
|---|---|---:|---|
| `(tan(√z) - √z) / z^(3/2)` | `0 <= z <= (π/4)²` | 15 | Quotient of sine and cosine Taylor series, 48 terms each |
| `(asin(√z) - √z) / z^(3/2)` | `0 <= z <= 1/4` | 13 | `C(2j,j) z^(j-1) / (4^j (2j+1))`, `j=1..99` |
| `(atan(√z) - √z) / z^(3/2)` | `0 <= z <= 1/4` | 14 | `(-1)^j z^(j-1) / (2j+1)`, `j=1..99` |
| `(exp(r) - 1 - r) / r²` | `|r| <= ln(2)/2` | 11 | `r^j / (j+2)!`, `j=0..69` |
| `2(atanh(√z) - √z) / z^(3/2)` | `0 <= z <= ((√2-1)/(√2+1))²` | 7 | `2 z^j / (2j+3)`, `j=0..69` |

The π/2 split truncates π/2 and then its first residual to 33 significant
bits, then rounds the final residual to binary64. The ln2 split truncates
the first term to 33 significant bits and rounds its residual. Small integer
quotients multiply each truncated term exactly even without FMA.

The independently derived constants in `src/math/fast_f64_body.h` match
fdlibm bit for bit: `HX_HALF_PI` matches [`pio2_hi` in `e_asin.c:54`](https://www.netlib.org/fdlibm/e_asin.c);
`HX_LN2_HI` and `HX_LN2_LO` match [`ln2_hi` and `ln2_lo` in `e_log.c:72–73`](https://www.netlib.org/fdlibm/e_log.c);
the magnitudes of the three π/2 terms in `quadrant()` and the rounded `2/π`
match [`pio2_1`, `pio2_2`, `pio2_2t`, and `invpio2` in `e_rem_pio2.c:75–79`](https://www.netlib.org/fdlibm/e_rem_pio2.c).
The truncation and rounding determine those bit patterns; they were not copied.

`pow` bounds
`|y log(x)|` to limit the error propagated from its binary64 logarithm.
Apple Clang 21.0.0 resource headers (`arm_neon.h:9977,10700,47991,50199,51376`,
`smmintrin.h:442,1208`, `avxintrin.h:1802`, `fmaintrin.h:552`, `avx512fintrin.h`)
were checked for masks, ordered compares, divide, blends and explicit FMA.

## Reproduce

Build and run from the Cogitar worktree:

```bash
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --target cogitar_sweep_fast_f64 cogitar_tier_probe -j6
for tier in scalar neon; do
    /usr/bin/time -p scripts/run_unit_forced_tier.sh "$tier" \
        build/release/tests/cogitar_tier_probe build/release/tests/cogitar_sweep_fast_f64 || exit $?
done
```

On x86, use `sse42 avx2 avx512` and skip exit 77 (unsupported tier).
The executable takes an optional function name and then a sample count.
The default is 2³² inputs per function per tier, plus the hard cases below.
For a shorter all-function run, pass an empty function name and a smaller
count, e.g. `cogitar_sweep_fast_f64 "" 536870912`, with `COGITAR_FORCE_TIER`
set after the tier probe succeeds.
Six workers stream 4,096-element blocks; the final block is padded so every
sample reaches SIMD. The sweep fails if any error exceeds four representable
steps. A sweep is not exhaustive and does not prove a worst-case bound.

- Unary: half the samples are uniform over the test table's value interval;
  half cycle every binary exponent field in the domain, with a mixed
  mantissa per input. Signed domains cycle each exponent with each sign.
  `atan`'s uniform interval is `[-20, 20]`, `log`'s `[0.001, 1e6]`;
  their exponent samples cover the full fast domain.
- `atan2`: each quadrant cycles every pair of normal exponent fields, with
  independently mixed mantissas. Hard cases take x magnitudes
  `2^-1022`, `2^-500`, `1`, `2^500`, `2^1023`, and y magnitudes within 4,096
  representable steps of `x`, `x/2`, `x*2^-52`, `2^-1022`, `x*2^-1022`
  and `x*2^-1074`.
- `pow`: bases cycle the three exponent fields in `[0.5, 2]`. Exponents
  alternate uniform `[-1,1]` and mixed mantissas in binades spanning `[0,1]`
  with both signs. Hard cases take bases within 4,096 steps of `0.5`, `1`
  and `2` at every exponent `i/16`, `-16 <= i <= 16`.
- Unary hard cases take ±4,096 adjacent representable values around each
  listed centre, clipped to the fast domain: both zeros, domain edges and
  the inverse-trig folds; for trig, also `q*π/4`, `q=-40..40`, covering
  all in-domain zeros, poles and quadrant transitions. `tan` adds the
  original separate sine/cosine quotient's 4-step witness
  `-0x1.dd9418c43331cp+3`. `log` adds `1`,
  `√2` and `√2/2`; `exp` adds `(q+1/2)*ln(2)` with
  `q=-1021,-1000,-1,0,1,1000,1023`, and samples up to its upper endpoint
  `0x1.62e42fefa39efp+9`, the last input before ordinary overflow.

`cogitar_perf_fast_f64` reports median ns/element from seven interleaved
trials of 200 calls on 4,096-element spans. Fast and ordinary batches use
the same in-domain inputs. The optional function name filters the rows.

## Precursor sweep

The precursor sweep at `a4be78d` used 2³² samples per function plus hard
cases (both exit 0). It found a 4-step scalar
`tan` result when dividing separately rounded sine and cosine, leaving no
margin at four. The final code evaluates a direct tangent polynomial instead.

## Apple M2 Max (arm64, macOS) results

Apple M2 Max, Apple Clang 21.0.0, arm64 Release. The final sweep ran 2²⁹
stratified samples per function per tier, plus the hard cases in the table.
Both exited 0. Four steps is the
empirical ceiling for every function, at least one step above each measured
maximum. The 2³² precursor also observed two steps for scalar `sin`.

The reviewer also compared scalar and NEON with a 200-bit mpmath reference
over about 2.6 million adversarial and random inputs. The true-error column
reports the observed maximum in ULP against that reference, not distance
from rounded Cogitar. A single figure applies to both tiers.

| Function | Inclusive fast domain | Additional hard cases | Scalar max | NEON max | Ceiling vs Cogitar | Observed true error (ULP) |
|---|---|---:|---:|---:|---:|---:|
| sin | `abs(x) <= 32` radians | 720,985 | 1 | 1 | 4 | 1.33 |
| cos | `abs(x) <= 32` radians | 720,985 | 1 | 1 | 4 | 1.45 scalar / 1.44 NEON |
| tan | `abs(x) <= 32` radians | 729,178 | 3 | 3 | 4 | 2.23 |
| asin | `abs(x) <= 1` | 49,160 | 2 | 2 | 4 | 2.08 |
| acos | `abs(x) <= 1` | 49,160 | 1 | 1 | 4 | 1.15 |
| atan | finite `x` | 90,124 | 2 | 2 | 4 | 1.91 |
| atan2 | both arguments normal | 639,068 | 3 | 3 | 4 | 2.56 |
| exp | `-708 <= x <= 0x1.62e42fefa39efp+9` | 114,703 | 1 | 1 | 4 | 0.96 scalar / 1.00 NEON |
| log | positive normal `x` | 32,773 | 2 | 2 | 4 | 1.96 |
| pow | `0.5 <= x <= 2`, `abs(y) <= 1` | 540,771 | 2 | 2 | 4 | 1.50 |

## x86-64 Linux results

The x86 sweeps at `3956224` passed. SSE4.2 and AVX2 used 2²⁹ samples per
function. AVX-512 used 2²⁴ samples per function under Intel SDE `-spr`;
the executable reported tier 3. The AVX-512 `pow` maximum of one step
comes from the smaller emulated sample, not an accuracy claim over the
other tiers.

| Function | SSE4.2 max ULP | AVX2 max ULP | AVX-512 max ULP |
|---|---:|---:|---:|
| sin | 1 | 1 | 1 |
| cos | 1 | 1 | 1 |
| tan | 3 | 3 | 3 |
| asin | 2 | 2 | 2 |
| acos | 1 | 1 | 1 |
| atan | 2 | 2 | 2 |
| atan2 | 3 | 3 | 3 |
| exp | 1 | 1 | 1 |
| log | 2 | 2 | 2 |
| pow | 2 | 2 | 1 |

## Zero-FMA unification, inline scalar, Estrin tan, and exp/pow split (2026-12-16)

All explicit FMA instructions were removed from the NEON, AVX2 and AVX-512 fast f64
kernels, and the scalar fast f64 functions are now inlined through the shared unfused
header `include/cogitar/math/detail/fast_f64_polynomials.inc` (with the same
`__FAST_MATH__`, `__ASSOCIATIVE_MATH__` and `__RECIPROCAL_MATH__` guards as fast f32;
consumers must not pass `-fassociative-math` or `-freciprocal-math`, or must define
`COGITAR_FAST_F64_OUT_OF_LINE`):

- `sin` and `cos` reduce modulo π (half-integer shifted for `cos`) and share a single
  9-term odd minimax polynomial (`sin_poly9`) evaluated via Estrin's scheme.
- `tan` retains the 15-term minimax polynomial on `[0, π/4]` from the table above,
  evaluated via 4-level Estrin (`z`, `z²`, `z⁴`, `z⁸`) so every tier stays within 3 ULP.
- `fast::exp(f64)` (both scalar and `std::span`) forwards directly to strict
  `hx::math::exp(f64)` (unfused Arm table algorithm), giving 0 ULP distance from ordinary
  Cogitar on every tier.
- The exact-integer `[6/6]` Padé exponential (`exp_impl` in `fast_f64_polynomials.inc`)
  is reached only through `fast::pow(f64)`.

Linux x86-64 Release sweeps (`cogitar_sweep_fast_f64 <fn> 536870912`, i.e. 2²⁹ stratified
samples plus all hard cases per function) on `scalar`, `sse42` and `avx2` (`avx512` skipped
with exit 77 on Zen 3) all exited 0 with identical maxima across every tier (a full 2³²
scalar sweep of `tan` also exited 0):

| Function | Sampled + hard cases | Scalar max | SSE4.2 max | AVX2 max | First argmax |
|---|---:|---:|---:|---:|---|
| tan | 536,870,912 + 729,178 | 3 | 3 | 3 | `-0x1.1476d1e1e7bc2p+4` |
| exp | 536,870,912 + 114,703 | 0 | 0 | 0 | `0x0p+0` |
| pow | 536,870,912 + 540,771 | 2 | 2 | 2 | `(0x1.0000000000179p-1, 0x1.cp-2)` |
