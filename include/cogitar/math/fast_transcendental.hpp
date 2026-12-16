#pragma once

#include "cogitar/base/cpu.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/transcendental.hpp"

#include <cmath>
#include <span>

// Inline fast arithmetic assumes IEEE round-to-nearest-even without reassociation or reciprocal
// approximation, with NaNs and infinities honoured. Consumers must not pass -ffast-math,
// -fassociative-math, -freciprocal-math, -ffinite-math-only or -fno-honor-nans (Clang defines no
// macro for -fassociative-math, -freciprocal-math or -fno-honor-nans alone, so those are
// documented, not detected); define COGITAR_FAST_F32_OUT_OF_LINE / COGITAR_FAST_F64_OUT_OF_LINE to
// opt out of inline paths.
#ifndef COGITAR_FAST_F32_OUT_OF_LINE
#if defined(__FAST_MATH__) || defined(__ASSOCIATIVE_MATH__) || defined(__RECIPROCAL_MATH__)
#error "Cogitar fast f32 requires IEEE arithmetic (no fast/associative/reciprocal-math); use COGITAR_FAST_F32_OUT_OF_LINE to opt out."
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "Cogitar fast f32 requires NaNs and infinities (no -ffinite-math-only); use COGITAR_FAST_F32_OUT_OF_LINE to opt out."
#endif
#if defined(HX_FP_CONTRACT_OFF) || (defined(__clang__) && defined(HX_CPU_X86))
#define HX_FAST_F32_USE_INLINE
#elif defined(__has_builtin)
#if __has_builtin(__builtin_assoc_barrier)
#define HX_FAST_F32_USE_INLINE
#endif
#endif
#endif

#ifndef COGITAR_FAST_F64_OUT_OF_LINE
#if defined(__FAST_MATH__) || defined(__ASSOCIATIVE_MATH__) || defined(__RECIPROCAL_MATH__)
#error "Cogitar fast f64 requires IEEE arithmetic (no fast/associative/reciprocal-math); use COGITAR_FAST_F64_OUT_OF_LINE to opt out."
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "Cogitar fast f64 requires NaNs and infinities (no -ffinite-math-only); use COGITAR_FAST_F64_OUT_OF_LINE to opt out."
#endif
#if defined(HX_FP_CONTRACT_OFF) || (defined(__clang__) && defined(HX_CPU_X86))
#define HX_FAST_F64_USE_INLINE
#elif defined(__has_builtin)
#if __has_builtin(__builtin_assoc_barrier)
#define HX_FAST_F64_USE_INLINE
#endif
#endif
#endif

#ifdef HX_FAST_F32_USE_INLINE
#include "cogitar/math/detail/fast_f32_scalar.h"
#define HX_FAST_F32_INLINE HX_FORCE_INLINE
#include "cogitar/math/detail/fast_f32_polynomials.inc"
#undef HX_FAST_F32_INLINE
#endif

#ifdef HX_FAST_F64_USE_INLINE
#include "cogitar/math/detail/fast_f64_scalar.h"
#define HX_FAST_F64_INLINE HX_FORCE_INLINE
#include "cogitar/math/detail/fast_f64_polynomials.inc"
#undef HX_FAST_F64_INLINE
#endif

namespace hx::math::fast {

// Never use these functions under Determinism::simulation. No transcendental API takes a
// Determinism argument. All arithmetic is unfused (zero FMA) and shared between scalar and
// SIMD tiers so results are bit-identical across scalar, SSE4.2, AVX2, AVX-512 and NEON.
// ULP limits assume round-to-nearest and gradual underflow. Exception flags are unspecified.
//
// Approximation domains (inclusive): sin/cos/tan |x| <= 32 radians; asin/acos |x| <= 1;
// atan finite x; atan2 both arguments finite and normal; exp |x| <= 80; log positive normal
// x; pow 0.4f <= x <= 2.5f and |y| <= 2.
// Scalar log also accepts positive subnormals inline, by scaling them by 2^24.
// The test ceiling is 4 ULP on every tier.
// Ordinary f32 pow is correctly rounded: its budget is 0 ULP against rounded MPFR results.
//
// These functions delegate outside the approximation domains to the ordinary functions.
// NaN results are canonical. sin/cos/tan(±inf) and asin/acos outside [-1, 1] return NaN.
// Odd unary functions preserve ±0; cos/exp(±0) = 1; acos(±0) and atan(+inf) return pi/2;
// atan(-inf) returns -pi/2. atan2 uses ordinary signed-zero and infinity quadrant rules.
// exp(-inf) = +0; exp(+inf) = +inf. log(±0) = -inf, log(+inf) = +inf, log(x < 0) is NaN.
// pow keeps ordinary NaN, infinity and signed-zero rules, including pow(x, ±0) = 1.
#ifdef HX_FAST_F32_USE_INLINE
#undef HX_FAST_F32_USE_INLINE
namespace f32_cold {
#if defined(__clang__) && defined(HX_CPU_X86) && !defined(_WIN32)
#define HX_FAST_F32_COLD [[gnu::noinline, gnu::cold, clang::preserve_all]]
#elif defined(__GNUC__) || defined(__clang__)
#define HX_FAST_F32_COLD [[gnu::noinline, gnu::cold]]
#else
#define HX_FAST_F32_COLD
#endif
HX_FAST_F32_COLD inline f32 sin(f32 x) noexcept { return math::sin(x); }
HX_FAST_F32_COLD inline f32 cos(f32 x) noexcept { return math::cos(x); }
HX_FAST_F32_COLD inline f32 tan(f32 x) noexcept { return math::tan(x); }
HX_FAST_F32_COLD inline f32 atan2(f32 y, f32 x) noexcept { return math::atan2(y, x); }
HX_FAST_F32_COLD inline f32 exp(f32 x) noexcept { return math::exp(x); }
HX_FAST_F32_COLD inline f32 pow(f32 x, f32 y) noexcept { return math::pow(x, y); }
#undef HX_FAST_F32_COLD
}

[[nodiscard]] HX_FORCE_INLINE f32 sin(f32 x) noexcept {
    if (HX_EXPECT(f32_detail::valid_sin(x), 1)) return f32_detail::eval_sin(x);
    return f32_cold::sin(x);
}

[[nodiscard]] HX_FORCE_INLINE f32 cos(f32 x) noexcept {
    if (HX_EXPECT(f32_detail::valid_cos(x), 1)) return f32_detail::eval_cos(x);
    return f32_cold::cos(x);
}

[[nodiscard]] HX_FORCE_INLINE f32 tan(f32 x) noexcept {
    if (HX_EXPECT(f32_detail::valid_tan(x), 1)) return f32_detail::eval_tan(x);
    return f32_cold::tan(x);
}

[[nodiscard]] HX_FORCE_INLINE f32 asin(f32 x) noexcept {
    // Outside [-1, 1] and for NaN, ordinary asin always returns canonical quiet NaN.
    const f32 result = f32_detail::eval_asin(x);
    return f32_detail::f_select(f32_detail::valid_asin(x), result,
                                f32_detail::f_from_bits(0x7fc00000u));
}

[[nodiscard]] HX_FORCE_INLINE f32 acos(f32 x) noexcept {
    const f32 result = f32_detail::eval_acos(x);
    return f32_detail::f_select(f32_detail::valid_acos(x), result,
                                f32_detail::f_from_bits(0x7fc00000u));
}

[[nodiscard]] HX_FORCE_INLINE f32 atan(f32 x) noexcept {
    // eval_atan already maps +/-inf to +/-pi/2; only NaN needs canonicalization.
    const f32 result = f32_detail::eval_atan(x);
    return f32_detail::f_select(x == x, result, f32_detail::f_from_bits(0x7fc00000u));
}

[[nodiscard]] HX_FORCE_INLINE f32 atan2(f32 y, f32 x) noexcept {
    if (HX_EXPECT(f32_detail::valid_atan2(y, x), 1)) return f32_detail::eval_atan2(y, x);
    return f32_cold::atan2(y, x);
}

[[nodiscard]] HX_FORCE_INLINE f32 exp(f32 x) noexcept {
    if (HX_EXPECT(f32_detail::valid_exp(x), 1)) return f32_detail::eval_exp(x);
    return f32_cold::exp(x);
}

[[nodiscard]] HX_FORCE_INLINE f32 log(f32 x) noexcept {
    // Handle positive subnormals and special values inline so loops can auto-vectorize.
    const u32 bits = f32_detail::f_bits(x);
    const bool is_sub = (bits - 1u) < 0x007fffffu;
    const f32 x_norm = is_sub ? (x * 0x1p24f) : x;
    const u32 exp_bias = is_sub ? 24u : 0u;
    const f32 poly = f32_detail::eval_log_with_bias(f32_detail::f_bits(x_norm), exp_bias);
    const u32 non_pos = (bits & 0x7fffffffu) == 0u ? 0xff800000u : 0x7fc00000u;
    const u32 special_bits = bits == 0x7f800000u ? bits : non_pos;
    return (bits - 1u) < 0x7f7fffffu ? poly : f32_detail::f_from_bits(special_bits);
}

[[nodiscard]] HX_FORCE_INLINE f32 pow(f32 x, f32 y) noexcept {
    if (HX_EXPECT(f32_detail::valid_pow(x, y), 1)) return f32_detail::eval_pow(x, y);
    return f32_cold::pow(x, y);
}
#else
namespace f32_fallback {
[[nodiscard]] f32 sin(f32 x) noexcept;
[[nodiscard]] f32 cos(f32 x) noexcept;
[[nodiscard]] f32 tan(f32 x) noexcept;
[[nodiscard]] f32 asin(f32 x) noexcept;
[[nodiscard]] f32 acos(f32 x) noexcept;
[[nodiscard]] f32 atan(f32 x) noexcept;
[[nodiscard]] f32 atan2(f32 y, f32 x) noexcept;
[[nodiscard]] f32 exp(f32 x) noexcept;
[[nodiscard]] f32 log(f32 x) noexcept;
[[nodiscard]] f32 pow(f32 x, f32 y) noexcept;
}

using f32_fallback::sin;
using f32_fallback::cos;
using f32_fallback::tan;
using f32_fallback::asin;
using f32_fallback::acos;
using f32_fallback::atan;
using f32_fallback::atan2;
using f32_fallback::exp;
using f32_fallback::log;
using f32_fallback::pow;
#endif

// Spans must have equal lengths. Output may alias either input exactly, but not partially.
void sin(std::span<const f32> in, std::span<f32> out) noexcept;
void cos(std::span<const f32> in, std::span<f32> out) noexcept;
void tan(std::span<const f32> in, std::span<f32> out) noexcept;
void asin(std::span<const f32> in, std::span<f32> out) noexcept;
void acos(std::span<const f32> in, std::span<f32> out) noexcept;
void atan(std::span<const f32> in, std::span<f32> out) noexcept;
void atan2(std::span<const f32> y, std::span<const f32> x, std::span<f32> out) noexcept;
void exp(std::span<const f32> in, std::span<f32> out) noexcept;
void log(std::span<const f32> in, std::span<f32> out) noexcept;
void pow(std::span<const f32> x, std::span<const f32> y, std::span<f32> out) noexcept;

// f64 follows the same fallback, rounding, and aliasing rules. Inclusive fast domains:
// sin/cos/tan |x| <= 32 radians; asin/acos |x| <= 1; atan finite x; atan2 two normal
// arguments; exp -708 <= x <= 0x1.62e42fefa39efp+9; log positive normal x; pow 0.5 <= x <= 2 and
// |y| <= 1. The empirical ceiling is 4 steps from ordinary Cogitar: 4 from the correctly
// rounded result for trig, inverse trig and pow. Ordinary f64 pow has a budget of 0 ULP
// against rounded MPFR results, not zero error against the unrounded real value.
// See docs/fast-f64.md for measurements and units.
#ifdef HX_FAST_F64_USE_INLINE
#undef HX_FAST_F64_USE_INLINE
namespace f64_cold {
#if defined(__clang__) && defined(HX_CPU_X86) && !defined(_WIN32)
#define HX_FAST_F64_COLD [[gnu::noinline, gnu::cold, clang::preserve_all]]
#elif defined(__GNUC__) || defined(__clang__)
#define HX_FAST_F64_COLD [[gnu::noinline, gnu::cold]]
#else
#define HX_FAST_F64_COLD
#endif
HX_FAST_F64_COLD inline f64 sin(f64 x) noexcept { return math::sin(x); }
HX_FAST_F64_COLD inline f64 cos(f64 x) noexcept { return math::cos(x); }
HX_FAST_F64_COLD inline f64 tan(f64 x) noexcept { return math::tan(x); }
HX_FAST_F64_COLD inline f64 atan2(f64 y, f64 x) noexcept { return math::atan2(y, x); }
HX_FAST_F64_COLD inline f64 log(f64 x) noexcept { return math::log(x); }
HX_FAST_F64_COLD inline f64 pow(f64 x, f64 y) noexcept { return math::pow(x, y); }
#undef HX_FAST_F64_COLD
}

[[nodiscard]] HX_FORCE_INLINE f64 sin(f64 x) noexcept {
    if (HX_EXPECT(f64_detail::valid_sin(x), 1)) return f64_detail::eval_sin(x);
    return f64_cold::sin(x);
}

[[nodiscard]] HX_FORCE_INLINE f64 cos(f64 x) noexcept {
    if (HX_EXPECT(f64_detail::valid_cos(x), 1)) return f64_detail::eval_cos(x);
    return f64_cold::cos(x);
}

[[nodiscard]] HX_FORCE_INLINE f64 tan(f64 x) noexcept {
    if (HX_EXPECT(f64_detail::valid_tan(x), 1)) return f64_detail::eval_tan(x);
    return f64_cold::tan(x);
}

[[nodiscard]] HX_FORCE_INLINE f64 asin(f64 x) noexcept {
    // Outside [-1, 1] and for NaN, ordinary asin always returns canonical quiet NaN.
    const f64 result = f64_detail::eval_asin(x);
    return f64_detail::f_select(f64_detail::valid_asin(x), result,
                                f64_detail::f_from_bits(UINT64_C(0x7ff8000000000000)));
}

[[nodiscard]] HX_FORCE_INLINE f64 acos(f64 x) noexcept {
    const f64 result = f64_detail::eval_acos(x);
    return f64_detail::f_select(f64_detail::valid_acos(x), result,
                                f64_detail::f_from_bits(UINT64_C(0x7ff8000000000000)));
}

[[nodiscard]] HX_FORCE_INLINE f64 atan(f64 x) noexcept {
    // eval_atan already maps +/-inf to +/-pi/2; only NaN needs canonicalization.
    const f64 result = f64_detail::eval_atan(x);
    return f64_detail::f_select(x == x, result,
                                f64_detail::f_from_bits(UINT64_C(0x7ff8000000000000)));
}

[[nodiscard]] HX_FORCE_INLINE f64 atan2(f64 y, f64 x) noexcept {
    if (HX_EXPECT(f64_detail::valid_atan2(y, x), 1)) return f64_detail::eval_atan2(y, x);
    return f64_cold::atan2(y, x);
}

[[nodiscard]] HX_FORCE_INLINE f64 exp(f64 x) noexcept { return math::exp(x); }

[[nodiscard]] HX_FORCE_INLINE f64 log(f64 x) noexcept {
    if (HX_EXPECT(f64_detail::valid_log(x), 1)) return f64_detail::eval_log(x);
    return f64_cold::log(x);
}

[[nodiscard]] HX_FORCE_INLINE f64 pow(f64 x, f64 y) noexcept {
    if (HX_EXPECT(f64_detail::valid_pow(x, y), 1)) return f64_detail::eval_pow(x, y);
    return f64_cold::pow(x, y);
}
#else
namespace f64_fallback {
[[nodiscard]] f64 sin(f64 x) noexcept;
[[nodiscard]] f64 cos(f64 x) noexcept;
[[nodiscard]] f64 tan(f64 x) noexcept;
[[nodiscard]] f64 asin(f64 x) noexcept;
[[nodiscard]] f64 acos(f64 x) noexcept;
[[nodiscard]] f64 atan(f64 x) noexcept;
[[nodiscard]] f64 atan2(f64 y, f64 x) noexcept;
[[nodiscard]] f64 exp(f64 x) noexcept;
[[nodiscard]] f64 log(f64 x) noexcept;
[[nodiscard]] f64 pow(f64 x, f64 y) noexcept;
}

using f64_fallback::sin;
using f64_fallback::cos;
using f64_fallback::tan;
using f64_fallback::asin;
using f64_fallback::acos;
using f64_fallback::atan;
using f64_fallback::atan2;
using f64_fallback::exp;
using f64_fallback::log;
using f64_fallback::pow;
#endif

void sin(std::span<const f64> in, std::span<f64> out) noexcept;
void cos(std::span<const f64> in, std::span<f64> out) noexcept;
void tan(std::span<const f64> in, std::span<f64> out) noexcept;
void asin(std::span<const f64> in, std::span<f64> out) noexcept;
void acos(std::span<const f64> in, std::span<f64> out) noexcept;
void atan(std::span<const f64> in, std::span<f64> out) noexcept;
void atan2(std::span<const f64> y, std::span<const f64> x, std::span<f64> out) noexcept;
void exp(std::span<const f64> in, std::span<f64> out) noexcept;
void log(std::span<const f64> in, std::span<f64> out) noexcept;
void pow(std::span<const f64> x, std::span<const f64> y, std::span<f64> out) noexcept;

// COGITAR_FORCE_TIER can lower the batch tier just as for the ordinary span functions.
[[nodiscard]] cpu::KernelTier batch_kernel_tier() noexcept;

}
