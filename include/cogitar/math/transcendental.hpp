#pragma once

#include "cogitar/base/compiler.h"
#include "cogitar/base/cpu.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/vec.hpp"
#include "cogitar/math/vecd.hpp"

#include <span>

#if defined(HX_FP_CONTRACT_OFF) && !defined(COGITAR_STRICT_OUT_OF_LINE) && !defined(__FAST_MATH__)
#define HX_STRICT_USE_INLINE
#include "cogitar/math/detail/strict_f32.hpp"
#endif

namespace hx::math {

// Floating-point exception flags are unspecified for all Cogitar functions.

namespace strict_fallback {
[[nodiscard]] f32 sin(f32 x) noexcept;
[[nodiscard]] f32 cos(f32 x) noexcept;
[[nodiscard]] f32 tan(f32 x) noexcept;
[[nodiscard]] f32 exp(f32 x) noexcept;
[[nodiscard]] f32 log(f32 x) noexcept;
[[nodiscard]] f32 pow(f32 x, f32 y) noexcept;
[[nodiscard]] f32 asin(f32 x) noexcept;
[[nodiscard]] f32 acos(f32 x) noexcept;
[[nodiscard]] f32 atan(f32 x) noexcept;
[[nodiscard]] f32 atan2(f32 y, f32 x) noexcept;
[[nodiscard]] f64 exp(f64 x) noexcept;
[[nodiscard]] f64 log(f64 x) noexcept;
}

#ifdef HX_STRICT_USE_INLINE
#undef HX_STRICT_USE_INLINE
namespace strict_cold {
#if defined(__clang__) && defined(HX_CPU_X86) && !defined(_WIN32)
#define HX_STRICT_COLD [[gnu::noinline, gnu::cold, clang::preserve_all]]
#elif defined(__GNUC__) || defined(__clang__)
#define HX_STRICT_COLD [[gnu::noinline, gnu::cold]]
#else
#define HX_STRICT_COLD
#endif
HX_STRICT_COLD inline f32 sin(f32 x) noexcept { return strict_fallback::sin(x); }
HX_STRICT_COLD inline f32 cos(f32 x) noexcept { return strict_fallback::cos(x); }
HX_STRICT_COLD inline f32 tan(f32 x) noexcept { return strict_fallback::tan(x); }
HX_STRICT_COLD inline f32 atan2(f32 y, f32 x) noexcept { return strict_fallback::atan2(y, x); }
HX_STRICT_COLD inline f32 pow(f32 x, f32 y) noexcept { return strict_fallback::pow(x, y); }
HX_STRICT_COLD inline f64 exp(f64 x) noexcept { return strict_fallback::exp(x); }
HX_STRICT_COLD inline f64 log(f64 x) noexcept { return strict_fallback::log(x); }
#undef HX_STRICT_COLD
}

// A fixed NaN encoding keeps varying payloads out of replays.
// Binary32 and binary64 tan match MPFR on the oracle (correctly rounded).
[[nodiscard]] HX_FORCE_INLINE f32 sin(f32 x) noexcept {
    if (HX_EXPECT(detail::abs_f32(x) <= 4096.0f, 1)) return strict_detail::sin_f32_range(x);
    return strict_cold::sin(x);
}

[[nodiscard]] HX_FORCE_INLINE f32 cos(f32 x) noexcept {
    if (HX_EXPECT(detail::abs_f32(x) <= 4096.0f, 1)) return strict_detail::cos_f32_range(x);
    return strict_cold::cos(x);
}

[[nodiscard]] HX_FORCE_INLINE f32 tan(f32 x) noexcept {
    if (HX_EXPECT(detail::abs_f32(x) <= 4096.0f, 1)) return strict_detail::tan_f32_range(x);
    return strict_cold::tan(x);
}

[[nodiscard]] HX_FORCE_INLINE f32 exp(f32 x) noexcept {
    return strict_detail::exp_f32_full(x);
}

[[nodiscard]] HX_FORCE_INLINE f32 log(f32 x) noexcept {
    return strict_detail::log_f32_full(x);
}

[[nodiscard]] HX_FORCE_INLINE f32 asin(f32 x) noexcept {
    return strict_detail::asin_f32_full(x);
}

[[nodiscard]] HX_FORCE_INLINE f32 acos(f32 x) noexcept {
    return strict_detail::acos_f32_full(x);
}

[[nodiscard]] HX_FORCE_INLINE f32 atan(f32 x) noexcept {
    return strict_detail::atan_f32_full(x);
}

[[nodiscard]] HX_FORCE_INLINE f32 atan2(f32 y, f32 x) noexcept {
    const u32 xb = strict_detail::fbits(x) & 0x7fffffffu;
    const u32 yb = strict_detail::fbits(y) & 0x7fffffffu;
    if (HX_EXPECT((xb - 1u) < 0x7f7fffffu && (yb - 1u) < 0x7f7fffffu, 1)) {
        const f64 val = strict_detail::atan2_f32_core(static_cast<f64>(y), static_cast<f64>(x));
        if (HX_EXPECT(((strict_detail::dbits(val) + 0x10000040u) & 0x1fffffffu) >= 128u &&
                          strict_detail::dabs(val) >= 0x1p-126,
                      1)) {
            return static_cast<f32>(val);
        }
    }
    return strict_cold::atan2(y, x);
}

[[nodiscard]] HX_FORCE_INLINE f32 pow(f32 x, f32 y) noexcept {
    const u32 xb = strict_detail::fbits(x);
    const u32 yb = strict_detail::fbits(y) & 0x7fffffffu;
    if (HX_EXPECT((xb - 1u) < 0x7f7fffffu && (yb - 1u) < 0x7f7fffffu && xb != 0x3f800000u, 1)) {
        const f64 d = static_cast<f64>(y) * strict_detail::log_f64_core(static_cast<f64>(x));
        if (HX_EXPECT(strict_detail::dabs(d) <= 87.0, 1)) {
            const f64 res = strict_detail::exp_f64_core(d);
            if (HX_EXPECT(((strict_detail::dbits(res) + 0x10001000u) & 0x1fffffffu) >= 8192u, 1)) {
                return static_cast<f32>(res);
            }
        }
    }
    return strict_cold::pow(x, y);
}

[[nodiscard]] HX_FORCE_INLINE f64 exp(f64 x) noexcept {
    const u32 abstop = static_cast<u32>((strict_detail::dbits(x) >> 52) & 0x7ffu);
    if (HX_EXPECT(abstop - 0x3c9u < 0x408u - 0x3c9u, 1)) {
        return strict_detail::exp_f64_fast(x);
    }
    return strict_cold::exp(x);
}

[[nodiscard]] HX_FORCE_INLINE f64 log(f64 x) noexcept {
    const u64 ix = strict_detail::dbits(x);
    const u32 top = static_cast<u32>(ix >> 48);
    constexpr u64 lo = std::bit_cast<u64>(1.0 - 0x1p-4);
    constexpr u64 hi = std::bit_cast<u64>(1.0 + 0x1.09p-4);
    if (HX_EXPECT((ix - lo) >= (hi - lo) && (top - 0x0010u) < (0x7ff0u - 0x0010u), 1)) {
        return strict_detail::log_f64_fast(ix);
    }
    return strict_cold::log(x);
}
#else
using strict_fallback::sin;
using strict_fallback::cos;
using strict_fallback::tan;
using strict_fallback::exp;
using strict_fallback::log;
using strict_fallback::pow;
using strict_fallback::asin;
using strict_fallback::acos;
using strict_fallback::atan;
using strict_fallback::atan2;
#endif

[[nodiscard]] f64 sin(f64 x) noexcept;
[[nodiscard]] f64 cos(f64 x) noexcept;
[[nodiscard]] f64 tan(f64 x) noexcept;
// C23 F.10.4.5 special-case rows match CORE-MATH; exception flags are unspecified.
// Binary32 and binary64 pow match MPFR (correctly rounded). NaN results are canonical.
[[nodiscard]] f64 pow(f64 x, f64 y) noexcept;

// Correctly rounded in radians with IEEE round-to-nearest and gradual underflow.
// asin/acos outside [-1, 1] return the canonical NaN. Signed zeros select the
// side of atan2's branch cut.
[[nodiscard]] f64 asin(f64 x) noexcept;
[[nodiscard]] f64 acos(f64 x) noexcept;
[[nodiscard]] f64 atan(f64 x) noexcept;
[[nodiscard]] f64 atan2(f64 y, f64 x) noexcept;

// Four-lane f32 and two-lane f64 batch forms match the scalar functions on every lane.
[[nodiscard]] Vec4 tan(Vec4 x) noexcept;
[[nodiscard]] Vec2d tan(Vec2d x) noexcept;

// Array forms use the widest SIMD tier the CPU has and match the scalar functions on every element.
// The lengths must match; out may be in exactly but must not partly overlap it.
void sin(std::span<const f32> in, std::span<f32> out) noexcept;
void sin(std::span<const f64> in, std::span<f64> out) noexcept;
void cos(std::span<const f32> in, std::span<f32> out) noexcept;
void cos(std::span<const f64> in, std::span<f64> out) noexcept;
void tan(std::span<const f32> in, std::span<f32> out) noexcept;
void tan(std::span<const f64> in, std::span<f64> out) noexcept;
void exp(std::span<const f32> in, std::span<f32> out) noexcept;
void exp(std::span<const f64> in, std::span<f64> out) noexcept;
void log(std::span<const f32> in, std::span<f32> out) noexcept;
void log(std::span<const f64> in, std::span<f64> out) noexcept;
void asin(std::span<const f32> in, std::span<f32> out) noexcept;
void asin(std::span<const f64> in, std::span<f64> out) noexcept;
void acos(std::span<const f32> in, std::span<f32> out) noexcept;
void acos(std::span<const f64> in, std::span<f64> out) noexcept;
void atan(std::span<const f32> in, std::span<f32> out) noexcept;
void atan(std::span<const f64> in, std::span<f64> out) noexcept;
// out may be y or x exactly. pow's array form is in pow_batch.hpp.
void atan2(std::span<const f32> y, std::span<const f32> x, std::span<f32> out) noexcept;
void atan2(std::span<const f64> y, std::span<const f64> x, std::span<f64> out) noexcept;

// COGITAR_FORCE_TIER can lower the tier, read once like the matrix dispatch.
[[nodiscard]] cpu::KernelTier batch_kernel_tier() noexcept;

}
