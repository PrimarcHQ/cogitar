#pragma once

#include "cogitar/base/config.hpp"
#include "cogitar/base/types.hpp"

#if defined(HX_USE_F16C)
#include <immintrin.h>
#endif

#include <array>

namespace hx::simd {

using Float8 = std::array<f32, 8>;
using Half8 = std::array<u16, 8>;

inline namespace HX_SIMD_VALUE_NAMESPACE {

namespace half_detail {

[[nodiscard]] constexpr u32 round_shift(u32 word, unsigned shift) noexcept {
    return (word + (u32{1} << (shift - 1)) - 1 + ((word >> shift) & 1)) >> shift;
}

[[nodiscard]] constexpr u16 narrow(f32 value) noexcept {
    const u32 bits = HX_BIT_CAST(u32, value);
    const u32 sign = (bits >> 16) & 0x8000;
    const u32 fraction = bits & 0x7fffff;
    const int exponent = static_cast<int>((bits >> 23) & 0xff) - 112;
    if (exponent == 143 && fraction != 0) {
        return static_cast<u16>(sign | 0x7e00 | (fraction >> 13));
    }
    if (exponent > 30) return static_cast<u16>(sign | 0x7c00);
    if (exponent < -10) return static_cast<u16>(sign);
    if (exponent <= 0) {
        return static_cast<u16>(sign | round_shift(fraction | 0x800000, 14 - exponent));
    }
    return static_cast<u16>(sign | ((static_cast<u32>(exponent) << 10) + round_shift(fraction, 13)));
}

[[nodiscard]] constexpr f32 widen(u16 bits) noexcept {
    const u32 sign = (static_cast<u32>(bits) & 0x8000) << 16;
    const u32 exponent = (bits >> 10) & 31;
    const u32 fraction = bits & 0x3ff;
    if (exponent == 31) {
        return HX_BIT_CAST(f32, sign | 0x7f800000 | (fraction << 13) | (fraction ? 0x400000 : 0));
    }
    if (exponent != 0) {
        return HX_BIT_CAST(f32, sign | ((exponent + 112) << 23) | (fraction << 13));
    }
    if (fraction == 0) return HX_BIT_CAST(f32, sign);
    const int top = 31 - std::countl_zero(fraction);
    const u32 mantissa = (fraction << (23 - top)) & 0x7fffff;
    return HX_BIT_CAST(f32, sign | (static_cast<u32>(103 + top) << 23) | mantissa);
}

}

[[nodiscard]] HX_FORCE_INLINE Half8 narrow_half(const Float8& values) noexcept {
#if defined(HX_USE_F16C)
    return HX_BIT_CAST(
        Half8, _mm256_cvtps_ph(HX_BIT_CAST(__m256, values), _MM_FROUND_TO_NEAREST_INT));
#else
    Half8 result{};
    for (usize lane = 0; lane < result.size(); ++lane) {
        result[lane] = half_detail::narrow(values[lane]);
    }
    return result;
#endif
}

[[nodiscard]] HX_FORCE_INLINE Float8 widen_half(const Half8& values) noexcept {
#if defined(HX_USE_F16C)
    return HX_BIT_CAST(Float8, _mm256_cvtph_ps(HX_BIT_CAST(__m128i, values)));
#else
    Float8 result{};
    for (usize lane = 0; lane < result.size(); ++lane) {
        result[lane] = half_detail::widen(values[lane]);
    }
    return result;
#endif
}

}
}
