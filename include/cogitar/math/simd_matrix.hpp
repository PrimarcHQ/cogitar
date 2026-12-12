#pragma once

#include "cogitar/base/config.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/quat.hpp"
#include "cogitar/math/vec.hpp"

#if defined(HX_USE_SSE4_2)
#include <immintrin.h>
#endif

namespace hx::simd::inline HX_SIMD_VALUE_NAMESPACE {
namespace matrix_detail {

#if defined(HX_USE_SSE4_2)
// SPDX-FileCopyrightText: 2021 Jorrit Rouwe
[[nodiscard]] HX_FORCE_INLINE __m128 column(const math::Mat4x4& a, __m128 b) noexcept {
    const auto x = _mm_shuffle_ps(b, b, _MM_SHUFFLE(0, 0, 0, 0));
    const auto y = _mm_shuffle_ps(b, b, _MM_SHUFFLE(1, 1, 1, 1));
    const auto z = _mm_shuffle_ps(b, b, _MM_SHUFFLE(2, 2, 2, 2));
    const auto w = _mm_shuffle_ps(b, b, _MM_SHUFFLE(3, 3, 3, 3));
    const auto c0 = HX_BIT_CAST(__m128, a.columns[0]);
    const auto c1 = HX_BIT_CAST(__m128, a.columns[1]);
    const auto c2 = HX_BIT_CAST(__m128, a.columns[2]);
    const auto c3 = HX_BIT_CAST(__m128, a.columns[3]);
    const auto t = _mm_mul_ps(c0, x);
    return _mm_add_ps(_mm_add_ps(_mm_add_ps(t, _mm_mul_ps(c1, y)), _mm_mul_ps(c2, z)),
                      _mm_mul_ps(c3, w));
}
#endif

}

[[nodiscard]] HX_FORCE_INLINE math::Vec4 multiply(const math::Mat4x4& a, math::Vec4 b) noexcept {
#if defined(HX_USE_SSE4_2)
    return HX_BIT_CAST(math::Vec4, matrix_detail::column(a, HX_BIT_CAST(__m128, b)));
#else
    return a * b;
#endif
}

[[nodiscard]] HX_FORCE_INLINE math::Mat4x4 multiply(const math::Mat4x4& a,
                                                    const math::Mat4x4& b) noexcept {
#if defined(HX_USE_AVX2)
    math::Mat4x4 result{};
    const auto broadcast = [](math::Vec4 value) {
        const auto low = HX_BIT_CAST(__m128, value);
        return _mm256_set_m128(low, low);
    };
    const auto c0 = broadcast(a.columns[0]);
    const auto c1 = broadcast(a.columns[1]);
    const auto c2 = broadcast(a.columns[2]);
    const auto c3 = broadcast(a.columns[3]);

    struct ColumnPair {
        math::Vec4 first, second;
    };

    for (usize pair = 0; pair < 4; pair += 2) {
        const auto bc = HX_BIT_CAST(
            __m256, (ColumnPair{.first = b.columns[pair], .second = b.columns[pair + 1]}));
        const auto x = _mm256_permute_ps(bc, _MM_SHUFFLE(0, 0, 0, 0));
        const auto y = _mm256_permute_ps(bc, _MM_SHUFFLE(1, 1, 1, 1));
        const auto z = _mm256_permute_ps(bc, _MM_SHUFFLE(2, 2, 2, 2));
        const auto w = _mm256_permute_ps(bc, _MM_SHUFFLE(3, 3, 3, 3));
        const auto t = _mm256_mul_ps(c0, x);
        const auto value = _mm256_add_ps(
            _mm256_add_ps(_mm256_add_ps(t, _mm256_mul_ps(c1, y)), _mm256_mul_ps(c2, z)),
            _mm256_mul_ps(c3, w));
        result.columns[pair] = HX_BIT_CAST(math::Vec4, _mm256_castps256_ps128(value));
        result.columns[pair + 1] = HX_BIT_CAST(math::Vec4, _mm256_extractf128_ps(value, 1));
    }
    return result;
#elif defined(HX_USE_SSE4_2)
    return {{multiply(a, b.columns[0]), multiply(a, b.columns[1]), multiply(a, b.columns[2]),
             multiply(a, b.columns[3])}};
#else
    return a * b;
#endif
}

[[nodiscard]] HX_FORCE_INLINE math::Quat multiply(math::Quat a, math::Quat b) noexcept {
#if defined(HX_USE_SSE4_2)
    const auto l = HX_BIT_CAST(__m128, a);
    const auto r = HX_BIT_CAST(__m128, b);
    constexpr i32 sign = static_cast<i32>(0x8000'0000u);
    // Keep the left-to-right order to match scalar rounding.
    const auto w = _mm_mul_ps(_mm_shuffle_ps(l, l, _MM_SHUFFLE(3, 3, 3, 3)), r);
    const auto x = _mm_mul_ps(_mm_shuffle_ps(l, l, _MM_SHUFFLE(0, 0, 0, 0)),
                              _mm_shuffle_ps(r, r, _MM_SHUFFLE(0, 1, 2, 3)));
    const auto y = _mm_mul_ps(_mm_shuffle_ps(l, l, _MM_SHUFFLE(1, 1, 1, 1)),
                              _mm_shuffle_ps(r, r, _MM_SHUFFLE(1, 0, 3, 2)));
    const auto z = _mm_mul_ps(_mm_shuffle_ps(l, l, _MM_SHUFFLE(2, 2, 2, 2)),
                              _mm_shuffle_ps(r, r, _MM_SHUFFLE(2, 3, 0, 1)));
    const auto tx = _mm_add_ps(w, _mm_xor_ps(x, _mm_castsi128_ps(_mm_set_epi32(sign, 0, sign, 0))));
    const auto ty =
        _mm_add_ps(tx, _mm_xor_ps(y, _mm_castsi128_ps(_mm_set_epi32(sign, sign, 0, 0))));
    return HX_BIT_CAST(
        math::Quat,
        _mm_add_ps(ty, _mm_xor_ps(z, _mm_castsi128_ps(_mm_set_epi32(sign, 0, 0, sign)))));
#else
    return a * b;
#endif
}

}
