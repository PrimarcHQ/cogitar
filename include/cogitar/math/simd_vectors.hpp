#pragma once

#include "cogitar/base/config.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/vec.hpp"

#if defined(HX_USE_SSE4_2)
#include <immintrin.h>
#endif

namespace hx::simd {

struct UVec4 {
    u32 x, y, z, w;
    friend constexpr bool operator==(UVec4, UVec4) noexcept = default;
};

static_assert(sizeof(UVec4) == 16);

struct Vec2d {
    f64 x, y;
};

static_assert(sizeof(Vec2d) == 16);

// Fixed evaluation order keeps SIMD and scalar replays identical.
[[nodiscard]] math::Vec4 asin(math::Vec4 x) noexcept;
[[nodiscard]] Vec2d asin(Vec2d x) noexcept;
[[nodiscard]] math::Vec4 acos(math::Vec4 x) noexcept;
[[nodiscard]] Vec2d acos(Vec2d x) noexcept;
[[nodiscard]] math::Vec4 atan(math::Vec4 x) noexcept;
[[nodiscard]] Vec2d atan(Vec2d x) noexcept;
[[nodiscard]] math::Vec4 atan2(math::Vec4 y, math::Vec4 x) noexcept;
[[nodiscard]] Vec2d atan2(Vec2d y, Vec2d x) noexcept;

inline namespace HX_SIMD_VALUE_NAMESPACE {
namespace vector_detail {

#if defined(HX_USE_SSE4_2)
[[nodiscard]] HX_FORCE_INLINE math::Vec4 select_ordered(__m128 a, __m128 b, __m128 mask) noexcept {
    // The shift prevents the compiler replacing the blend with MINPS or MAXPS.
    const auto signs = _mm_slli_epi64(_mm_castps_si128(mask), 1);
    return HX_BIT_CAST(math::Vec4, _mm_blendv_ps(a, b, _mm_castsi128_ps(signs)));
}
#endif

}

[[nodiscard]] HX_FORCE_INLINE math::Vec4 min(math::Vec4 a, math::Vec4 b) noexcept {
#if defined(HX_USE_SSE4_2)
    const auto x = HX_BIT_CAST(__m128, a);
    const auto y = HX_BIT_CAST(__m128, b);
    return vector_detail::select_ordered(x, y, _mm_cmplt_ps(y, x));
#else
    return math::min(a, b);
#endif
}

[[nodiscard]] HX_FORCE_INLINE math::Vec4 max(math::Vec4 a, math::Vec4 b) noexcept {
#if defined(HX_USE_SSE4_2)
    const auto x = HX_BIT_CAST(__m128, a);
    const auto y = HX_BIT_CAST(__m128, b);
    return vector_detail::select_ordered(x, y, _mm_cmplt_ps(x, y));
#else
    return math::max(a, b);
#endif
}

[[nodiscard]] HX_FORCE_INLINE UVec4 add(UVec4 a, UVec4 b) noexcept {
#if defined(HX_USE_SSE4_2)
    return HX_BIT_CAST(
        UVec4, _mm_add_epi32(HX_BIT_CAST(__m128i, a), HX_BIT_CAST(__m128i, b)));
#else
    return {.x = a.x + b.x, .y = a.y + b.y, .z = a.z + b.z, .w = a.w + b.w};
#endif
}

#if defined(HX_SIMD_VALUE_COPY) && defined(HX_USE_AVX2)
// A standalone witness keeps the FMA selection test independent of performance-qualified kernels.
[[nodiscard]] HX_FORCE_INLINE math::Vec4 fused_witness(math::Vec4 a, math::Vec4 b,
                                                       math::Vec4 c) noexcept {
    return HX_BIT_CAST(math::Vec4, _mm_fmadd_ps(HX_BIT_CAST(__m128, a),
                                                       HX_BIT_CAST(__m128, b),
                                                       HX_BIT_CAST(__m128, c)));
}
#endif

}

}
