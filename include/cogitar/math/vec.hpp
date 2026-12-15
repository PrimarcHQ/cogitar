#pragma once

#include "cogitar/base/assert.hpp"
#include "cogitar/base/config.hpp"
#include "cogitar/base/types.hpp"

#include <cmath>
#include <type_traits>

#if defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
#include <xmmintrin.h>
#endif

namespace hx::math {

struct Vec2 {
    f32 x, y;
    friend constexpr bool operator==(Vec2, Vec2) noexcept = default;
};

struct Vec3 {
    f32 x, y, z;
    friend constexpr bool operator==(Vec3, Vec3) noexcept = default;
};

struct Vec4 {
    f32 x, y, z, w;
    friend constexpr bool operator==(Vec4, Vec4) noexcept = default;
};

static_assert(sizeof(Vec2) == 8 && sizeof(Vec3) == 12 && sizeof(Vec4) == 16);

template <class V>
concept FloatVector = std::is_same_v<V, Vec2> || std::is_same_v<V, Vec3> || std::is_same_v<V, Vec4>;

namespace detail {

template <FloatVector V, class F>
constexpr V map1(V a, F f) noexcept {
    if constexpr (std::is_same_v<V, Vec2>) {
        return V{f(a.x), f(a.y)};
    } else if constexpr (std::is_same_v<V, Vec3>) {
        return V{f(a.x), f(a.y), f(a.z)};
    } else {
        return V{f(a.x), f(a.y), f(a.z), f(a.w)};
    }
}

template <FloatVector V, class F>
constexpr V map2(V a, V b, F f) noexcept {
    if constexpr (std::is_same_v<V, Vec2>) {
        return V{f(a.x, b.x), f(a.y, b.y)};
    } else if constexpr (std::is_same_v<V, Vec3>) {
        return V{f(a.x, b.x), f(a.y, b.y), f(a.z, b.z)};
    } else {
        return V{f(a.x, b.x), f(a.y, b.y), f(a.z, b.z), f(a.w, b.w)};
    }
}

template <FloatVector V, class F>
constexpr bool all_of_lanes(V a, V b, F f) noexcept {
    if constexpr (std::is_same_v<V, Vec2>) {
        return f(a.x, b.x) && f(a.y, b.y);
    } else if constexpr (std::is_same_v<V, Vec3>) {
        return f(a.x, b.x) && f(a.y, b.y) && f(a.z, b.z);
    } else {
        return f(a.x, b.x) && f(a.y, b.y) && f(a.z, b.z) && f(a.w, b.w);
    }
}

constexpr u32 f32_sign_clear_mask = 0x7FFFFFFFu;

// Match the SIMD sign mask for negative zero and NaNs.
constexpr f32 abs_f32(f32 v) noexcept {
    return HX_BIT_CAST(f32, HX_BIT_CAST(u32, v) & f32_sign_clear_mask);
}

}

template <FloatVector V>
[[nodiscard]] constexpr V operator+(V a, V b) noexcept {
    return detail::map2(a, b, [](f32 l, f32 r) { return l + r; });
}

template <FloatVector V>
[[nodiscard]] constexpr V operator-(V a, V b) noexcept {
    return detail::map2(a, b, [](f32 l, f32 r) { return l - r; });
}

template <FloatVector V>
[[nodiscard]] constexpr V operator-(V a) noexcept {
    return detail::map1(a, [](f32 l) { return -l; });
}

template <FloatVector V>
[[nodiscard]] constexpr V operator*(V a, V b) noexcept {
    return detail::map2(a, b, [](f32 l, f32 r) { return l * r; });
}

template <FloatVector V>
[[nodiscard]] constexpr V operator/(V a, V b) noexcept {
    return detail::map2(a, b, [](f32 l, f32 r) { return l / r; });
}

template <FloatVector V>
[[nodiscard]] constexpr V operator*(V a, f32 s) noexcept {
    return detail::map1(a, [s](f32 l) { return l * s; });
}

template <FloatVector V>
[[nodiscard]] constexpr V operator*(f32 s, V a) noexcept {
    return detail::map1(a, [s](f32 l) { return s * l; });
}

template <FloatVector V>
[[nodiscard]] constexpr V operator/(V a, f32 s) noexcept {
    return detail::map1(a, [s](f32 l) { return l / s; });
}

template <FloatVector V>
constexpr V& operator+=(V& a, V b) noexcept {
    a = a + b;
    return a;
}

template <FloatVector V>
constexpr V& operator-=(V& a, V b) noexcept {
    a = a - b;
    return a;
}

template <FloatVector V>
constexpr V& operator*=(V& a, f32 s) noexcept {
    a = a * s;
    return a;
}

template <FloatVector V>
[[nodiscard]] constexpr f32 dot(V a, V b) noexcept {
    if constexpr (std::is_same_v<V, Vec2>) {
        return a.x * b.x + a.y * b.y;
    } else if constexpr (std::is_same_v<V, Vec3>) {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    } else {
#if defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
        if !consteval {
            const __m128 p = _mm_mul_ps(_mm_loadu_ps(&a.x), _mm_loadu_ps(&b.x));
            const __m128 p01 = _mm_add_ss(p, _mm_shuffle_ps(p, p, _MM_SHUFFLE(1, 1, 1, 1)));
            const __m128 hi = _mm_movehl_ps(p, p);
            const __m128 p012 = _mm_add_ss(p01, hi);
            return _mm_cvtss_f32(_mm_add_ss(p012, _mm_shuffle_ps(hi, hi, _MM_SHUFFLE(1, 1, 1, 1))));
        }
#endif
        return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
}

template <FloatVector V>
[[nodiscard]] constexpr f32 length_squared(V a) noexcept {
    return dot(a, a);
}

template <FloatVector V>
[[nodiscard]] inline f32 length(V a) noexcept {
    return std::sqrt(length_squared(a));
}

template <FloatVector V>
[[nodiscard]] inline V normalize(V a) noexcept {
    const f32 length_value = length(a);
    HX_ASSERT(std::isfinite(length_value));
    HX_ASSERT(length_value > 0.0f);
#if defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
    if constexpr (std::is_same_v<V, Vec3>) {
        // A single packed divide retains the three quotients, unlike a shared reciprocal.
        const auto xyz = _mm_setr_ps(a.x, a.y, a.z, 0.0f);
        const auto result = HX_BIT_CAST(Vec4, _mm_div_ps(xyz, _mm_set1_ps(length_value)));
        return {result.x, result.y, result.z};
    } else if constexpr (std::is_same_v<V, Vec4>) {
        return HX_BIT_CAST(Vec4, _mm_div_ps(_mm_loadu_ps(&a.x), _mm_set1_ps(length_value)));
    }
#endif
    return a / length_value;
}

template <FloatVector V>
[[nodiscard]] constexpr V min(V a, V b) noexcept {
    return detail::map2(a, b, [](f32 l, f32 r) { return r < l ? r : l; });
}

template <FloatVector V>
[[nodiscard]] constexpr V max(V a, V b) noexcept {
    return detail::map2(a, b, [](f32 l, f32 r) { return l < r ? r : l; });
}

template <FloatVector V>
[[nodiscard]] constexpr V abs(V a) noexcept {
    return detail::map1(a, detail::abs_f32);
}

template <FloatVector V>
[[nodiscard]] constexpr V lerp(V a, V b, f32 t) noexcept {
    return a + (b - a) * t;
}

template <FloatVector V>
[[nodiscard]] inline bool is_finite(V a) noexcept {
    return detail::all_of_lanes(a, a, [](f32 l, f32) { return std::isfinite(l); });
}

template <FloatVector V>
[[nodiscard]] constexpr bool nearly_equal(V a, V b, f32 tolerance) noexcept {
    return detail::all_of_lanes(
        a, b, [tolerance](f32 l, f32 r) { return detail::abs_f32(l - r) <= tolerance; });
}

[[nodiscard]] constexpr Vec3 cross(Vec3 a, Vec3 b) noexcept {
#if defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
    if !consteval {
        const __m128 va = _mm_setr_ps(a.x, a.y, a.z, 0.0f);
        const __m128 vb = _mm_setr_ps(b.x, b.y, b.z, 0.0f);
        const __m128 a_yzx = _mm_shuffle_ps(va, va, _MM_SHUFFLE(3, 0, 2, 1));
        const __m128 b_yzx = _mm_shuffle_ps(vb, vb, _MM_SHUFFLE(3, 0, 2, 1));
        __m128 p1 = _mm_mul_ps(va, b_yzx);
        __m128 p2 = _mm_mul_ps(a_yzx, vb);
#if (defined(__GNUC__) || defined(__clang__)) && !defined(HX_FP_CONTRACT_OFF)
        // Keep both products rounded before subtraction even in contracting consumers.
        __asm__("" : "+x"(p1), "+x"(p2));
#endif
        const __m128 diff = _mm_sub_ps(p1, p2);
        const auto res = HX_BIT_CAST(Vec4, _mm_shuffle_ps(diff, diff, _MM_SHUFFLE(3, 0, 2, 1)));
        return {.x = res.x, .y = res.y, .z = res.z};
    }
#endif
    return Vec3{.x = a.y * b.z - a.z * b.y, .y = a.z * b.x - a.x * b.z, .z = a.x * b.y - a.y * b.x};
}

[[nodiscard]] constexpr Vec4 extend(Vec3 v, f32 w) noexcept {
    return Vec4{.x = v.x, .y = v.y, .z = v.z, .w = w};
}

[[nodiscard]] constexpr Vec3 truncate(Vec4 v) noexcept {
    return Vec3{.x = v.x, .y = v.y, .z = v.z};
}

}
