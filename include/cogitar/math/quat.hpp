#pragma once

#include "cogitar/base/types.hpp"
#include "cogitar/math/vec.hpp"

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(HX_SIMD_FORCE_SCALAR)
#include <xmmintrin.h>
#endif

namespace hx::math {

struct Quat {
    f32 x, y, z, w;
    friend constexpr bool operator==(Quat, Quat) noexcept = default;
};

static_assert(sizeof(Quat) == 16);

inline constexpr Quat quat_identity{.x = 0.0f, .y = 0.0f, .z = 0.0f, .w = 1.0f};

inline constexpr f32 unit_axis_tolerance = 1e-5f;
// Allow for axis tolerance and rounding in trigonometry and multiplication.
inline constexpr f32 unit_quat_tolerance = 2.0f * unit_axis_tolerance + 8.0f * 0x1p-23f;
static_assert(unit_quat_tolerance > 2.0f * unit_axis_tolerance);

[[nodiscard]] Quat quat_from_axis_angle(Vec3 unit_axis, f32 angle_rad) noexcept;

namespace detail {

[[nodiscard]] constexpr Quat quat_product_scalar(Quat a, Quat b) noexcept {
    const f32 w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z;
    const f32 x = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y;
    const f32 y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x;
    const f32 z = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w;
    return Quat{.x = x, .y = y, .z = z, .w = w};
}

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(HX_SIMD_FORCE_SCALAR)
[[nodiscard]] HX_FORCE_INLINE __m128 quat_term(__m128 a, __m128 b) noexcept {
    __m128 product = _mm_mul_ps(a, b);
#if defined(__GNUC__) || defined(__clang__)
    // As for matrix products, contraction in the caller must not change the rounding.
    __asm__("" : "+x"(product));
#endif
    return product;
}

[[nodiscard]] HX_FORCE_INLINE Quat quat_product_x86(Quat a, Quat b) noexcept {
    const auto r = HX_BIT_CAST(__m128, b);
    const auto w = quat_term(_mm_set1_ps(a.w), r);
    const auto x = quat_term(_mm_set1_ps(a.x), _mm_shuffle_ps(r, r, _MM_SHUFFLE(0, 1, 2, 3)));
    const auto y = quat_term(_mm_set1_ps(a.y), _mm_shuffle_ps(r, r, _MM_SHUFFLE(1, 0, 3, 2)));
    const auto z = quat_term(_mm_set1_ps(a.z), _mm_shuffle_ps(r, r, _MM_SHUFFLE(2, 3, 0, 1)));
    // Flip only the subtrahends, so each lane still accumulates in w, x, y, z order.
    const auto wx = _mm_add_ps(w, _mm_xor_ps(x, _mm_setr_ps(0, -0.0f, 0, -0.0f)));
    const auto wxy = _mm_add_ps(wx, _mm_xor_ps(y, _mm_setr_ps(0, 0, -0.0f, -0.0f)));
    const auto result = _mm_add_ps(wxy, _mm_xor_ps(z, _mm_setr_ps(-0.0f, 0, 0, -0.0f)));
    // XOR would also flip the sign of a NaN product.
    if (HX_EXPECT(_mm_movemask_ps(_mm_cmpunord_ps(result, result)) != 0, 0)) {
        return quat_product_scalar(a, b);
    }
    return HX_BIT_CAST(Quat, result);
}
#endif

}

[[nodiscard]] HX_FORCE_INLINE constexpr Quat operator*(Quat a, Quat b) noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(HX_SIMD_FORCE_SCALAR)
    if !consteval {
        return detail::quat_product_x86(a, b);
    }
#endif
    return detail::quat_product_scalar(a, b);
}

[[nodiscard]] constexpr Quat conjugate(Quat q) noexcept {
    return Quat{.x = -q.x, .y = -q.y, .z = -q.z, .w = q.w};
}

[[nodiscard]] constexpr f32 dot(Quat a, Quat b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

[[nodiscard]] f32 length(Quat q) noexcept;
[[nodiscard]] Quat normalize(Quat q) noexcept;
[[nodiscard]] Quat inverse(Quat q) noexcept;

[[nodiscard]] constexpr Vec3 rotate(Quat unit_q, Vec3 v) noexcept {
    const Vec3 u{.x = unit_q.x, .y = unit_q.y, .z = unit_q.z};
    const Vec3 t = cross(u, v) * 2.0f;
    return v + t * unit_q.w + cross(u, t);
}

[[nodiscard]] Quat nlerp(Quat a, Quat b, f32 t) noexcept;

// Shortest arc on S³; unit inputs yield a unit result; t must lie in [0, 1] (values outside can
// yield NaN). At t = 0 or t = 1 the result matches the corresponding endpoint rotation, not
// necessarily identical quaternion components. When 1 - dot(a, b) is at or below
// slerp_near_parallel_one_minus_dot (after the hemisphere flip), sin(omega) is too small for a
// stable ratio and the result comes from normalizing the linear blend instead (see Jolt Physics
// v5.7.0 Jolt/Math/Quat.inl Quat::SLERP, DirectXMath DirectXMathMisc.inl, GLM 1.0.1
// ext/quaternion_common.inl). At zero dot (180 degrees), the stored signs choose the arc;
// transform slerp instead breaks the tie independently of key sign.
inline constexpr f32 slerp_near_parallel_one_minus_dot = 1.0e-4f;
[[nodiscard]] Quat slerp(Quat unit_a, Quat unit_b, f32 t) noexcept;

[[nodiscard]] bool is_finite(Quat q) noexcept;

}
