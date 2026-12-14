#pragma once

#include "cogitar/base/config.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/vec.hpp"

#if defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
#include <xmmintrin.h>
#if defined(__SSE4_1__)
#include <smmintrin.h>
#elif defined(__SSE3__)
#include <pmmintrin.h>
#endif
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

namespace detail {

struct QuatSinCosF32 {
    f32 sine;
    f32 cosine;
};

[[nodiscard]] QuatSinCosF32 quat_sincos_f32(f32 half_angle_rad) noexcept;
[[noreturn]] void quat_assert_unit_axis() noexcept;

}

[[nodiscard]] HX_FORCE_INLINE Quat quat_from_axis_angle(Vec3 unit_axis, f32 angle_rad) noexcept {
#if HX_ASSERT_LEVEL >= 1
    // Exact squared-norm interval equivalent to is_finite(unit_axis) && |sqrt(s) - 1| <= 1e-5f.
    constexpr f32 unit_axis_sq_min = 0x1.fffd64p-1f;
    constexpr f32 unit_axis_sq_max = 0x1.00014ep+0f;
    const f32 len_sq = length_squared(unit_axis);
    if (HX_EXPECT(!(len_sq >= unit_axis_sq_min && len_sq <= unit_axis_sq_max), 0)) {
        detail::quat_assert_unit_axis();
    }
#endif
    const auto sc = detail::quat_sincos_f32(angle_rad * 0.5f);
    return Quat{.x = unit_axis.x * sc.sine,
                .y = unit_axis.y * sc.sine,
                .z = unit_axis.z * sc.sine,
                .w = sc.cosine};
}

namespace detail {

[[nodiscard]] constexpr Quat quat_product_scalar(Quat a, Quat b) noexcept {
    const f32 w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z;
    const f32 x = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y;
    const f32 y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x;
    const f32 z = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w;
    return Quat{.x = x, .y = y, .z = z, .w = w};
}

#if defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
[[nodiscard]] HX_FORCE_INLINE __m128 quat_term(__m128 a, __m128 b) noexcept {
    __m128 product = _mm_mul_ps(a, b);
#if defined(__GNUC__) || defined(__clang__)
    // As for matrix products, contraction in the caller must not change the rounding.
    __asm__("" : "+x"(product));
#endif
    return product;
}

[[nodiscard]] HX_FORCE_INLINE Quat quat_product_x86(Quat a, Quat b) noexcept {
    const auto l = HX_BIT_CAST(__m128, a);
    const auto r = HX_BIT_CAST(__m128, b);
#if defined(__SSE4_1__)
    // Reuse the two permutations of r across (w, z) and (x, y) while addsub_ps and blend_ps
    // accumulate in exact w, x, y, z order and preserve IEEE NaN signs without a check branch.
    const auto r_yxwz = _mm_shuffle_ps(r, r, _MM_SHUFFLE(2, 3, 0, 1));
    const auto r_zwxy = _mm_shuffle_ps(r, r, _MM_SHUFFLE(1, 0, 3, 2));
    const auto w1 = quat_term(_mm_shuffle_ps(l, l, _MM_SHUFFLE(3, 3, 3, 3)), r_yxwz);
    const auto x1 = quat_term(_mm_shuffle_ps(l, l, _MM_SHUFFLE(0, 0, 0, 0)), r_zwxy);
    const auto wx = _mm_addsub_ps(w1, x1);
    const auto wx_xyzw = _mm_shuffle_ps(wx, wx, _MM_SHUFFLE(2, 3, 0, 1));
    const auto y = quat_term(_mm_shuffle_ps(l, l, _MM_SHUFFLE(1, 1, 1, 1)), r_zwxy);
    const auto z = quat_term(_mm_shuffle_ps(l, l, _MM_SHUFFLE(2, 2, 2, 2)), r_yxwz);
    const auto wxy = _mm_blend_ps(_mm_add_ps(wx_xyzw, y), _mm_sub_ps(wx_xyzw, y), 0b1100);
    const auto res = _mm_blend_ps(_mm_add_ps(wxy, z), _mm_sub_ps(wxy, z), 0b1001);
    return HX_BIT_CAST(Quat, res);
#elif defined(__SSE3__)
    // Three addsub_ps instructions accumulate every lane in exact w, x, y, z order while
    // preserving IEEE NaN signs without sign-mask XORs or a NaN check branch.
    const auto w1 = quat_term(_mm_shuffle_ps(l, l, _MM_SHUFFLE(3, 3, 3, 3)),
                              _mm_shuffle_ps(r, r, _MM_SHUFFLE(2, 3, 0, 1)));
    const auto x1 = quat_term(_mm_shuffle_ps(l, l, _MM_SHUFFLE(0, 0, 0, 0)),
                              _mm_shuffle_ps(r, r, _MM_SHUFFLE(1, 0, 3, 2)));
    const auto wx = _mm_addsub_ps(w1, x1);
    const auto y2 = quat_term(_mm_shuffle_ps(l, l, _MM_SHUFFLE(1, 1, 1, 1)),
                              _mm_shuffle_ps(r, r, _MM_SHUFFLE(2, 0, 3, 1)));
    const auto wxy = _mm_addsub_ps(_mm_shuffle_ps(wx, wx, _MM_SHUFFLE(1, 3, 0, 2)), y2);
    const auto z3 = quat_term(_mm_shuffle_ps(l, l, _MM_SHUFFLE(2, 2, 2, 2)),
                              _mm_shuffle_ps(r, r, _MM_SHUFFLE(3, 1, 0, 2)));
    const auto res = _mm_addsub_ps(_mm_shuffle_ps(wxy, wxy, _MM_SHUFFLE(2, 3, 1, 0)), z3);
    return HX_BIT_CAST(Quat, _mm_shuffle_ps(res, res, _MM_SHUFFLE(0, 3, 1, 2)));
#else
    const auto w = quat_term(_mm_shuffle_ps(l, l, _MM_SHUFFLE(3, 3, 3, 3)), r);
    const auto x = quat_term(_mm_shuffle_ps(l, l, _MM_SHUFFLE(0, 0, 0, 0)),
                             _mm_shuffle_ps(r, r, _MM_SHUFFLE(0, 1, 2, 3)));
    const auto y = quat_term(_mm_shuffle_ps(l, l, _MM_SHUFFLE(1, 1, 1, 1)),
                             _mm_shuffle_ps(r, r, _MM_SHUFFLE(1, 0, 3, 2)));
    const auto z = quat_term(_mm_shuffle_ps(l, l, _MM_SHUFFLE(2, 2, 2, 2)),
                             _mm_shuffle_ps(r, r, _MM_SHUFFLE(2, 3, 0, 1)));
    // Flip only the subtrahends, so each lane still accumulates in w, x, y, z order.
    const auto wx = _mm_add_ps(w, _mm_xor_ps(x, _mm_setr_ps(0, -0.0f, 0, -0.0f)));
    const auto wxy = _mm_add_ps(wx, _mm_xor_ps(y, _mm_setr_ps(0, 0, -0.0f, -0.0f)));
    const auto result = _mm_add_ps(wxy, _mm_xor_ps(z, _mm_setr_ps(-0.0f, 0, 0, -0.0f)));
    // XOR would also flip the sign of a NaN product.
    if (HX_EXPECT(_mm_movemask_ps(_mm_cmpunord_ps(result, result)) != 0, 0)) {
        return quat_product_scalar(a, b);
    }
    return HX_BIT_CAST(Quat, result);
#endif
}

[[nodiscard]] HX_FORCE_INLINE Vec3 quat_rotate_x86(Quat unit_q, Vec3 v) noexcept {
    const auto q = HX_BIT_CAST(__m128, unit_q);
    const auto vv = _mm_setr_ps(v.x, v.y, v.z, 0.0f);
    const auto q_yzx = _mm_shuffle_ps(q, q, _MM_SHUFFLE(3, 0, 2, 1));
    const auto v_yzx = _mm_shuffle_ps(vv, vv, _MM_SHUFFLE(3, 0, 2, 1));
    const auto d1 = _mm_sub_ps(quat_term(q, v_yzx), quat_term(q_yzx, vv));
    const auto c1 = _mm_shuffle_ps(d1, d1, _MM_SHUFFLE(3, 0, 2, 1));
    const auto t = _mm_add_ps(c1, c1);
    const auto t_yzx = _mm_shuffle_ps(t, t, _MM_SHUFFLE(3, 0, 2, 1));
    const auto d2 = _mm_sub_ps(quat_term(q, t_yzx), quat_term(q_yzx, t));
    const auto c2 = _mm_shuffle_ps(d2, d2, _MM_SHUFFLE(3, 0, 2, 1));
    const auto qw = _mm_shuffle_ps(q, q, _MM_SHUFFLE(3, 3, 3, 3));
    const auto res = HX_BIT_CAST(Vec4, _mm_add_ps(_mm_add_ps(vv, quat_term(t, qw)), c2));
    return {.x = res.x, .y = res.y, .z = res.z};
}
#endif

}

[[nodiscard]] HX_FORCE_INLINE constexpr Quat operator*(Quat a, Quat b) noexcept {
#if defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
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
#if defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
    if !consteval {
        return detail::quat_rotate_x86(unit_q, v);
    }
#endif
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
