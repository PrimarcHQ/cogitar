#pragma once

#include "cogitar/base/assert.hpp"
#include "cogitar/base/config.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/mat3x4.hpp"
#include "cogitar/math/vec.hpp"

#if defined(HX_USE_NEON)
#include <arm_neon.h>
#elif defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
#include <xmmintrin.h>
#endif

// Consumer flags such as -ffp-contract=fast fuse products across inlined code, and Clang then
// ignores contract pragmas, so only an opaque barrier keeps an inline product unfused.
#if (defined(HX_USE_NEON) || (defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR))) && \
    (defined(__GNUC__) || defined(__clang__))
#define HX_MATRIX_INLINE_UNFUSED
#if defined(HX_USE_NEON)
#define HX_MATRIX_UNFUSED_BARRIER(value) __asm__("" : "+w"(value))
#else
#define HX_MATRIX_UNFUSED_BARRIER(value) __asm__("" : "+x"(value))
#endif
#else
#define HX_MATRIX_UNFUSED_BARRIER(value) static_cast<void>(value)
#endif

namespace hx::math {

struct Mat4x4 {
    // The fixed layout is shared by SIMD and graphics code.
    Vec4 columns[4];
};

static_assert(sizeof(Quat) == 16 && sizeof(Mat3x4) == 48 && sizeof(Mat4x4) == 64);

inline constexpr Mat4x4 mat4x4_identity{{{.x = 1, .y = 0, .z = 0, .w = 0},
                                         {.x = 0, .y = 1, .z = 0, .w = 0},
                                         {.x = 0, .y = 0, .z = 1, .w = 0},
                                         {.x = 0, .y = 0, .z = 0, .w = 1}}};

namespace detail {

[[nodiscard]] constexpr Vec4 matrix_times_vec4_scalar(const Mat4x4& m, Vec4 v) noexcept {
    return m.columns[0] * v.x + m.columns[1] * v.y + m.columns[2] * v.z + m.columns[3] * v.w;
}

}

namespace detail {

[[nodiscard]] constexpr Mat4x4 matrix_multiply_scalar(const Mat4x4& a, const Mat4x4& b) noexcept {
    return Mat4x4{{matrix_times_vec4_scalar(a, b.columns[0]),
                   matrix_times_vec4_scalar(a, b.columns[1]),
                   matrix_times_vec4_scalar(a, b.columns[2]),
                   matrix_times_vec4_scalar(a, b.columns[3])}};
}

#if defined(HX_USE_NEON)
template <int lane>
[[nodiscard]] HX_FORCE_INLINE float32x4_t matrix_product_neon(float32x4_t column,
                                                             float32x4_t scales) noexcept {
    float32x4_t product = vmulq_laneq_f32(column, scales, lane);
    HX_MATRIX_UNFUSED_BARRIER(product);
    return product;
}

[[nodiscard]] HX_FORCE_INLINE Vec4 matrix_multiply_neon_column(float32x4_t a0, float32x4_t a1,
                                                              float32x4_t a2, float32x4_t a3,
                                                              const Vec4& column) noexcept {
    // The scalar path's order, unfused, keeps its bits.
    const float32x4_t b = HX_BIT_CAST(float32x4_t, column);
    const float32x4_t first =
        vaddq_f32(matrix_product_neon<0>(a0, b), matrix_product_neon<1>(a1, b));
    const float32x4_t second = vaddq_f32(first, matrix_product_neon<2>(a2, b));
    return HX_BIT_CAST(Vec4, vaddq_f32(second, matrix_product_neon<3>(a3, b)));
}

[[nodiscard]] HX_FORCE_INLINE Mat4x4 matrix_multiply_neon(const Mat4x4& a,
                                                        const Mat4x4& b) noexcept {
    // Whole-column loads allow lane multiplies without broadcasts or scalar gathers.
    const float32x4_t a0 = HX_BIT_CAST(float32x4_t, a.columns[0]);
    const float32x4_t a1 = HX_BIT_CAST(float32x4_t, a.columns[1]);
    const float32x4_t a2 = HX_BIT_CAST(float32x4_t, a.columns[2]);
    const float32x4_t a3 = HX_BIT_CAST(float32x4_t, a.columns[3]);
    return Mat4x4{{matrix_multiply_neon_column(a0, a1, a2, a3, b.columns[0]),
                   matrix_multiply_neon_column(a0, a1, a2, a3, b.columns[1]),
                   matrix_multiply_neon_column(a0, a1, a2, a3, b.columns[2]),
                   matrix_multiply_neon_column(a0, a1, a2, a3, b.columns[3])}};
}
#elif defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
[[nodiscard]] HX_FORCE_INLINE __m128 matrix_product_x86(__m128 column, f32 scale) noexcept {
    // Broadcasting from memory lets AVX builds load the lane with vbroadcastss instead of
    // spending a shuffle on it.
    __m128 product = _mm_mul_ps(column, _mm_set1_ps(scale));
    HX_MATRIX_UNFUSED_BARRIER(product);
    return product;
}

[[nodiscard]] HX_FORCE_INLINE Vec4 matrix_multiply_x86_column(__m128 a0, __m128 a1, __m128 a2,
                                                             __m128 a3,
                                                             const Vec4& column) noexcept {
    // The scalar path's order, unfused, keeps its bits.
    const __m128 first =
        _mm_add_ps(matrix_product_x86(a0, column.x), matrix_product_x86(a1, column.y));
    const __m128 second = _mm_add_ps(first, matrix_product_x86(a2, column.z));
    return HX_BIT_CAST(Vec4, _mm_add_ps(second, matrix_product_x86(a3, column.w)));
}

[[nodiscard]] HX_FORCE_INLINE Mat4x4 matrix_multiply_x86(const Mat4x4& a,
                                                       const Mat4x4& b) noexcept {
    const __m128 a0 = HX_BIT_CAST(__m128, a.columns[0]);
    const __m128 a1 = HX_BIT_CAST(__m128, a.columns[1]);
    const __m128 a2 = HX_BIT_CAST(__m128, a.columns[2]);
    const __m128 a3 = HX_BIT_CAST(__m128, a.columns[3]);
    return Mat4x4{{matrix_multiply_x86_column(a0, a1, a2, a3, b.columns[0]),
                   matrix_multiply_x86_column(a0, a1, a2, a3, b.columns[1]),
                   matrix_multiply_x86_column(a0, a1, a2, a3, b.columns[2]),
                   matrix_multiply_x86_column(a0, a1, a2, a3, b.columns[3])}};
}
#endif

// The library builds these without contraction, so they stay unfused whatever the caller's flags.
[[nodiscard]] Mat4x4 matrix_multiply_unfused(const Mat4x4& a, const Mat4x4& b) noexcept;
[[nodiscard]] Vec4 matrix_times_vec4_unfused(const Mat4x4& m, Vec4 v) noexcept;

}

[[nodiscard]] HX_FORCE_INLINE constexpr Vec4 operator*(const Mat4x4& m, Vec4 v) noexcept {
    if consteval {
        return detail::matrix_times_vec4_scalar(m, v);
    } else {
#if defined(HX_MATRIX_INLINE_UNFUSED) && defined(HX_USE_NEON)
        return detail::matrix_multiply_neon_column(
            HX_BIT_CAST(float32x4_t, m.columns[0]), HX_BIT_CAST(float32x4_t, m.columns[1]),
            HX_BIT_CAST(float32x4_t, m.columns[2]), HX_BIT_CAST(float32x4_t, m.columns[3]), v);
#elif defined(HX_MATRIX_INLINE_UNFUSED)
        return detail::matrix_multiply_x86_column(
            HX_BIT_CAST(__m128, m.columns[0]), HX_BIT_CAST(__m128, m.columns[1]),
            HX_BIT_CAST(__m128, m.columns[2]), HX_BIT_CAST(__m128, m.columns[3]), v);
#else
        return detail::matrix_times_vec4_unfused(m, v);
#endif
    }
}

// COGITAR_FORCE_TIER never changes this operator*. On arm64 it also picks the
// multiply_dispatched simulation kernel; on x86 every tier would round alike, so simulation
// products always come here.
#if defined(HX_USE_NEON)
[[nodiscard]] HX_FORCE_INLINE constexpr Mat4x4 operator*(const Mat4x4& a,
                                                         const Mat4x4& b) noexcept {
    if consteval {
        return detail::matrix_multiply_scalar(a, b);
    } else {
        return detail::matrix_multiply_neon(a, b);
    }
}
#else
// Left to the compiler, the scalar product stays out of line, vectorises two lanes at a time and
// fuses under the caller's contraction flags.
[[nodiscard]] HX_FORCE_INLINE constexpr Mat4x4 operator*(const Mat4x4& a,
                                                         const Mat4x4& b) noexcept {
    if consteval {
        return detail::matrix_multiply_scalar(a, b);
    } else {
#if defined(HX_MATRIX_INLINE_UNFUSED)
        return detail::matrix_multiply_x86(a, b);
#else
        return detail::matrix_multiply_unfused(a, b);
#endif
    }
}
#endif

[[nodiscard]] constexpr f32 element(const Mat4x4& m, u32 row, u32 column) noexcept {
    HX_CHECK(row < 4);
    HX_CHECK(column < 4);
    const Vec4& c = m.columns[column];
    switch (row) {
    case 0:
        return c.x;
    case 1:
        return c.y;
    case 2:
        return c.z;
    default:
        return c.w;
    }
}

[[nodiscard]] constexpr Mat4x4 transpose_layout(const Mat4x4& m) noexcept {
    return Mat4x4{{{.x = m.columns[0].x,
                    .y = m.columns[1].x,
                    .z = m.columns[2].x,
                    .w = m.columns[3].x},
                   {.x = m.columns[0].y,
                    .y = m.columns[1].y,
                    .z = m.columns[2].y,
                    .w = m.columns[3].y},
                   {.x = m.columns[0].z,
                    .y = m.columns[1].z,
                    .z = m.columns[2].z,
                    .w = m.columns[3].z},
                   {.x = m.columns[0].w,
                    .y = m.columns[1].w,
                    .z = m.columns[2].w,
                    .w = m.columns[3].w}}};
}

[[nodiscard]] constexpr Mat4x4 transpose(const Mat4x4& m) noexcept {
    return transpose_layout(m);
}

[[nodiscard]] constexpr Mat4x4 extend(const Mat3x4& m) noexcept {
    return Mat4x4{{extend(m.columns[0], 0.0f), extend(m.columns[1], 0.0f),
                   extend(m.columns[2], 0.0f), extend(m.columns[3], 1.0f)}};
}

[[nodiscard]] f32 determinant(const Mat4x4& m) noexcept;
// Cofactors times one reciprocal of the determinant, bit-identical on every backend. The error
// grows with the condition number and has no fixed bound: over the tests' 10^5 diagonally dominant
// samples the worst element error measured 6.87 * 2^-24 of the largest exact element, but a nearly
// singular dominant matrix exceeds 2^11 times that. Traps unless determinant(m) is finite and
// non-zero, and unless every result is finite, so an input whose 1/det overflows (such as
// 2^-37 * identity) traps even when its inverse is representable.
[[nodiscard]] Mat4x4 inverse(const Mat4x4& m) noexcept;

}
