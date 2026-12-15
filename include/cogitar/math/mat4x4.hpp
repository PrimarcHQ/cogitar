#pragma once

#include "cogitar/base/assert.hpp"
#include "cogitar/base/config.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/mat3x4.hpp"
#include "cogitar/math/vec.hpp"

#include <limits>

#if defined(HX_USE_NEON)
#include <arm_neon.h>
#elif defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
#if defined(__AVX2__)
#include <immintrin.h>
#else
#include <emmintrin.h>
#endif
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
#if defined(__AVX2__)
    // Pair two columns per 256-bit register while keeping every product unfused and left-to-right.
    const auto prod2 = [](__m256 col, __m256 scale) noexcept {
        __m256 product = _mm256_mul_ps(col, scale);
        HX_MATRIX_UNFUSED_BARRIER(product);
        return product;
    };
    const __m256 a0 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(&a.columns[0]));
    const __m256 a1 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(&a.columns[1]));
    const __m256 a2 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(&a.columns[2]));
    const __m256 a3 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(&a.columns[3]));
    const auto pair = [&](const Vec4* cols) noexcept {
        const __m256 bv = _mm256_loadu_ps(&cols[0].x);
        const __m256 p0 = prod2(a0, _mm256_permute_ps(bv, _MM_SHUFFLE(0, 0, 0, 0)));
        const __m256 p1 = prod2(a1, _mm256_permute_ps(bv, _MM_SHUFFLE(1, 1, 1, 1)));
        const __m256 p2 = prod2(a2, _mm256_permute_ps(bv, _MM_SHUFFLE(2, 2, 2, 2)));
        const __m256 p3 = prod2(a3, _mm256_permute_ps(bv, _MM_SHUFFLE(3, 3, 3, 3)));
        return _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(p0, p1), p2), p3);
    };
    const __m256 lo = pair(&b.columns[0]);
    const __m256 hi = pair(&b.columns[2]);
    Mat4x4 out;
    _mm256_storeu_ps(&out.columns[0].x, lo);
    _mm256_storeu_ps(&out.columns[2].x, hi);
    return out;
#else
    const __m128 a0 = HX_BIT_CAST(__m128, a.columns[0]);
    const __m128 a1 = HX_BIT_CAST(__m128, a.columns[1]);
    const __m128 a2 = HX_BIT_CAST(__m128, a.columns[2]);
    const __m128 a3 = HX_BIT_CAST(__m128, a.columns[3]);
    return Mat4x4{{matrix_multiply_x86_column(a0, a1, a2, a3, b.columns[0]),
                   matrix_multiply_x86_column(a0, a1, a2, a3, b.columns[1]),
                   matrix_multiply_x86_column(a0, a1, a2, a3, b.columns[2]),
                   matrix_multiply_x86_column(a0, a1, a2, a3, b.columns[3])}};
#endif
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
#if defined(HX_USE_NEON)
    if !consteval {
        const float32x4_t c0 = HX_BIT_CAST(float32x4_t, m.columns[0]);
        const float32x4_t c1 = HX_BIT_CAST(float32x4_t, m.columns[1]);
        const float32x4_t c2 = HX_BIT_CAST(float32x4_t, m.columns[2]);
        const float32x4_t c3 = HX_BIT_CAST(float32x4_t, m.columns[3]);
        const float32x4_t t0 = vtrn1q_f32(c0, c1);
        const float32x4_t t1 = vtrn2q_f32(c0, c1);
        const float32x4_t t2 = vtrn1q_f32(c2, c3);
        const float32x4_t t3 = vtrn2q_f32(c2, c3);
        return Mat4x4{{HX_BIT_CAST(Vec4, vcombine_f32(vget_low_f32(t0), vget_low_f32(t2))),
                       HX_BIT_CAST(Vec4, vcombine_f32(vget_low_f32(t1), vget_low_f32(t3))),
                       HX_BIT_CAST(Vec4, vcombine_f32(vget_high_f32(t0), vget_high_f32(t2))),
                       HX_BIT_CAST(Vec4, vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)))}};
    }
#elif defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
    if !consteval {
#if defined(__AVX2__)
        const __m256 c01 = _mm256_loadu_ps(&m.columns[0].x);
        const __m256 c23 = _mm256_loadu_ps(&m.columns[2].x);
        const __m256 lo = _mm256_unpacklo_ps(c01, c23);
        const __m256 hi = _mm256_unpackhi_ps(c01, c23);
        const __m256 p0 = _mm256_permute2f128_ps(lo, hi, 0x20);
        const __m256 p1 = _mm256_permute2f128_ps(lo, hi, 0x31);
        const __m256 r02 = _mm256_unpacklo_ps(p0, p1);
        const __m256 r13 = _mm256_unpackhi_ps(p0, p1);
        Mat4x4 out;
        _mm_storeu_ps(&out.columns[0].x, _mm256_castps256_ps128(r02));
        _mm_storeu_ps(&out.columns[1].x, _mm256_castps256_ps128(r13));
        _mm_storeu_ps(&out.columns[2].x, _mm256_extractf128_ps(r02, 1));
        _mm_storeu_ps(&out.columns[3].x, _mm256_extractf128_ps(r13, 1));
        return out;
#else
        __m128 c0 = HX_BIT_CAST(__m128, m.columns[0]);
        __m128 c1 = HX_BIT_CAST(__m128, m.columns[1]);
        __m128 c2 = HX_BIT_CAST(__m128, m.columns[2]);
        __m128 c3 = HX_BIT_CAST(__m128, m.columns[3]);
        _MM_TRANSPOSE4_PS(c0, c1, c2, c3);
        return Mat4x4{{HX_BIT_CAST(Vec4, c0), HX_BIT_CAST(Vec4, c1),
                       HX_BIT_CAST(Vec4, c2), HX_BIT_CAST(Vec4, c3)}};
#endif
    }
#endif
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

namespace detail {

[[nodiscard]] Mat4x4 inverse_f32_unfused(const Mat4x4& m) noexcept;

#if defined(HX_MATRIX_INLINE_UNFUSED) && defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
[[gnu::noinline, gnu::cold]] [[nodiscard]] Mat4x4 inverse_f32_fallback(const Mat4x4& m) noexcept;

[[nodiscard]] HX_FORCE_INLINE __m128 inv_mul(__m128 a, __m128 b) noexcept {
    __m128 p = _mm_mul_ps(a, b);
    HX_MATRIX_UNFUSED_BARRIER(p);
    return p;
}

#if defined(__AVX2__)
[[nodiscard]] HX_FORCE_INLINE __m256 inv_mul256(__m256 a, __m256 b) noexcept {
    __m256 p = _mm256_mul_ps(a, b);
    HX_MATRIX_UNFUSED_BARRIER(p);
    return p;
}
#endif

[[nodiscard]] HX_FORCE_INLINE Mat4x4 inverse_x86_inline(const Mat4x4& m) noexcept {
#if defined(__AVX2__)
    const __m256 c01 = _mm256_loadu_ps(&m.columns[0].x);
    const __m256 c23 = _mm256_loadu_ps(&m.columns[2].x);
#if HX_ASSERT_LEVEL >= 1
    const __m256 sign_mask256 = _mm256_set1_ps(-0.0f);
    const __m256 abs_sum = _mm256_add_ps(_mm256_andnot_ps(sign_mask256, c01),
                                         _mm256_andnot_ps(sign_mask256, c23));
    const __m128 row_l1 = _mm_add_ps(_mm256_castps256_ps128(abs_sum),
                                     _mm256_extractf128_ps(abs_sum, 1));
    const __m128 prod2 = _mm_mul_ps(row_l1, _mm_movehl_ps(row_l1, row_l1));
    const __m128 row_prod = _mm_mul_ss(prod2, _mm_shuffle_ps(prod2, prod2, _MM_SHUFFLE(1, 1, 1, 1)));
#endif
    const __m128 c0 = _mm256_castps256_ps128(c01);
    const __m128 c1 = _mm256_extractf128_ps(c01, 1);
    const __m128 c2 = _mm256_castps256_ps128(c23);
    const __m128 c3 = _mm256_extractf128_ps(c23, 1);

    const auto pack = [](__m128 lo, __m128 hi) noexcept {
        return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
    };
    const auto dup = [](__m128 v) noexcept {
        return _mm256_insertf128_ps(_mm256_castps128_ps256(v), v, 1);
    };
    const auto swap_n256 = [](__m256 v) noexcept {
        return _mm256_permute_ps(v, _MM_SHUFFLE(2, 3, 0, 1));
    };
    const auto swap_h256 = [](__m256 v) noexcept {
        return _mm256_permute_ps(v, _MM_SHUFFLE(1, 0, 3, 2));
    };
    const auto swap_h = [](__m128 v) noexcept {
        return _mm_shuffle_ps(v, v, _MM_SHUFFLE(1, 0, 3, 2));
    };

    const __m128 ab = _mm_movelh_ps(c0, c1);
    const __m128 cd = _mm_movelh_ps(c2, c3);
    const __m128 row0 = _mm_shuffle_ps(ab, cd, _MM_SHUFFLE(2, 0, 2, 0));
    const __m128 row1 = _mm_shuffle_ps(cd, ab, _MM_SHUFFLE(3, 1, 3, 1));
    const __m128 ef = _mm_movehl_ps(c1, c0);
    const __m128 gh = _mm_movehl_ps(c3, c2);
    const __m128 row2_orig = _mm_shuffle_ps(ef, gh, _MM_SHUFFLE(2, 0, 2, 0));
    const __m128 row3 = _mm_shuffle_ps(gh, ef, _MM_SHUFFLE(3, 1, 3, 1));
    const __m128 row2 = swap_h(row2_orig);

    // Compute all six 2x2 minor pairs in three 256-bit multiplies.
    const __m256 tmp12 = swap_n256(inv_mul256(pack(row2_orig, row1), pack(row3, row2_orig)));
    const __m256 tmp12_h = swap_h256(tmp12);
    const __m256 tmp34 = swap_n256(inv_mul256(pack(swap_h(row1), row0), pack(row3, row1)));
    const __m256 tmp34_h = swap_h256(tmp34);

    // Block 1: minor0 (row1) and minor1 (row0) from tmp1.
    const __m256 r10 = pack(row1, row0);
    const __m256 b1 = _mm256_sub_ps(inv_mul256(r10, dup(_mm256_castps256_ps128(tmp12_h))),
                                    inv_mul256(r10, dup(_mm256_castps256_ps128(tmp12))));
    __m128 minor0 = _mm256_castps256_ps128(b1);
    __m128 minor1 = swap_h(_mm256_extractf128_ps(b1, 1));

    // Block 2: minor0 (row3) and minor3 (row0) from tmp2.
    const __m256 r30 = pack(row3, row0);
    const __m256 p2a = inv_mul256(r30, dup(_mm256_extractf128_ps(tmp12, 1)));
    const __m256 p2b = inv_mul256(r30, dup(_mm256_extractf128_ps(tmp12_h, 1)));
    minor0 = _mm_sub_ps(_mm_add_ps(_mm256_castps256_ps128(p2a), minor0),
                        _mm256_castps256_ps128(p2b));
    __m128 minor3 = swap_h(_mm_sub_ps(_mm256_extractf128_ps(p2b, 1),
                                      _mm256_extractf128_ps(p2a, 1)));

    // Block 3: minor0 (row2) and minor2 (row0) from tmp3.
    const __m256 r20 = pack(row2, row0);
    const __m256 p3a = inv_mul256(r20, dup(_mm256_castps256_ps128(tmp34)));
    const __m256 p3b = inv_mul256(r20, dup(_mm256_castps256_ps128(tmp34_h)));
    minor0 = _mm_sub_ps(_mm_add_ps(_mm256_castps256_ps128(p3a), minor0),
                        _mm256_castps256_ps128(p3b));
    __m128 minor2 = swap_h(_mm_sub_ps(_mm256_extractf128_ps(p3b, 1),
                                      _mm256_extractf128_ps(p3a, 1)));

    // Start 1/det once minor0 is ready so the division overlaps with the remaining cofactors.
    const __m128 terms = inv_mul(row0, minor0);
    const __m128 t_hi = _mm_movehl_ps(terms, terms);
    const __m128 t_sum = _mm_add_ps(terms, _mm_shuffle_ps(terms, terms, _MM_SHUFFLE(1, 1, 1, 1)));
    const __m128 t_hi_sum = _mm_add_ss(t_hi, _mm_shuffle_ps(t_hi, t_hi, _MM_SHUFFLE(1, 1, 1, 1)));
    const __m128 det_v = _mm_add_ss(t_sum, t_hi_sum);
    const __m128 inv_det = _mm_div_ss(_mm_set_ss(1.0f), det_v);
    const __m256 scale256 = _mm256_broadcastss_ps(inv_det);
#if HX_ASSERT_LEVEL >= 1
    const __m128 abs_det = _mm_andnot_ps(_mm_set1_ps(-0.0f), det_v);
    const __m128 m_rp = _mm_cmpge_ss(row_prod, _mm_set_ss(0x1p-100f));
    const __m128 m_fin = _mm_cmplt_ss(abs_det, _mm_set_ss(std::numeric_limits<f32>::infinity()));
    const __m128 m_gt = _mm_cmpgt_ss(abs_det, _mm_mul_ss(row_prod, _mm_set_ss(0x1p-15f)));
    const int det_mask =
        _mm_cvtsi128_si32(_mm_castps_si128(_mm_and_ps(m_rp, _mm_and_ps(m_fin, m_gt))));
#endif

    // Block 4: minor2 (row3) and minor3 (row2) from tmp4.
    const __m256 r32 = pack(row3, row2);
    const __m256 p4a = inv_mul256(r32, dup(_mm256_extractf128_ps(tmp34, 1)));
    const __m256 p4b = inv_mul256(r32, dup(_mm256_extractf128_ps(tmp34_h, 1)));
    minor2 = _mm_sub_ps(_mm256_castps256_ps128(p4b),
                        _mm_add_ps(_mm256_castps256_ps128(p4a), minor2));
    minor3 = _mm_sub_ps(_mm_sub_ps(_mm256_extractf128_ps(p4a, 1), minor3),
                        _mm256_extractf128_ps(p4b, 1));

    const __m256 tmp56 = swap_n256(inv_mul256(dup(row0), pack(row3, row2)));
    const __m256 tmp56_h = swap_h256(tmp56);

    // Block 5: minor1 (row2) and minor2 (row1) from tmp5.
    const __m256 r21 = pack(row2, row1);
    const __m256 p5a = inv_mul256(r21, dup(_mm256_castps256_ps128(tmp56)));
    const __m256 p5b = inv_mul256(r21, dup(_mm256_castps256_ps128(tmp56_h)));
    minor1 = _mm_add_ps(_mm256_castps256_ps128(p5b),
                        _mm_sub_ps(minor1, _mm256_castps256_ps128(p5a)));
    minor2 = _mm_sub_ps(_mm_add_ps(_mm256_extractf128_ps(p5a, 1), minor2),
                        _mm256_extractf128_ps(p5b, 1));

    // Block 6: minor1 (row3) and minor3 (row1) from tmp6.
    const __m256 r31 = pack(row3, row1);
    const __m256 p6a = inv_mul256(r31, dup(_mm256_extractf128_ps(tmp56, 1)));
    const __m256 p6b = inv_mul256(r31, dup(_mm256_extractf128_ps(tmp56_h, 1)));
    minor1 = _mm_sub_ps(_mm_add_ps(_mm256_castps256_ps128(p6a), minor1),
                        _mm256_castps256_ps128(p6b));
    minor3 = _mm_add_ps(_mm256_extractf128_ps(p6b, 1),
                        _mm_sub_ps(minor3, _mm256_extractf128_ps(p6a, 1)));

    __m256 out01 = inv_mul256(pack(minor0, minor1), scale256);
    __m256 out23 = inv_mul256(pack(minor2, minor3), scale256);
#if HX_ASSERT_LEVEL >= 1
    const __m256 out_sum = _mm256_add_ps(out01, out23);
    const __m256 out_z = _mm256_sub_ps(out_sum, out_sum);
    const int out_mask = _mm256_movemask_ps(_mm256_cmp_ps(out_z, _mm256_setzero_ps(), _CMP_EQ_OQ));
    if (HX_EXPECT((det_mask & out_mask) != 255, 0)) {
        return inverse_f32_fallback(m);
    }
#endif
    Mat4x4 out;
    _mm256_storeu_ps(&out.columns[0].x, out01);
    _mm256_storeu_ps(&out.columns[2].x, out23);
    return out;
#else
    const __m128 c0 = HX_BIT_CAST(__m128, m.columns[0]);
    const __m128 c1 = HX_BIT_CAST(__m128, m.columns[1]);
    const __m128 c2 = HX_BIT_CAST(__m128, m.columns[2]);
    const __m128 c3 = HX_BIT_CAST(__m128, m.columns[3]);
#if HX_ASSERT_LEVEL >= 1
    // Compute the row one-norm product up front so c0..c3 die before cofactor pressure.
    const __m128 sign_mask = _mm_set1_ps(-0.0f);
    const __m128 row_l1 = _mm_add_ps(
        _mm_add_ps(_mm_andnot_ps(sign_mask, c0), _mm_andnot_ps(sign_mask, c1)),
        _mm_add_ps(_mm_andnot_ps(sign_mask, c2), _mm_andnot_ps(sign_mask, c3)));
    const __m128 prod2 = _mm_mul_ps(row_l1, _mm_movehl_ps(row_l1, row_l1));
    const __m128 row_prod = _mm_mul_ss(prod2, _mm_shuffle_ps(prod2, prod2, _MM_SHUFFLE(1, 1, 1, 1)));
#endif

    const auto low_h = [](__m128 a, __m128 b) { return _mm_movelh_ps(a, b); };
    const auto high_h = [](__m128 a, __m128 b) { return _mm_movehl_ps(b, a); };
    const auto even_l = [](__m128 a, __m128 b) { return _mm_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0)); };
    const auto odd_l = [](__m128 a, __m128 b) { return _mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1)); };
    const auto swap_n = [](__m128 a) { return _mm_shuffle_ps(a, a, _MM_SHUFFLE(2, 3, 0, 1)); };
    const auto swap_h = [](__m128 a) { return _mm_shuffle_ps(a, a, _MM_SHUFFLE(1, 0, 3, 2)); };

    const __m128 ab = low_h(c0, c1);
    const __m128 cd = low_h(c2, c3);
    const __m128 row0 = even_l(ab, cd);
    const __m128 row1 = odd_l(cd, ab);
    const __m128 ef = high_h(c0, c1);
    const __m128 gh = high_h(c2, c3);
    __m128 row2 = even_l(ef, gh);
    const __m128 row3 = odd_l(gh, ef);

    __m128 tmp = swap_n(inv_mul(row2, row3));
    __m128 minor0 = inv_mul(row1, tmp);
    __m128 minor1 = inv_mul(row0, tmp);
    tmp = swap_h(tmp);
    minor0 = _mm_sub_ps(inv_mul(row1, tmp), minor0);
    minor1 = swap_h(_mm_sub_ps(inv_mul(row0, tmp), minor1));

    tmp = swap_n(inv_mul(row1, row2));
    minor0 = _mm_add_ps(inv_mul(row3, tmp), minor0);
    __m128 minor3 = inv_mul(row0, tmp);
    tmp = swap_h(tmp);
    minor0 = _mm_sub_ps(minor0, inv_mul(row3, tmp));
    minor3 = swap_h(_mm_sub_ps(inv_mul(row0, tmp), minor3));

    tmp = swap_n(inv_mul(swap_h(row1), row3));
    row2 = swap_h(row2);
    minor0 = _mm_add_ps(inv_mul(row2, tmp), minor0);
    __m128 minor2 = inv_mul(row0, tmp);
    tmp = swap_h(tmp);
    minor0 = _mm_sub_ps(minor0, inv_mul(row2, tmp));
    minor2 = swap_h(_mm_sub_ps(inv_mul(row0, tmp), minor2));

    // Start 1/det once minor0 is ready so the division overlaps with the remaining cofactors.
    const __m128 terms = inv_mul(row0, minor0);
    const __m128 t_hi = _mm_movehl_ps(terms, terms);
    const __m128 t_sum = _mm_add_ps(terms, _mm_shuffle_ps(terms, terms, _MM_SHUFFLE(1, 1, 1, 1)));
    const __m128 t_hi_sum = _mm_add_ss(t_hi, _mm_shuffle_ps(t_hi, t_hi, _MM_SHUFFLE(1, 1, 1, 1)));
    const __m128 det_v = _mm_add_ss(t_sum, t_hi_sum);
    const __m128 inv_det = _mm_div_ss(_mm_set_ss(1.0f), det_v);
    const __m128 scale = _mm_shuffle_ps(inv_det, inv_det, 0);
#if HX_ASSERT_LEVEL >= 1
    const __m128 abs_det = _mm_andnot_ps(sign_mask, det_v);
    const __m128 m_rp = _mm_cmpge_ss(row_prod, _mm_set_ss(0x1p-100f));
    const __m128 m_fin = _mm_cmplt_ss(abs_det, _mm_set_ss(std::numeric_limits<f32>::infinity()));
    const __m128 m_gt = _mm_cmpgt_ss(abs_det, _mm_mul_ss(row_prod, _mm_set_ss(0x1p-15f)));
    const int det_mask =
        _mm_cvtsi128_si32(_mm_castps_si128(_mm_and_ps(m_rp, _mm_and_ps(m_fin, m_gt))));
#endif

    tmp = swap_n(inv_mul(row0, row1));
    minor2 = _mm_add_ps(inv_mul(row3, tmp), minor2);
    minor3 = _mm_sub_ps(inv_mul(row2, tmp), minor3);
    tmp = swap_h(tmp);
    minor2 = _mm_sub_ps(inv_mul(row3, tmp), minor2);
    minor3 = _mm_sub_ps(minor3, inv_mul(row2, tmp));

    tmp = swap_n(inv_mul(row0, row3));
    minor1 = _mm_sub_ps(minor1, inv_mul(row2, tmp));
    minor2 = _mm_add_ps(inv_mul(row1, tmp), minor2);
    tmp = swap_h(tmp);
    minor1 = _mm_add_ps(inv_mul(row2, tmp), minor1);
    minor2 = _mm_sub_ps(minor2, inv_mul(row1, tmp));

    tmp = swap_n(inv_mul(row0, row2));
    minor1 = _mm_add_ps(inv_mul(row3, tmp), minor1);
    minor3 = _mm_sub_ps(minor3, inv_mul(row1, tmp));
    tmp = swap_h(tmp);
    minor1 = _mm_sub_ps(minor1, inv_mul(row3, tmp));
    minor3 = _mm_add_ps(inv_mul(row1, tmp), minor3);

    __m128 out0 = inv_mul(minor0, scale);
    __m128 out1 = inv_mul(minor1, scale);
    __m128 out2 = inv_mul(minor2, scale);
    __m128 out3 = inv_mul(minor3, scale);
#if HX_ASSERT_LEVEL >= 1
    // A finite sum of four floats proves all four summands finite; overflow or non-finite values
    // fall back to the exact checked path with nothing live across the cold call.
    const __m128 out_sum = _mm_add_ps(_mm_add_ps(out0, out1), _mm_add_ps(out2, out3));
    const __m128 out_z = _mm_sub_ps(out_sum, out_sum);
    const int out_mask = _mm_movemask_ps(_mm_cmpeq_ps(out_z, _mm_setzero_ps()));
    if (HX_EXPECT((det_mask & out_mask) != 15, 0)) {
        const Mat4x4 fb = inverse_f32_fallback(m);
        out0 = HX_BIT_CAST(__m128, fb.columns[0]);
        out1 = HX_BIT_CAST(__m128, fb.columns[1]);
        out2 = HX_BIT_CAST(__m128, fb.columns[2]);
        out3 = HX_BIT_CAST(__m128, fb.columns[3]);
    }
#endif
    return Mat4x4{{HX_BIT_CAST(Vec4, out0), HX_BIT_CAST(Vec4, out1),
                   HX_BIT_CAST(Vec4, out2), HX_BIT_CAST(Vec4, out3)}};
#endif
}
#endif

}

[[nodiscard]] f32 determinant(const Mat4x4& m) noexcept;
// Cofactors times one reciprocal of the determinant, bit-identical on every backend. The error
// grows with the condition number and has no fixed bound: over the tests' 10^5 diagonally dominant
// samples the worst element error measured 6.87 * 2^-24 of the largest exact element, but a nearly
// singular dominant matrix exceeds 2^11 times that. Traps unless determinant(m) is finite and
// non-zero, and unless every result is finite, so an input whose 1/det overflows (such as
// 2^-37 * identity) traps even when its inverse is representable.
[[nodiscard]] inline Mat4x4 inverse(const Mat4x4& m) noexcept {
#if defined(HX_MATRIX_INLINE_UNFUSED) && defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
    return detail::inverse_x86_inline(m);
#else
    return detail::inverse_f32_unfused(m);
#endif
}

}
