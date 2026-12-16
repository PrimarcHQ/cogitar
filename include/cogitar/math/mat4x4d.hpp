#pragma once

#include "cogitar/base/assert.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/vecd.hpp"

namespace hx::math {

struct Mat4x4d {
    Vec4d columns[4];
};

static_assert(sizeof(Mat4x4d) == 128);

inline constexpr Mat4x4d mat4x4d_identity{
    {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}};

[[nodiscard]] constexpr Vec4d operator*(const Mat4x4d& m, const Vec4d& v) noexcept {
    return m.columns[0] * v.x + m.columns[1] * v.y + m.columns[2] * v.z + m.columns[3] * v.w;
}

[[nodiscard]] constexpr Mat4x4d operator*(const Mat4x4d& a, const Mat4x4d& b) noexcept {
    return {{a * b.columns[0], a * b.columns[1], a * b.columns[2], a * b.columns[3]}};
}

[[nodiscard]] constexpr f64 element(const Mat4x4d& m, u32 row, u32 column) noexcept {
    HX_CHECK(row < 4);
    HX_CHECK(column < 4);
    const Vec4d& v = m.columns[column];
    switch (row) {
    case 0: return v.x;
    case 1: return v.y;
    case 2: return v.z;
    default: return v.w;
    }
}

[[nodiscard]] constexpr Mat4x4d transpose(const Mat4x4d& m) noexcept {
    const auto& c = m.columns;
    return {{{c[0].x, c[1].x, c[2].x, c[3].x},
             {c[0].y, c[1].y, c[2].y, c[3].y},
             {c[0].z, c[1].z, c[2].z, c[3].z},
             {c[0].w, c[1].w, c[2].w, c[3].w}}};
}

// Positions use homogeneous w=1; perspective division is the caller's responsibility.
[[nodiscard]] constexpr Vec3d transform_point(const Mat4x4d& m, const Vec3d& point_m) noexcept {
    return truncate(m * extend(point_m, 1.0));
}

namespace detail {

[[nodiscard]] Mat4x4d inverse_f64_unfused(const Mat4x4d& m) noexcept;

#if defined(HX_MATRIX_INLINE_UNFUSED) && defined(HX_CPU_X86) && defined(__AVX2__) && \
    !defined(HX_SIMD_FORCE_SCALAR)
[[gnu::noinline, gnu::cold]] [[nodiscard]] Mat4x4d inverse_f64_fallback(const Mat4x4d& m) noexcept;

#if defined(__clang__) && !defined(_WIN32)
[[gnu::noinline, gnu::cold, clang::preserve_all]] [[nodiscard]] inline Mat4x4d
inverse_f64_fallback_cold(const Mat4x4d& m) noexcept {
    return inverse_f64_fallback(m);
}
#else
[[gnu::noinline, gnu::cold]] [[nodiscard]] inline Mat4x4d
inverse_f64_fallback_cold(const Mat4x4d& m) noexcept {
    return inverse_f64_fallback(m);
}
#endif

[[nodiscard]] HX_FORCE_INLINE __m256d inv_mul_pd(__m256d a, __m256d b) noexcept {
    __m256d p = _mm256_mul_pd(a, b);
    HX_MATRIX_UNFUSED_BARRIER(p);
    return p;
}

[[nodiscard]] HX_FORCE_INLINE Mat4x4d inverse_f64_avx2_inline(const Mat4x4d& m) noexcept {
    const __m256d c0 = _mm256_loadu_pd(&m.columns[0].x);
    const __m256d c1 = _mm256_loadu_pd(&m.columns[1].x);
    const __m256d c2 = _mm256_loadu_pd(&m.columns[2].x);
    const __m256d c3 = _mm256_loadu_pd(&m.columns[3].x);
#if HX_ASSERT_LEVEL >= 1
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    const __m256d row_l1 = _mm256_add_pd(
        _mm256_add_pd(_mm256_andnot_pd(sign_mask, c0), _mm256_andnot_pd(sign_mask, c1)),
        _mm256_add_pd(_mm256_andnot_pd(sign_mask, c2), _mm256_andnot_pd(sign_mask, c3)));
    const __m128d rp_lo = _mm256_castpd256_pd128(row_l1);
    const __m128d rp_hi = _mm256_extractf128_pd(row_l1, 1);
    const __m128d rp2 = _mm_mul_pd(rp_lo, rp_hi);
    const __m128d row_prod = _mm_mul_sd(rp2, _mm_unpackhi_pd(rp2, rp2));
#endif
    const auto swap_n = [](__m256d v) noexcept { return _mm256_permute_pd(v, 0x5); };
    const auto swap_h = [](__m256d v) noexcept { return _mm256_permute2f128_pd(v, v, 0x01); };

    const __m256d ab = _mm256_unpacklo_pd(c0, c1);
    const __m256d cd = _mm256_unpacklo_pd(c2, c3);
    const __m256d ef = _mm256_unpackhi_pd(c0, c1);
    const __m256d gh = _mm256_unpackhi_pd(c2, c3);
    const __m256d row0 = _mm256_permute2f128_pd(ab, cd, 0x20);
    const __m256d row1 = _mm256_permute2f128_pd(gh, ef, 0x20);
    __m256d row2 = _mm256_permute2f128_pd(ab, cd, 0x31);
    const __m256d row3 = _mm256_permute2f128_pd(gh, ef, 0x31);

    __m256d tmp = swap_n(inv_mul_pd(row2, row3));
    __m256d minor0 = inv_mul_pd(row1, tmp);
    __m256d minor1 = inv_mul_pd(row0, tmp);
    tmp = swap_h(tmp);
    minor0 = _mm256_sub_pd(inv_mul_pd(row1, tmp), minor0);
    minor1 = swap_h(_mm256_sub_pd(inv_mul_pd(row0, tmp), minor1));

    tmp = swap_n(inv_mul_pd(row1, row2));
    minor0 = _mm256_add_pd(inv_mul_pd(row3, tmp), minor0);
    __m256d minor3 = inv_mul_pd(row0, tmp);
    tmp = swap_h(tmp);
    minor0 = _mm256_sub_pd(minor0, inv_mul_pd(row3, tmp));
    minor3 = swap_h(_mm256_sub_pd(inv_mul_pd(row0, tmp), minor3));

    tmp = swap_n(inv_mul_pd(swap_h(row1), row3));
    row2 = swap_h(row2);
    minor0 = _mm256_add_pd(inv_mul_pd(row2, tmp), minor0);
    __m256d minor2 = inv_mul_pd(row0, tmp);
    tmp = swap_h(tmp);
    minor0 = _mm256_sub_pd(minor0, inv_mul_pd(row2, tmp));
    minor2 = swap_h(_mm256_sub_pd(inv_mul_pd(row0, tmp), minor2));

    const __m256d terms = inv_mul_pd(row0, minor0);
    const __m128d t_lo = _mm256_castpd256_pd128(terms);
    const __m128d t_hi = _mm256_extractf128_pd(terms, 1);
    const __m128d s_lo = _mm_add_sd(t_lo, _mm_unpackhi_pd(t_lo, t_lo));
    const __m128d s_hi = _mm_add_sd(t_hi, _mm_unpackhi_pd(t_hi, t_hi));
    const __m128d det_v = _mm_add_sd(s_lo, s_hi);
    const __m128d inv_det = _mm_div_sd(_mm_set_sd(1.0), det_v);
    const __m256d scale = _mm256_broadcastsd_pd(inv_det);
#if HX_ASSERT_LEVEL >= 1
    const __m128d abs_det = _mm_andnot_pd(_mm_set_sd(-0.0), det_v);
    const __m128d m_rp = _mm_cmpge_sd(row_prod, _mm_set_sd(0x1p-900));
    const __m128d m_fin = _mm_cmplt_sd(abs_det, _mm_set_sd(std::numeric_limits<f64>::infinity()));
    const __m128d m_gt = _mm_cmpgt_sd(abs_det, _mm_mul_sd(row_prod, _mm_set_sd(0x1p-44)));
    const int det_mask =
        _mm_cvtsi128_si32(_mm_castpd_si128(_mm_and_pd(m_rp, _mm_and_pd(m_fin, m_gt))));
#endif

    tmp = swap_n(inv_mul_pd(row0, row1));
    minor2 = _mm256_add_pd(inv_mul_pd(row3, tmp), minor2);
    minor3 = _mm256_sub_pd(inv_mul_pd(row2, tmp), minor3);
    tmp = swap_h(tmp);
    minor2 = _mm256_sub_pd(inv_mul_pd(row3, tmp), minor2);
    minor3 = _mm256_sub_pd(minor3, inv_mul_pd(row2, tmp));

    tmp = swap_n(inv_mul_pd(row0, row3));
    minor1 = _mm256_sub_pd(minor1, inv_mul_pd(row2, tmp));
    minor2 = _mm256_add_pd(inv_mul_pd(row1, tmp), minor2);
    tmp = swap_h(tmp);
    minor1 = _mm256_add_pd(inv_mul_pd(row2, tmp), minor1);
    minor2 = _mm256_sub_pd(minor2, inv_mul_pd(row1, tmp));

    tmp = swap_n(inv_mul_pd(row0, row2));
    minor1 = _mm256_add_pd(inv_mul_pd(row3, tmp), minor1);
    minor3 = _mm256_sub_pd(minor3, inv_mul_pd(row1, tmp));
    tmp = swap_h(tmp);
    minor1 = _mm256_sub_pd(minor1, inv_mul_pd(row3, tmp));
    minor3 = _mm256_add_pd(inv_mul_pd(row1, tmp), minor3);

    const __m256d out0 = inv_mul_pd(minor0, scale);
    const __m256d out1 = inv_mul_pd(minor1, scale);
    const __m256d out2 = inv_mul_pd(minor2, scale);
    const __m256d out3 = inv_mul_pd(minor3, scale);
#if HX_ASSERT_LEVEL >= 1
    const __m256d out_sum = _mm256_add_pd(_mm256_add_pd(out0, out1), _mm256_add_pd(out2, out3));
    const __m256d out_z = _mm256_sub_pd(out_sum, out_sum);
    const int out_mask = _mm256_movemask_pd(_mm256_cmp_pd(out_z, _mm256_setzero_pd(), _CMP_EQ_OQ));
    if (HX_EXPECT((det_mask & out_mask) != 15, 0)) {
        return inverse_f64_fallback_cold(m);
    }
#endif
    Mat4x4d out;
    _mm256_storeu_pd(&out.columns[0].x, out0);
    _mm256_storeu_pd(&out.columns[1].x, out1);
    _mm256_storeu_pd(&out.columns[2].x, out2);
    _mm256_storeu_pd(&out.columns[3].x, out3);
    return out;
}
#endif

}

[[nodiscard]] f64 determinant(const Mat4x4d& m) noexcept;
// Same cofactor and reciprocal order as f32. Asserts on a zero/nonfinite determinant or
// nonfinite result; the error is condition-dependent and has no universal ULP bound.
[[nodiscard]] inline Mat4x4d inverse(const Mat4x4d& m) noexcept {
#if defined(HX_MATRIX_INLINE_UNFUSED) && defined(HX_CPU_X86) && defined(__AVX2__) && \
    !defined(HX_SIMD_FORCE_SCALAR)
    return detail::inverse_f64_avx2_inline(m);
#else
    return detail::inverse_f64_unfused(m);
#endif
}

[[nodiscard]] constexpr Mat4x4d to_f64(const Mat4x4& m) noexcept {
    return {{to_f64(m.columns[0]), to_f64(m.columns[1]), to_f64(m.columns[2]), to_f64(m.columns[3])}};
}

[[nodiscard]] constexpr Mat4x4 to_f32(const Mat4x4d& m) noexcept {
    return {{to_f32(m.columns[0]), to_f32(m.columns[1]), to_f32(m.columns[2]), to_f32(m.columns[3])}};
}

}
