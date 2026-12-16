#pragma once

#include "cogitar/base/compiler.h"
#include "cogitar/base/config.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/quat.hpp"
#include "cogitar/math/vecd.hpp"

#include <bit>
#include <cmath>

#if defined(HX_FP_CONTRACT_OFF) && !defined(COGITAR_STRICT_OUT_OF_LINE) && \
    !defined(__FAST_MATH__) && !defined(__ASSOCIATIVE_MATH__) && !defined(__RECIPROCAL_MATH__) && \
    defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
#include <immintrin.h>
extern "C" {
extern const double cogitar_core_math_asin_cc[33][8];
extern const double cogitar_core_math_sin_u1[128][4];
extern const double cogitar_core_math_sin_u2[128][4];
}
#endif

namespace hx::math {

struct Quatd {
    f64 x, y, z, w;
    friend constexpr bool operator==(Quatd, Quatd) noexcept = default;
};

static_assert(sizeof(Quatd) == 32);

inline constexpr Quatd quatd_identity{0, 0, 0, 1};

// Widened f32 unit inputs can differ from their f32 squared norm by the rounding
// in four products and three nonnegative additions near one.
inline constexpr f64 unit_quatd_tolerance = static_cast<f64>(unit_quat_tolerance) + 4.0 * 0x1p-23;

[[nodiscard]] constexpr Quatd operator*(const Quatd& a, const Quatd& b) noexcept {
    const f64 w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z;
    const f64 x = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y;
    const f64 y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x;
    const f64 z = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w;
    return {x, y, z, w};
}

[[nodiscard]] constexpr f64 dot(const Quatd& a, const Quatd& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

[[nodiscard]] inline f64 length(const Quatd& q) noexcept {
    return length(Vec4d{q.x, q.y, q.z, q.w});
}

[[nodiscard]] inline bool is_finite(const Quatd& q) noexcept {
    return is_finite(Vec4d{q.x, q.y, q.z, q.w});
}

[[nodiscard]] inline Quatd normalize(const Quatd& q) noexcept {
    const Vec4d v = normalize(Vec4d{q.x, q.y, q.z, q.w});
    return {v.x, v.y, v.z, v.w};
}

[[nodiscard]] constexpr Vec3d rotate(const Quatd& unit_q, const Vec3d& v) noexcept {
    const Vec3d u{unit_q.x, unit_q.y, unit_q.z};
    const Vec3d t = cross(u, v) * 2.0;
    return v + t * unit_q.w + cross(u, t);
}

[[nodiscard]] Quatd quat_from_axis_angle(const Vec3d& unit_axis, f64 angle_rad) noexcept;
[[nodiscard]] Quatd nlerp(const Quatd& a, const Quatd& b, f64 t) noexcept;

namespace detail {
[[nodiscard]] Quatd slerp_f64_fallback(const Quatd& unit_a, const Quatd& unit_b, f64 t) noexcept;

#if defined(HX_FP_CONTRACT_OFF) && !defined(COGITAR_STRICT_OUT_OF_LINE) && \
    !defined(__FAST_MATH__) && !defined(__ASSOCIATIVE_MATH__) && !defined(__RECIPROCAL_MATH__) && \
    defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
#if defined(__clang__) && !defined(_WIN32)
[[gnu::noinline, gnu::cold, clang::preserve_all]] [[nodiscard]] inline Quatd
slerp_f64_cold(const Quatd& unit_a, const Quatd& unit_b, f64 t) noexcept {
    return slerp_f64_fallback(unit_a, unit_b, t);
}
#else
[[gnu::noinline, gnu::cold]] [[nodiscard]] inline Quatd
slerp_f64_cold(const Quatd& unit_a, const Quatd& unit_b, f64 t) noexcept {
    return slerp_f64_fallback(unit_a, unit_b, t);
}
#endif

HX_FORCE_INLINE void slerp_exact_mul_sd(f64 a, f64 b, f64& hi, f64& lo) noexcept {
    constexpr f64 split = 0x1.0000002p+27;
    const f64 ca = a * split;
    const f64 ah = ca - (ca - a);
    const f64 al = a - ah;
    const f64 cb = b * split;
    const f64 bh = cb - (cb - b);
    const f64 bl = b - bh;
    const f64 p = a * b;
    hi = p;
    lo = (((ah * bh - p) + ah * bl) + al * bh) + al * bl;
}

HX_FORCE_INLINE void slerp_exact_mul_pd(__m128d a, __m128d b, __m128d& hi, __m128d& lo) noexcept {
    const __m128d s = _mm_set1_pd(0x1.0000002p+27);
    const __m128d ca = _mm_mul_pd(a, s);
    const __m128d ah = _mm_sub_pd(ca, _mm_sub_pd(ca, a));
    const __m128d al = _mm_sub_pd(a, ah);
    const __m128d cb = _mm_mul_pd(b, s);
    const __m128d bh = _mm_sub_pd(cb, _mm_sub_pd(cb, b));
    const __m128d bl = _mm_sub_pd(b, bh);
    const __m128d p = _mm_mul_pd(a, b);
    hi = p;
    lo = _mm_add_pd(
        _mm_add_pd(_mm_add_pd(_mm_sub_pd(_mm_mul_pd(ah, bh), p), _mm_mul_pd(ah, bl)),
                   _mm_mul_pd(al, bh)),
        _mm_mul_pd(al, bl));
}

HX_FORCE_INLINE __m128d slerp_mul_dd_pd(__m128d xh, __m128d xl, __m128d ch, __m128d cl,
                                        __m128d& l) noexcept {
    __m128d ph, pl;
    slerp_exact_mul_pd(xh, ch, ph, pl);
    l = _mm_add_pd(_mm_add_pd(_mm_mul_pd(xh, cl), _mm_mul_pd(xl, ch)), pl);
    return ph;
}
#endif
} // namespace detail

// Requires unit inputs and t in [0, 1]. When 1 - abs(dot(a, b)) is at or below the f32
// threshold (1e-4f widened to f64), the shortest-hemisphere blend is normalized linear
// interpolation rather than the exact arc. At zero dot (180 degrees), the stored signs
// choose the arc, unlike transform slerp's sign-independent tie break.
#if defined(HX_FP_CONTRACT_OFF) && !defined(COGITAR_STRICT_OUT_OF_LINE) && \
    !defined(__FAST_MATH__) && !defined(__ASSOCIATIVE_MATH__) && !defined(__RECIPROCAL_MATH__) && \
    defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
[[nodiscard]] HX_FORCE_INLINE Quatd slerp(const Quatd& unit_a, const Quatd& unit_b, f64 t) noexcept {
    const f64 dot_a = dot(unit_a, unit_a);
    const f64 dot_b = dot(unit_b, unit_b);
    const f64 raw_cos = dot(unit_a, unit_b);
    const f64 abs_cos = std::bit_cast<f64>(std::bit_cast<u64>(raw_cos) & (UINT64_MAX >> 1));
    const f64 one_minus = 1.0 - abs_cos;
#if HX_ASSERT_LEVEL >= 1
    const bool valid = (t >= 0.0) && (t <= 1.0) &&
                       (std::fabs(dot_a - 1.0) <= unit_quatd_tolerance) &&
                       (std::fabs(dot_b - 1.0) <= unit_quatd_tolerance);
#else
    (void)dot_a;
    (void)dot_b;
    const bool valid = true;
#endif
    if (HX_EXPECT(!valid || !(one_minus > static_cast<f64>(slerp_near_parallel_one_minus_dot)) ||
                      !(abs_cos > 0x1p-15 && abs_cos < 1.0),
                  0)) {
        return detail::slerp_f64_cold(unit_a, unit_b, t);
    }

    // Compute sqrt((1 - c)*(1 + c)) and sqrt(2 - 2*c) together in one packed vsqrtpd,
    // and both reciprocals together in one packed vdivpd (zero scalar sqrt calls, zero FMA).
    const f64 sin2 = one_minus * (1.0 + abs_cos);
    const f64 tb = 2.0 - 2.0 * abs_cos;
    const __m128d roots = _mm_sqrt_pd(_mm_setr_pd(sin2, tb));
    const f64 sin_omega = _mm_cvtsd_f64(roots);
    const f64 zb = _mm_cvtsd_f64(_mm_unpackhi_pd(roots, roots));
    const __m128d invs = _mm_div_pd(_mm_setr_pd(1.0, -0.5), _mm_setr_pd(sin_omega, tb));
    const f64 inv_sin_omega = _mm_cvtsd_f64(invs);
    const f64 neg_half_inv_tb = _mm_cvtsd_f64(_mm_unpackhi_pd(invs, invs));

    f64 tc, z, zl, f0h, f0l, eps;
    u64 j;
    if (abs_cos > 0.5) {
        const f64 biased = tb * 0x1p5 + 0x1.8p52;
        const f64 jb = biased - 0x1.8p52;
        j = std::bit_cast<u64>(biased) & 63u;
        z = zb;
        f64 z2h, z2l;
        detail::slerp_exact_mul_sd(zb, zb, z2h, z2l);
        zl = ((z2h - tb) + z2l) * (neg_half_inv_tb * zb);
        tc = 0.25 * tb - jb * 0x1p-7;
        f0h = 0.0;
        f0l = 0.0;
        eps = std::fabs(zb * tc) * 0x1.8cp-52 + 0x1p-105;
    } else {
        f64 x2h, x2l;
        detail::slerp_exact_mul_sd(abs_cos, abs_cos, x2h, x2l);
        const f64 biased = x2h * 0x1p7 + 0x1.8p52;
        const f64 js = biased - 0x1.8p52;
        j = std::bit_cast<u64>(biased) & 63u;
        tc = (x2h - js * 0x1p-7) + x2l;
        z = -abs_cos;
        zl = 0.0;
        f0h = 0x1.921fb54442d18p+0;
        f0l = 0x1.1a62633145c07p-54;
        eps = (z * tc) * 0x1.81p-52;
    }
    const double* c = cogitar_core_math_asin_cc[j];
    const f64 t2 = tc * tc;
    const f64 d = tc * ((c[2] + tc * c[3]) + t2 * ((c[4] + tc * c[5]) + t2 * (c[6] + tc * c[7])));
    f64 mh, ml;
    detail::slerp_exact_mul_sd(z, c[0], mh, ml);
    const f64 fl = (z * (c[1] + d) + zl * c[0]) + ml;
    const f64 sh = f0h + mh;
    const f64 sl = (f0l + fl) + (mh - (sh - f0h));
    const f64 omega_lb = sh + (sl - eps);
    const f64 omega_ub = sh + (sl + eps);
    if (HX_EXPECT(omega_lb != omega_ub, 0)) {
        return detail::slerp_f64_cold(unit_a, unit_b, t);
    }

    const f64 ang_a = (1.0 - t) * omega_lb;
    const f64 ang_b = t * omega_lb;
    if (HX_EXPECT(!(ang_a >= 0x1p-26 && ang_b >= 0x1p-26), 0)) {
        return detail::slerp_f64_cold(unit_a, unit_b, t);
    }

    // 2-lane SIMD zero-FMA sin pair for (ang_a, ang_b) in [2^-26, pi/2].
    const __m128d ax = _mm_setr_pd(ang_a, ang_b);
    const __m128d bias = _mm_set1_pd(0x1.8p52);
    const __m128d biased = _mm_add_pd(_mm_mul_pd(ax, _mm_set1_pd(0x1.45f306dc9c883p+12)), bias);
    const __m128d k = _mm_sub_pd(biased, bias);
    const __m128d r0 = _mm_add_pd(ax, _mm_mul_pd(k, _mm_set1_pd(-0x1.921fb00000000p-13)));
    const __m128d r1 = _mm_add_pd(r0, _mm_mul_pd(k, _mm_set1_pd(-0x1.5110b00000000p-35)));
    const __m128d r = _mm_add_pd(r1, _mm_mul_pd(k, _mm_set1_pd(-0x1.18469898cc517p-57)));
    const __m128d r2 = _mm_mul_pd(r, r);
    const __m128i jv = _mm_castpd_si128(biased);
    const u64 j0 = static_cast<u64>(_mm_cvtsi128_si64(jv));
    const u64 j1 = static_cast<u64>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(jv, jv)));
    const double* p1a = cogitar_core_math_sin_u1[(j0 >> 7) & 0x7fu];
    const double* p1b = cogitar_core_math_sin_u1[(j1 >> 7) & 0x7fu];
    const double* p2a = cogitar_core_math_sin_u2[j0 & 0x7fu];
    const double* p2b = cogitar_core_math_sin_u2[j1 & 0x7fu];
    const __m128d u1a0 = _mm_loadu_pd(p1a);
    const __m128d u1b0 = _mm_loadu_pd(p1b);
    const __m128d u1a1 = _mm_loadu_pd(p1a + 2);
    const __m128d u1b1 = _mm_loadu_pd(p1b + 2);
    const __m128d u2a0 = _mm_loadu_pd(p2a);
    const __m128d u2b0 = _mm_loadu_pd(p2b);
    const __m128d u2a1 = _mm_loadu_pd(p2a + 2);
    const __m128d u2b1 = _mm_loadu_pd(p2b + 2);
    const __m128d u10 = _mm_unpacklo_pd(u1a0, u1b0);
    const __m128d u11 = _mm_unpackhi_pd(u1a0, u1b0);
    const __m128d u12 = _mm_unpacklo_pd(u1a1, u1b1);
    const __m128d u13 = _mm_unpackhi_pd(u1a1, u1b1);
    const __m128d u20 = _mm_unpacklo_pd(u2a0, u2b0);
    const __m128d u21 = _mm_unpackhi_pd(u2a0, u2b0);
    const __m128d u22 = _mm_unpacklo_pd(u2a1, u2b1);
    const __m128d u23 = _mm_unpackhi_pd(u2a1, u2b1);
    __m128d s1l, s2l;
    const __m128d s1h = detail::slerp_mul_dd_pd(u10, u11, u22, u23, s1l);
    const __m128d s2h = detail::slerp_mul_dd_pd(u20, u21, u12, u13, s2l);
    const __m128d sh_sum = _mm_add_pd(s1h, s2h);
    const __m128d sl_sum =
        _mm_add_pd(_mm_add_pd(s1l, s2l), _mm_sub_pd(s2h, _mm_sub_pd(sh_sum, s1h)));
    const __m128d ch_sum = _mm_sub_pd(_mm_mul_pd(u12, u22), _mm_mul_pd(u10, u20));
    const __m128d s_sh = _mm_mul_pd(
        r, _mm_sub_pd(_mm_set1_pd(1.0), _mm_mul_pd(_mm_set1_pd(0x1.55555553068fp-3), r2)));
    const __m128d s_ch = _mm_mul_pd(
        r2, _mm_add_pd(_mm_set1_pd(-0.5), _mm_mul_pd(_mm_set1_pd(0x1.55555553bfd3p-5), r2)));
    const __m128d s_fl =
        _mm_add_pd(_mm_add_pd(sl_sum, _mm_mul_pd(sh_sum, s_ch)), _mm_mul_pd(ch_sum, s_sh));
    const __m128d s_eps = _mm_set1_pd(0x1.dep-64);
    const __m128d s_lb = _mm_add_pd(sh_sum, _mm_sub_pd(s_fl, s_eps));
    const __m128d s_ub = _mm_add_pd(sh_sum, _mm_add_pd(s_fl, s_eps));
    if (HX_EXPECT(_mm_movemask_pd(_mm_cmpeq_pd(s_lb, s_ub)) != 3, 0)) {
        return detail::slerp_f64_cold(unit_a, unit_b, t);
    }

    const __m128d weights = _mm_mul_pd(s_lb, _mm_set1_pd(inv_sin_omega));
    const f64 weight_a = _mm_cvtsd_f64(weights);
    const f64 weight_b = _mm_cvtsd_f64(_mm_unpackhi_pd(weights, weights));
    const bool flip = raw_cos < 0.0;
#if defined(__AVX2__)
    const __m256d va = _mm256_loadu_pd(&unit_a.x);
    __m256d vb = _mm256_loadu_pd(&unit_b.x);
    if (flip) vb = _mm256_xor_pd(vb, _mm256_set1_pd(-0.0));
    const __m256d res = _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(weight_a), va),
                                      _mm256_mul_pd(_mm256_set1_pd(weight_b), vb));
    Quatd out;
    _mm256_storeu_pd(&out.x, res);
    return out;
#else
    const f64 bx = flip ? -unit_b.x : unit_b.x;
    const f64 by = flip ? -unit_b.y : unit_b.y;
    const f64 bz = flip ? -unit_b.z : unit_b.z;
    const f64 bw = flip ? -unit_b.w : unit_b.w;
    return {weight_a * unit_a.x + weight_b * bx,
            weight_a * unit_a.y + weight_b * by,
            weight_a * unit_a.z + weight_b * bz,
            weight_a * unit_a.w + weight_b * bw};
#endif
}
#else
[[nodiscard]] inline Quatd slerp(const Quatd& unit_a, const Quatd& unit_b, f64 t) noexcept {
    return detail::slerp_f64_fallback(unit_a, unit_b, t);
}
#endif

[[nodiscard]] constexpr Quatd to_f64(Quat q) noexcept {
    const Vec4d v = to_f64(Vec4{q.x, q.y, q.z, q.w});
    return {v.x, v.y, v.z, v.w};
}

[[nodiscard]] constexpr Quat to_f32(const Quatd& q) noexcept {
    const Vec4 v = to_f32(Vec4d{q.x, q.y, q.z, q.w});
    return {v.x, v.y, v.z, v.w};
}

}
