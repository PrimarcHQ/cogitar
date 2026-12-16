#include "cogitar/math/quatd.hpp"

#include "cogitar/base/assert.hpp"
#include "cogitar/base/compiler.h"
#include "cogitar/math/transcendental.hpp"
#include "batch_kernels.h"
#include "scalar_kernels.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

#if defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
#include <immintrin.h>
#endif

namespace hx::math {
namespace {

Quatd flipped(const Quatd& q) noexcept {
    return {-q.x, -q.y, -q.z, -q.w};
}

Quatd normalized_blend(const Quatd& a, const Quatd& b, f64 t) noexcept {
    const Quatd blend{a.x + (b.x - a.x) * t,
                      a.y + (b.y - a.y) * t,
                      a.z + (b.z - a.z) * t,
                      a.w + (b.w - a.w) * t};
    return normalize(blend);
}

#if HX_ASSERT_LEVEL >= 1
[[gnu::noinline, gnu::cold]] void assert_slerp_preconditions(const Quatd& unit_a,
                                                             const Quatd& unit_b, f64 t) noexcept {
    HX_ASSERT(std::isfinite(t));
    HX_ASSERT(t >= 0.0 && t <= 1.0);
    HX_ASSERT(is_finite(unit_a));
    HX_ASSERT(is_finite(unit_b));
    HX_ASSERT(std::fabs(dot(unit_a, unit_a) - 1.0) <= unit_quatd_tolerance);
    HX_ASSERT(std::fabs(dot(unit_b, unit_b) - 1.0) <= unit_quatd_tolerance);
}
#endif

// Unfused Veltkamp-Dekker exact product (zero FMA, bit-identical across all x86/arm64 tiers).
HX_FORCE_INLINE void exact_mul_f64(f64 a, f64 b, f64& hi, f64& lo) noexcept {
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

// Fast 0-ULP binary64 acos for x in [0, 1]; falls back to hx::math::acos on tiny/hard inputs.
HX_FORCE_INLINE f64 acos_f64_unit(f64 x) noexcept {
    if (HX_EXPECT(x > 0x1p-15 && x < 1.0, 1)) {
        f64 t, z, zl, f0h, f0l, eps;
        u64 j;
        if (x > 0.5) {
            const f64 tb = 2.0 - 2.0 * x;
            const f64 biased = tb * 0x1p5 + 0x1.8p52;
            const f64 jb = biased - 0x1.8p52;
            j = std::bit_cast<u64>(biased) & 63u;
            z = std::sqrt(tb);
            f64 z2h, z2l;
            exact_mul_f64(z, z, z2h, z2l);
            zl = ((z2h - tb) + z2l) * ((-0.5 / tb) * z);
            t = 0.25 * tb - jb * 0x1p-7;
            f0h = 0.0;
            f0l = 0.0;
            eps = std::fabs(z * t) * 0x1.8cp-52 + 0x1p-105;
        } else {
            f64 x2h, x2l;
            exact_mul_f64(x, x, x2h, x2l);
            const f64 biased = x2h * 0x1p7 + 0x1.8p52;
            const f64 js = biased - 0x1.8p52;
            j = std::bit_cast<u64>(biased) & 63u;
            t = (x2h - js * 0x1p-7) + x2l;
            z = -x;
            zl = 0.0;
            f0h = 0x1.921fb54442d18p+0;
            f0l = 0x1.1a62633145c07p-54;
            eps = (z * t) * 0x1.81p-52;
        }
        const double* c = cogitar_core_math_asin_cc[j];
        const f64 t2 = t * t;
        const f64 d = t * ((c[2] + t * c[3]) + t2 * ((c[4] + t * c[5]) + t2 * (c[6] + t * c[7])));
        f64 mh, ml;
        exact_mul_f64(z, c[0], mh, ml);
        const f64 fl = (z * (c[1] + d) + zl * c[0]) + ml;
        const f64 sh = f0h + mh;
        const f64 sl = (f0l + fl) + (mh - (sh - f0h));
        const f64 lb = sh + (sl - eps);
        const f64 ub = sh + (sl + eps);
        if (HX_EXPECT(lb == ub, 1)) return lb;
    }
    return hx::math::acos(x);
}

#if defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
HX_FORCE_INLINE void exact_mul_pd(__m128d a, __m128d b, __m128d& hi, __m128d& lo) noexcept {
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

HX_FORCE_INLINE __m128d mul_dd_pd(__m128d xh, __m128d xl, __m128d ch, __m128d cl,
                                  __m128d& l) noexcept {
    __m128d ph, pl;
    exact_mul_pd(xh, ch, ph, pl);
    l = _mm_add_pd(_mm_add_pd(_mm_mul_pd(xh, cl), _mm_mul_pd(xl, ch)), pl);
    return ph;
}

// 2-lane SSE2 zero-FMA sin pair for angles in [2^-26, pi/2]; exact 0-ULP match to hx_sin_pair.
HX_FORCE_INLINE CogitarSinPairF64 sin_pair_f64_fast(f64 x, f64 y) noexcept {
    if (HX_EXPECT(x >= 0x1p-26 && y >= 0x1p-26 && x < 2.0 && y < 2.0, 1)) {
        const __m128d ax = _mm_set_pd(y, x);
        const __m128d bias = _mm_set1_pd(0x1.8p52);
        const __m128d biased = _mm_add_pd(_mm_mul_pd(ax, _mm_set1_pd(0x1.45f306dc9c883p+12)), bias);
        const __m128d k = _mm_sub_pd(biased, bias);
        // k <= 5216 (< 2^13): 3-piece exact reduction without FMA or Dekker split.
        const __m128d r0 = _mm_add_pd(ax, _mm_mul_pd(k, _mm_set1_pd(-0x1.921fb00000000p-13)));
        const __m128d r1 = _mm_add_pd(r0, _mm_mul_pd(k, _mm_set1_pd(-0x1.5110b00000000p-35)));
        const __m128d r = _mm_add_pd(r1, _mm_mul_pd(k, _mm_set1_pd(-0x1.18469898cc517p-57)));
        const __m128d r2 = _mm_mul_pd(r, r);
        const __m128i j = _mm_castpd_si128(biased);
        const u64 j0 = static_cast<u64>(_mm_cvtsi128_si64(j));
        const u64 j1 = static_cast<u64>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(j, j)));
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
        const __m128d s1h = mul_dd_pd(u10, u11, u22, u23, s1l);
        const __m128d s2h = mul_dd_pd(u20, u21, u12, u13, s2l);
        const __m128d sh_sum = _mm_add_pd(s1h, s2h);
        const __m128d sl =
            _mm_add_pd(_mm_add_pd(s1l, s2l), _mm_sub_pd(s2h, _mm_sub_pd(sh_sum, s1h)));
        const __m128d ch_sum = _mm_sub_pd(_mm_mul_pd(u12, u22), _mm_mul_pd(u10, u20));
        const __m128d sh = _mm_mul_pd(
            r, _mm_sub_pd(_mm_set1_pd(1.0), _mm_mul_pd(_mm_set1_pd(0x1.55555553068fp-3), r2)));
        const __m128d ch = _mm_mul_pd(
            r2, _mm_add_pd(_mm_set1_pd(-0.5), _mm_mul_pd(_mm_set1_pd(0x1.55555553bfd3p-5), r2)));
        const __m128d fl =
            _mm_add_pd(_mm_add_pd(sl, _mm_mul_pd(sh_sum, ch)), _mm_mul_pd(ch_sum, sh));
        const __m128d eps = _mm_set1_pd(0x1.dep-64);
        const __m128d lb = _mm_add_pd(sh_sum, _mm_sub_pd(fl, eps));
        const __m128d ub = _mm_add_pd(sh_sum, _mm_add_pd(fl, eps));
        if (HX_EXPECT(_mm_movemask_pd(_mm_cmpeq_pd(lb, ub)) == 3, 1)) {
            alignas(16) double out[2];
            _mm_store_pd(out, lb);
            return {out[0], out[1]};
        }
    }
    return HX_SCALAR_KERNEL(sin_pair_f64)(x, y);
}
#else
HX_FORCE_INLINE CogitarSinPairF64 sin_pair_f64_fast(f64 x, f64 y) noexcept {
    return HX_SCALAR_KERNEL(sin_pair_f64)(x, y);
}
#endif

}

Quatd quat_from_axis_angle(const Vec3d& unit_axis, f64 angle_rad) noexcept {
    HX_ASSERT(is_unit(unit_axis));
    HX_ASSERT(std::isfinite(angle_rad));
    const f64 half_angle_rad = angle_rad * 0.5;
    const f64 sine = hx::math::sin(half_angle_rad);
    const f64 cosine = hx::math::cos(half_angle_rad);
    return {unit_axis.x * sine, unit_axis.y * sine, unit_axis.z * sine, cosine};
}

Quatd nlerp(const Quatd& a, const Quatd& b, f64 t) noexcept {
    HX_ASSERT(std::isfinite(t));
    HX_ASSERT(is_finite(a));
    HX_ASSERT(is_finite(b));
    return normalized_blend(a, dot(a, b) < 0.0 ? flipped(b) : b, t);
}

Quatd slerp(const Quatd& unit_a, const Quatd& unit_b, f64 t) noexcept {
#if HX_ASSERT_LEVEL >= 1
    const f64 dot_a = dot(unit_a, unit_a);
    const f64 dot_b = dot(unit_b, unit_b);
    if (HX_EXPECT(!(t >= 0.0 && t <= 1.0 && std::fabs(dot_a - 1.0) <= unit_quatd_tolerance &&
                    std::fabs(dot_b - 1.0) <= unit_quatd_tolerance),
                  0)) {
        assert_slerp_preconditions(unit_a, unit_b, t);
    }
#endif
    f64 cos_omega = dot(unit_a, unit_b);
    const bool flip = cos_omega < 0.0;
    const Quatd b = flip ? flipped(unit_b) : unit_b;
    cos_omega = std::clamp(std::fabs(cos_omega), 0.0, 1.0);
    if (HX_EXPECT(1.0 - cos_omega <= static_cast<f64>(slerp_near_parallel_one_minus_dot), 0)) {
        return normalized_blend(unit_a, b, t);
    }
    const f64 inv_sin_omega = 1.0 / std::sqrt((1.0 - cos_omega) * (1.0 + cos_omega));
    const f64 omega = acos_f64_unit(cos_omega);
    const auto [sine_a, sine_b] = sin_pair_f64_fast((1.0 - t) * omega, t * omega);
    const f64 weight_a = sine_a * inv_sin_omega;
    const f64 weight_b = sine_b * inv_sin_omega;
#if defined(HX_CPU_X86) && defined(__AVX2__) && !defined(HX_SIMD_FORCE_SCALAR)
    const __m256d va = _mm256_loadu_pd(&unit_a.x);
    const __m256d vb = _mm256_loadu_pd(&b.x);
    const __m256d res = _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(weight_a), va),
                                      _mm256_mul_pd(_mm256_set1_pd(weight_b), vb));
    Quatd out;
    _mm256_storeu_pd(&out.x, res);
    return out;
#else
    return {weight_a * unit_a.x + weight_b * b.x,
            weight_a * unit_a.y + weight_b * b.y,
            weight_a * unit_a.z + weight_b * b.z,
            weight_a * unit_a.w + weight_b * b.w};
#endif
}

}
