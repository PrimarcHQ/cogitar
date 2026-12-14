#include <float.h>

#ifdef __cplusplus
namespace hx::math::fast::f32_detail {
#endif

// Included after the scalar or per-ISA primitives. All arithmetic stays in binary32.
HX_FAST_F32_INLINE ff f_neg(ff x) { return f_from_bits(u_xor(f_bits(x), u_splat(0x80000000u))); }
HX_FAST_F32_INLINE ff f_abs(ff x) { return f_from_bits(u_and(f_bits(x), u_splat(0x7fffffffu))); }
HX_FAST_F32_INLINE ff f_flip_sign(ff a, ff b) {
    return f_from_bits(u_xor(f_bits(a), u_and(f_bits(b), u_splat(0x80000000u))));
}
HX_FAST_F32_INLINE fm f_between(ff x, float lo, float hi) {
    return m_and(f_le(f_splat(lo), x), f_le(x, f_splat(hi)));
}

HX_FAST_F32_INLINE fm valid_trig(ff x) { return f_le(f_abs(x), f_splat(32.0f)); }
HX_FAST_F32_INLINE fm valid_sin(ff x) { return valid_trig(x); }
HX_FAST_F32_INLINE fm valid_cos(ff x) { return valid_trig(x); }
HX_FAST_F32_INLINE fm valid_tan(ff x) { return valid_trig(x); }
HX_FAST_F32_INLINE fm valid_asin(ff x) { return f_le(f_abs(x), f_splat(1.0f)); }
HX_FAST_F32_INLINE fm valid_acos(ff x) { return valid_asin(x); }
HX_FAST_F32_INLINE fm valid_atan(ff x) { return f_le(f_abs(x), f_splat(FLT_MAX)); }
HX_FAST_F32_INLINE fm valid_atan2(ff y, ff x) {
    return m_and(f_is_pos_normal(f_abs(y)), f_is_pos_normal(f_abs(x)));
}
HX_FAST_F32_INLINE fm valid_exp(ff x) { return f_le(f_abs(x), f_splat(80.0f)); }
HX_FAST_F32_INLINE fm valid_log(ff x) { return f_is_pos_normal(x); }
HX_FAST_F32_INLINE fm valid_pow(ff x, ff y) {
    return m_and(f_between(x, 0.4f, 2.5f), f_le(f_abs(y), f_splat(2.0f)));
}

typedef struct {
    ff value;
    ff encoded;
} FastQuotient;

HX_FAST_F32_INLINE FastQuotient fast_quotient(ff x) {
#if defined(__cplusplus) || HX_FAST_WIDTH == 1
    // All quotients have |x| < 116. At this bias the spacing is one, so nearest-even
    // rounding leaves the signed integer's low bits in the significand, even for x < 0.
    const ff biased = x + 0x1.8p23f;
    const FastQuotient result = {biased - 0x1.8p23f, biased};
#else
    const ff rounded = f_round(x);
    const FastQuotient result = {rounded, rounded};
#endif
    return result;
}

// Keep SIMD conversion at its original use site, out of the polynomial's live registers.
HX_FAST_F32_INLINE fu quotient_low_bits(FastQuotient q) {
#if defined(__cplusplus) || HX_FAST_WIDTH == 1
    return f_bits(q.encoded);
#else
    return u_from_integral(q.encoded);
#endif
}

#if !(defined(__cplusplus) || HX_FAST_WIDTH == 1)
HX_FAST_F32_INLINE ff sin_poly(ff r) {
    const ff z = f_mul(r, r);
    const ff z2 = f_mul(z, z);
    const ff p0 = f_madd(f_splat(0x1.111110p-7f), z, f_splat(-0x1.555556p-3f));
    const ff p1 = f_madd(f_splat(0x1.719692p-19f), z, f_splat(-0x1.a01906p-13f));
    const ff hi = f_madd(f_splat(-0x1.9db1ccp-26f), z2, p1);
    const ff p = f_madd(hi, z2, p0);
    return f_madd(p, f_mul(r, z), r);
}
#endif

HX_FAST_F32_INLINE ff eval_sin(ff x) {
#if defined(__cplusplus) || HX_FAST_WIDTH == 1
    // Small angles avoid binary64 conversions and table reduction; the factored form preserves -0.0f.
    if (HX_EXPECT(f_lt(f_abs(x), f_splat(0x1.921fb6p-1f)), 0)) {
        const ff z = f_mul(x, x);
        const ff z2 = f_mul(z, z);
        const ff lo = f_mul(x, f_madd(f_splat(-0x1.555546p-3f), z, f_splat(1.0f)));
        const ff hi = f_mul(f_madd(f_splat(-0x1.9943e0p-13f), z, f_splat(0x1.11073ap-7f)),
                            f_mul(x, z2));
        return f_add(lo, hi);
    }
    // Reducing modulo pi/32 in binary64 keeps |r| <= pi/64 so one reduction step and a
    // degree-3 polynomial suffice; x is nonzero here so signed reduction needs no sign fixup.
    const double d = (double)x;
    const double y = d_mul(d, 0x1.45f306dc9c883p+3);
    const double biased = y + 0x1.8p52;
    const double q = biased - 0x1.8p52;
    const uint32_t idx = (uint32_t)d_bits(biased) & 63u;
    const double sin_k = cogitar_fast_f32_sin_tab[idx];
    const double cos_k = cogitar_fast_f32_sin_tab[idx + 16u];
    const double sc2 = d_mul(sin_k, -0x1.ffea325918c99p-2);
    const double cc3 = d_mul(cos_k, -0x1.554c9cac2c0c5p-3);
    const double r = d - d_mul(q, 0x1.921fb54442d18p-4);
    const double z = d_mul(r, r);
    const double p0 = sin_k + d_mul(cos_k, r);
    const double p1 = sc2 + d_mul(cc3, r);
    return (float)(p0 + d_mul(p1, z));
#else
    // Reducing modulo pi needs one minimax polynomial and flips sign via the quotient's low bit.
    const ff a = f_abs(x);
    const FastQuotient quotient = fast_quotient(f_mul(a, f_splat(0x1.45f306p-2f)));
    const ff q = quotient.value;
    ff r = f_madd(q, f_splat(-0x1.921f00p1f), a);
    r = f_madd(q, f_splat(-0x1.6a8800p-16f), r);
    r = f_madd(q, f_splat(-0x1.0b4612p-33f), r);
    const ff value = sin_poly(r);
    const fu sign_flip = u_shl31(quotient_low_bits(quotient));
    return f_flip_sign(f_from_bits(u_xor(f_bits(value), sign_flip)), x);
#endif
}

HX_FAST_F32_INLINE ff eval_cos(ff x) {
#if defined(__cplusplus) || HX_FAST_WIDTH == 1
    // Small angles avoid binary64 conversions and table reduction with a degree-6 minimax fit.
    if (HX_EXPECT(f_lt(f_abs(x), f_splat(0x1.921fb6p-1f)), 0)) {
        const ff z = f_mul(x, x);
        const ff z2 = f_mul(z, z);
        const ff lo = f_madd(f_splat(-0x1.ffffb2p-2f), z, f_splat(1.0f));
        const ff hi = f_mul(f_madd(f_splat(-0x1.644d62p-10f), z, f_splat(0x1.553e80p-5f)), z2);
        return f_add(lo, hi);
    }
    // Shifting the pi/32 table index by 16 evaluates cos(x) with the exact same critical path.
    const double d = (double)x;
    const double y = d_mul(d, 0x1.45f306dc9c883p+3);
    const double biased = y + 0x1.8p52;
    const double q = biased - 0x1.8p52;
    const uint32_t idx = ((uint32_t)d_bits(biased) + 16u) & 63u;
    const double sin_k = cogitar_fast_f32_sin_tab[idx];
    const double cos_k = cogitar_fast_f32_sin_tab[idx + 16u];
    const double sc2 = d_mul(sin_k, -0x1.ffea325918c99p-2);
    const double cc3 = d_mul(cos_k, -0x1.554c9cac2c0c5p-3);
    const double r = d - d_mul(q, 0x1.921fb54442d18p-4);
    const double z = d_mul(r, r);
    const double p0 = sin_k + d_mul(cos_k, r);
    const double p1 = sc2 + d_mul(cc3, r);
    return (float)(p0 + d_mul(p1, z));
#else
    // Half-integer reduction modulo pi maps cos(|x|) to (-1)^(k+1) * sin(|x| - (k + 0.5) * pi),
    // keeping both split products exact and avoiding a second polynomial.
    const ff a = f_abs(x);
    const FastQuotient quotient = fast_quotient(f_madd(a, f_splat(0x1.45f306p-2f), f_splat(-0.5f)));
    const ff q = f_add(quotient.value, f_splat(0.5f));
    ff r = f_madd(q, f_splat(-0x1.921f00p1f), a);
    r = f_madd(q, f_splat(-0x1.6a8800p-16f), r);
    r = f_madd(q, f_splat(-0x1.0b4612p-33f), r);
    const ff value = sin_poly(r);
    const fu sign_flip = u_xor(u_shl31(quotient_low_bits(quotient)), u_splat(0x80000000u));
    return f_from_bits(u_xor(f_bits(value), sign_flip));
#endif
}

HX_FAST_F32_INLINE ff eval_tan(ff x) {
    const ff a = f_abs(x);
    const FastQuotient quotient = fast_quotient(f_mul(a, f_splat(0x1.45f306p-1f)));
    const ff q = quotient.value;
    const fu qi = quotient_low_bits(quotient);
    ff r = f_madd(q, f_splat(-0x1.921f00p0f), a);
    r = f_madd(q, f_splat(-0x1.6a8800p-17f), r);
    r = f_madd(q, f_splat(-0x1.0b4612p-34f), r);
    const ff z = f_mul(r, r);
    const ff z2 = f_mul(z, z);
    const ff z4 = f_mul(z2, z2);
    const ff p0 = f_madd(f_splat(0x1.11168ep-3f), z, f_splat(0x1.555550p-2f));
    const ff p1 = f_madd(f_splat(0x1.7b8872p-6f), z, f_splat(0x1.b883e4p-5f));
    const ff p2 = f_madd(f_splat(0x1.0e7d68p-7f), z, f_splat(0x1.4db45ep-8f));
    const ff p = f_madd(p2, z4, f_madd(p1, z2, p0));
    const ff t = f_madd(p, f_mul(r, z), r);
    const fm odd = u_eq(u_and(qi, u_splat(1)), u_splat(1));
    const ff res = f_select(odd, f_div(f_splat(-1.0f), t), t);
    return f_flip_sign(res, x);
}

// Minimax polynomial for acos(a) / sqrt(1 - a) on [0, 1] with exact c0 = pi/2.
// Runs in parallel with sqrt(1 - a) so latency is hidden behind the square root.
HX_FAST_F32_INLINE ff acos_poly(ff a) {
    const ff a2 = f_sqr_vec(a);
    const ff a4 = f_sqr_vec(a2);
    const ff p0 = f_madd_vec(f_splat(-0x1.b780d0p-3f), a, f_splat(0x1.921fb6p+0f));
    const ff p1 = f_madd_vec(f_splat(-0x1.9e766ap-5f), a, f_splat(0x1.6caadep-4f));
    const ff p2 = f_madd_vec(f_splat(-0x1.539a22p-6f), a, f_splat(0x1.0ad2b2p-5f));
    const ff p3 = f_madd_vec(f_splat(-0x1.047a5ap-8f), a, f_splat(0x1.6960c4p-7f));
    const ff q0 = f_madd_vec(p1, a2, p0);
    const ff q1 = f_madd_vec(f_madd_vec(f_splat(0x1.66e44ep-11f), a2, p3), a2, p2);
    return f_madd_vec(q1, a4, q0);
}

HX_FAST_F32_INLINE ff eval_asin(ff x) {
    const ff a = f_abs(x);
    const fm small = f_le(a, f_splat(0.5f));
    const ff half_one_minus_a = f_mul_vec(f_sub(f_splat(1.0f), a), f_splat(0.5f));
    // z = r^2 is known before sqrt finishes, so the 5-term polynomial overlaps with sqrt.
    const ff z = f_select(small, f_sqr_vec(a), half_one_minus_a);
    const ff z2 = f_sqr_vec(z);
    const ff p0 = f_madd_vec(f_splat(0x1.332732p-4f), z, f_splat(0x1.55555ep-3f));
    const ff p1 = f_madd_vec(f_splat(0x1.b311d2p-6f), z, f_splat(0x1.70a6bcp-5f));
    const ff hi = f_madd_vec(f_splat(0x1.37fe16p-5f), z2, p1);
    const ff p = f_madd_vec(hi, z2, p0);
    const ff pz = f_mul_vec(p, z);
    const ff root = f_sqrt(half_one_minus_a);
    const ff r = f_select(small, a, f_neg(f_add(root, root)));
    const ff offset = f_select(small, f_splat(0.0f), f_splat(0x1.921fb6p0f));
    const ff value = f_add(offset, f_madd_vec(pz, r, r));
    return f_flip_sign(value, x);
}

HX_FAST_F32_INLINE ff eval_acos(ff x) {
    const ff a = f_abs(x);
    const ff root = f_sqrt(f_sub(f_splat(1.0f), a));
    const ff r = f_mul_vec(root, acos_poly(a));
    return f_select_sign(x, f_sub(f_splat(0x1.921fb6p1f), r), r);
}

HX_FAST_F32_INLINE ff atan_unit(ff r) {
    // Minimax odd residual on [0, 1] evaluated via a balanced Estrin tree.
    const ff z = f_sqr_vec(r);
    const ff z2 = f_sqr_vec(z);
    const ff z4 = f_sqr_vec(z2);
    const ff p0 = f_madd_vec(f_splat(0x1.9992b0p-3f), z, f_splat(-0x1.55554ep-2f));
    const ff p1 = f_madd_vec(f_splat(0x1.bd0fbep-4f), z, f_splat(-0x1.23fbfap-3f));
    const ff p2 = f_madd_vec(f_splat(0x1.90b4c4p-5f), z, f_splat(-0x1.48139ap-4f));
    const ff p3 = f_madd_vec(f_splat(0x1.fad23ap-9f), z, f_splat(-0x1.481e44p-6f));
    const ff q0 = f_madd_vec(p1, z2, p0);
    const ff q1 = f_madd_vec(p3, z2, p2);
    const ff p = f_madd_vec(q1, z4, q0);
    return f_madd_vec(p, f_mul_vec(r, z), r);
}

HX_FAST_F32_INLINE ff eval_atan(ff x) {
#if defined(__cplusplus) || HX_FAST_WIDTH == 1
    // Three-interval fold keeps |r| <= tan(pi/8) so a 5-term Estrin polynomial lowers
    // single-call latency while staying branchless and vectorizable.
    const ff a = f_abs(x);
    const fm gt_lo = f_lt(f_splat(0x1.a8279ap-2f), a);
    const fm gt_hi = f_lt(f_splat(0x1.3504f4p+1f), a);
    const ff num = f_select(gt_hi, f_splat(-1.0f), f_sub(a, f_splat(1.0f)));
    const ff den = f_select(gt_hi, a, f_add(a, f_splat(1.0f)));
    const ff r = f_select(gt_lo, f_div(num, den), a);
    const ff z = f_sqr_vec(r);
    const ff z2 = f_sqr_vec(z);
    const ff p0 = f_madd_vec(f_splat(0x1.999730p-3f), z, f_splat(-0x1.555554p-2f));
    const ff p1 = f_madd_vec(f_splat(0x1.b81030p-4f), z, f_splat(-0x1.242036p-3f));
    const ff hi = f_madd_vec(f_splat(-0x1.08455ep-4f), z2, p1);
    const ff p = f_madd_vec(hi, z2, p0);
    const ff theta = f_madd_vec(p, f_mul_vec(r, z), r);
    const ff offset = f_select(gt_hi, f_splat(0x1.921fb6p0f),
                               f_select(gt_lo, f_splat(0x1.921fb6p-1f), f_splat(0.0f)));
    return f_flip_sign(f_add(offset, theta), x);
#else
    // Fold |x| > 1 via min(|x|, 1 / max(|x|, 1)) with no blend before the polynomial.
    const ff a = f_abs(x);
    const ff d = f_max(a, f_splat(1.0f));
    const ff r = f_min(a, f_div(f_splat(1.0f), d));
    const ff theta = atan_unit(r);
    const fm gt = f_lt(f_splat(1.0f), a);
    return f_flip_sign(f_select(gt, f_sub(f_splat(0x1.921fb6p0f), theta), theta), x);
#endif
}

HX_FAST_F32_INLINE ff atan_unit_scalar_nomul(ff r) {
    const ff z = f_mul(r, r);
    const ff z2 = f_mul(z, z);
    const ff z4 = f_mul(z2, z2);
    const ff p0 = f_madd(f_splat(0x1.9992b0p-3f), z, f_splat(-0x1.55554ep-2f));
    const ff p1 = f_madd(f_splat(0x1.bd0fbep-4f), z, f_splat(-0x1.23fbfap-3f));
    const ff p2 = f_madd(f_splat(0x1.90b4c4p-5f), z, f_splat(-0x1.48139ap-4f));
    const ff p3 = f_madd(f_splat(0x1.fad23ap-9f), z, f_splat(-0x1.481e44p-6f));
    const ff q0 = f_madd(p1, z2, p0);
    const ff q1 = f_madd(p3, z2, p2);
    const ff p = f_madd(q1, z4, q0);
    return f_madd(p, f_mul(r, z), r);
}

HX_FAST_F32_INLINE ff eval_atan2(ff y, ff x) {
    const ff a = f_abs(x);
    const ff b = f_abs(y);
    const ff large = f_max(a, b);
    const ff small = f_min(a, b);
    const ff r = f_div(small, large);
#if defined(__cplusplus) || HX_FAST_WIDTH == 1
    const ff theta = atan_unit_scalar_nomul(r);
#else
    const ff theta = atan_unit(r);
#endif
    const ff value = f_select(f_le(b, a), theta, f_sub(f_splat(0x1.921fb6p0f), theta));
    return f_flip_sign(f_select_sign(x, f_sub(f_splat(0x1.921fb6p1f), value), value), y);
}

HX_FAST_F32_INLINE ff eval_exp(ff x) {
#if defined(__cplusplus) || HX_FAST_WIDTH == 1
    // Reducing modulo ln(2)/64 keeps |r| <= ln(2)/128 so a degree-2 binary32 polynomial
    // avoids binary64 conversions and stays <= 2 ULP across [-80, 80].
    const float y = f_mul(x, 0x1.715476p+6f);
    const float q = f_round_nearest(y);
    const int32_t ki = f_to_i32_nearest(y);
    const uint32_t idx = (uint32_t)ki & 63u;
    const uint32_t shift = (uint32_t)((ki - (int32_t)idx) / 64) << 23;
    const float scale = f_from_bits(f_bits(cogitar_fast_f32_exp2_f32[idx]) + shift);
    const float sc2 = f_mul(scale, 0.5f);
    const float r = (x - f_mul(q, 0x1.628000p-7f)) - f_mul(q, 0x1.90bfbep-17f);
    const float r2 = f_mul(r, r);
    const float p0 = scale + f_mul(scale, r);
    return p0 + f_mul(sc2, r2);
#else
    // The domain keeps both the result and the reconstructed power of two normal.
    const FastQuotient quotient = fast_quotient(f_mul(x, f_splat(0x1.715476p0f)));
    const ff q = quotient.value;
    ff r = f_madd(q, f_splat(-0x1.62e4p-1f), x);
    r = f_madd(q, f_splat(-0x1.7f7d1cp-20f), r);
    const ff r2 = f_mul(r, r);
    const ff p0 = f_madd(f_splat(0x1.5554dep-3f), r, f_splat(0x1.000000p-1f));
    const ff p1 = f_madd(f_splat(0x1.120b62p-7f), r, f_splat(0x1.55551ap-5f));
    const ff hi = f_madd(f_splat(0x1.6d10fcp-10f), r2, p1);
    const ff p = f_madd(hi, r2, p0);
    const ff poly = f_add(f_splat(1.0f), f_madd(p, r2, r));
    const fu exponent = u_add(u_splat(127), quotient_low_bits(quotient));
    return f_mul(poly, f_from_bits(u_shl23(exponent)));
#endif
}

#if defined(__cplusplus) || HX_FAST_WIDTH == 1
HX_FAST_F32_INLINE double eval_log_scalar_f64(float x) {
    // 65-point table on [1, 2] has exact endpoints (1.0 and 2.0) so inputs near 1.0 suffer no
    // cancellation and |r| <= 1/128 needs only a degree-3 polynomial.
    const uint32_t bits = f_bits(x);
    const int32_t e = (int32_t)(bits >> 23) - 127;
    const uint32_t idx = ((bits & 0x007fffffu) + 0x00010000u) >> 17;
    const double m = f_log_mantissa_to_double(x);
    const double inv_m = cogitar_fast_f32_log_inv[idx];
    const double log_base = d_mul((double)e, 0x1.62e42fefa39efp-1) + cogitar_fast_f32_log_val[idx];
    const double r = d_mul(m, inv_m) - 1.0;
    const double r2 = d_mul(r, r);
    const double p0 = log_base + r;
    const double p1 = -0.5 + d_mul(0x1.5555555555555p-2, r);
    return p0 + d_mul(p1, r2);
}

HX_FAST_F32_INLINE ff eval_log_with_bias(fu bits, fu exp_bias) {
    // Factored symmetric [2/3] minimax rational on [sqrt(2)/2, sqrt(2)] in residual form
    // u - u^2 * (m + a1) * (m + a2) / ((m + 1) * (m + q1) * (m + q2)): all roots are negative,
    // no product feeds an addition so FMA contraction cannot occur, and no table loads are needed.
    const fu bits_adj = u_add(bits, u_splat(0x00800000u - 0x003504f4u));
    const fu scale = u_sub(u_shr23(bits_adj), u_add(u_splat(127u), exp_bias));
    const ff m = f_from_bits(u_add(u_and(bits_adj, u_splat(0x007fffffu)), u_splat(0x3f3504f4u)));
    const ff e = f_from_integer(scale);
    const ff u = f_sub(m, f_splat(1.0f));
    const ff u2 = f_sqr_vec(u);
    const ff num = u2 * (f_add(m, f_splat(0x1.cd92eep-2f)) * f_add(m, f_splat(0x1.7c50bap+2f)));
    const ff den = (f_add(m, f_splat(1.0f)) * f_add(m, f_splat(0x1.01be14p-3f)))
                 * f_add(m, f_splat(0x1.fc89e2p+2f));
    const ff tail = f_div(num, den);
    // Both ln2 parts have <= 16 significant bits so e * ln2_{hi,lo} is exact for |e| <= 150.
    const ff base = f_madd_vec(e, f_splat(0x1.62e400p-1f),
                               f_madd_vec(e, f_splat(0x1.7f7ep-20f), u));
    return f_sub(base, tail);
}

HX_FAST_F32_INLINE ff eval_log(ff x) {
    return eval_log_with_bias(f_bits(x), u_splat(0u));
}

HX_FAST_F32_INLINE ff eval_pow(ff x, ff y) {
    // Keeping the intermediate y * log(x) in binary64 eliminates a round-trip and stays <= 1 ULP.
    const double d = d_mul((double)y, eval_log_scalar_f64(x));
    const double yd = d_mul(d, 0x1.71547652b82fep+6);
    const double q = d_round_nearest(yd);
    const int32_t ki = d_to_i32_nearest(yd);
    const uint32_t idx = (uint32_t)ki & 63u;
    const uint64_t shift = (uint64_t)(int64_t)((ki - (int32_t)idx) / 64) << 52;
    const double scale = d_from_bits(d_bits(cogitar_fast_f32_exp2_f64[idx]) + shift);
    const double sc2 = d_mul(scale, 0.5);
    const double r = d - d_mul(q, 0x1.62e42fefa39efp-7);
    const double r2 = d_mul(r, r);
    const double p0 = scale + d_mul(scale, r);
    return (float)(p0 + d_mul(sc2, r2));
}
#else
HX_FAST_F32_INLINE ff eval_log(ff x) {
    const fu bits = f_bits(x);
    // Carry into the exponent exactly when the significand exceeds rounded sqrt(2).
    const fu scale = u_sub(u_shr23(u_add(bits, u_splat(0x00800000u - 0x003504f4u))), u_splat(127));
    const ff fraction = f_from_bits(u_sub(bits, u_shl23(scale)));
    const ff e = f_from_integer(scale);
    // u = fraction - 1 is exact by Sterbenz and needs no division.
    const ff u = f_sub(fraction, f_splat(1.0f));
    const ff u2 = f_sqr_vec(u);
    const ff u4 = f_sqr_vec(u2);
    const ff p0 = f_madd_vec(f_splat(0x1.555554p-2f), u, f_splat(-0x1.fffffep-2f));
    const ff p1 = f_madd_vec(f_splat(0x1.99a012p-3f), u, f_splat(-0x1.00020cp-2f));
    const ff p2 = f_madd_vec(f_splat(0x1.22ea5ap-3f), u, f_splat(-0x1.548382p-3f));
    const ff p3 = f_madd_vec(f_splat(0x1.048f72p-3f), u, f_splat(-0x1.0cda32p-3f));
    const ff q0 = f_madd_vec(p1, u2, p0);
    const ff q1 = f_madd_vec(f_madd_vec(f_splat(-0x1.3a4ff6p-4f), u2, p3), u2, p2);
    const ff p = f_madd_vec(q1, u4, q0);
    const ff log_m = f_madd_vec(p, u2, u);
    const ff low = f_madd_vec(e, f_splat(0x1.7f7d1cp-20f), log_m);
    return f_madd_vec(e, f_splat(0x1.62e4p-1f), low);
}

HX_FAST_F32_INLINE ff eval_pow(ff x, ff y) {
    // Bounding |y log(x)| limits the propagation of the binary32 logarithm's error.
    return eval_exp(f_mul(y, eval_log(x)));
}
#endif

#ifdef __cplusplus
}
#endif
