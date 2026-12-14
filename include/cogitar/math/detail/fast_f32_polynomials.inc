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

HX_FAST_F32_INLINE ff sin_poly(ff r) {
    const ff z = f_mul(r, r);
    const ff z2 = f_mul(z, z);
    const ff p0 = f_madd(f_splat(0x1.111110p-7f), z, f_splat(-0x1.555556p-3f));
    const ff p1 = f_madd(f_splat(0x1.719692p-19f), z, f_splat(-0x1.a01906p-13f));
    const ff hi = f_madd(f_splat(-0x1.9db1ccp-26f), z2, p1);
    const ff p = f_madd(hi, z2, p0);
    return f_madd(p, f_mul(r, z), r);
}

HX_FAST_F32_INLINE ff eval_sin(ff x) {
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
}

HX_FAST_F32_INLINE ff eval_cos(ff x) {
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
    const ff res = f_select(odd, f_div_approx(f_splat(-1.0f), t), t);
    return f_flip_sign(res, x);
}

HX_FAST_F32_INLINE ff asin_reduced(ff x) {
    const ff z = f_mul(x, x);
    const ff z2 = f_mul(z, z);
    const ff p0 = f_madd(f_splat(0x1.332732p-4f), z, f_splat(0x1.55555ep-3f));
    const ff p1 = f_madd(f_splat(0x1.b311d2p-6f), z, f_splat(0x1.70a6bcp-5f));
    const ff hi = f_madd(f_splat(0x1.37fe16p-5f), z2, p1);
    const ff p = f_madd(hi, z2, p0);
    return f_madd(p, f_mul(x, z), x);
}

HX_FAST_F32_INLINE ff eval_asin(ff x) {
    const ff a = f_abs(x);
    const fm small = f_le(a, f_splat(0.5f));
    // The square-root identity keeps the polynomial argument at most one half.
    const ff root = f_sqrt(f_mul(f_sub(f_splat(1.0f), a), f_splat(0.5f)));
    const ff s = asin_reduced(f_select(small, a, root));
    const ff value = f_select(small, s, f_madd(f_splat(-2.0f), s, f_splat(0x1.921fb6p0f)));
    return f_flip_sign(value, x);
}

HX_FAST_F32_INLINE ff eval_acos(ff x) {
    const ff a = f_abs(x);
    const fm small = f_le(a, f_splat(0.5f));
    const ff root = f_sqrt(f_mul(f_sub(f_splat(1.0f), a), f_splat(0.5f)));
    const ff s = asin_reduced(f_select(small, a, root));
    const ff twice = f_add(s, s);
    const ff large = f_select(f_le(f_splat(0.0f), x), twice, f_sub(f_splat(0x1.921fb6p1f), twice));
    return f_select(small, f_sub(f_splat(0x1.921fb6p0f), f_flip_sign(s, x)), large);
}

HX_FAST_F32_INLINE ff atan_poly(ff r) {
    // Minimax odd residual on [-tan(pi/8), tan(pi/8)], evaluated via Estrin.
    const ff z = f_mul(r, r);
    const ff z2 = f_mul(z, z);
    const ff p0 = f_madd(f_splat(0x1.999730p-3f), z, f_splat(-0x1.555554p-2f));
    const ff p1 = f_madd(f_splat(0x1.b81030p-4f), z, f_splat(-0x1.242036p-3f));
    const ff hi = f_madd(f_splat(-0x1.08455ep-4f), z2, p1);
    const ff p = f_madd(hi, z2, p0);
    return f_madd(p, f_mul(r, z), r);
}

HX_FAST_F32_INLINE ff eval_atan(ff x) {
    // Three-interval reduction folds |x| into [-tan(pi/8), tan(pi/8)] with a single division.
    const ff a = f_abs(x);
    const fm gt_lo = f_lt(f_splat(0x1.a8279ap-2f), a);
    const fm gt_hi = f_lt(f_splat(0x1.3504f4p+1f), a);
    const ff num = f_select(gt_hi, f_splat(-1.0f), f_sub(a, f_splat(1.0f)));
    const ff den = f_select(gt_hi, a, f_add(a, f_splat(1.0f)));
    const ff r = f_select(gt_lo, f_div_approx(num, den), a);
    const ff offset = f_select(gt_hi, f_splat(0x1.921fb6p0f),
                               f_select(gt_lo, f_splat(0x1.921fb6p-1f), f_splat(0.0f)));
    return f_flip_sign(f_add(offset, atan_poly(r)), x);
}

HX_FAST_F32_INLINE ff eval_atan2(ff y, ff x) {
    const ff a = f_abs(x);
    const ff b = f_abs(y);
    const fm small_y = f_le(b, a);
    const ff large = f_select(small_y, a, b);
    const ff small = f_select(small_y, b, a);
#if defined(__cplusplus) || HX_FAST_WIDTH == 1
    // Scalar keeps one division and a branchless unit-interval polynomial in two parallel chains.
    const ff r = f_div(small, large);
    const ff z = f_mul(r, r);
    const ff w = f_mul(z, z);
    ff odd = f_madd(0x1.86406cp-10f, w, 0x1.aefb2cp-6f);
    ff even = f_madd(-0x1.2ba6b6p-7f, w, -0x1.9115a4p-5f);
    odd = f_madd(odd, w, 0x1.2006f8p-4f);
    even = f_madd(even, w, -0x1.6dd8fep-4f);
    odd = f_madd(odd, w, 0x1.c62cdap-4f);
    even = f_madd(even, w, -0x1.248952p-3f);
    odd = f_madd(odd, w, 0x1.999956p-3f);
    even = f_madd(even, w, -0x1.555556p-2f);
    const ff theta = f_madd(f_madd(odd, z, even), f_mul(r, z), r);
#else
    // Folding (s/l - 1)/(s/l + 1) directly as (s - l)/(s + l) avoids a second division.
    // Keep s + l below 2^126 so hardware reciprocal approximations stay normal.
    const ff scale = f_select(f_le(f_splat(0x1p124f), large), f_splat(0.125f), f_splat(1.0f));
    const ff l = f_mul(large, scale);
    const ff s = f_mul(small, scale);
    const fm mid = f_lt(f_mul(l, f_splat(0x1.a8279ap-2f)), s);
    const ff num = f_select(mid, f_sub(s, l), s);
    const ff den = f_select(mid, f_add(s, l), l);
    const ff t = atan_poly(f_div_approx(num, den));
    const ff theta = f_select(mid, f_add(f_splat(0x1.921fb6p-1f), t), t);
#endif
    const ff value = f_select(small_y, theta, f_sub(f_splat(0x1.921fb6p0f), theta));
    return f_flip_sign(f_select(f_le(f_splat(0.0f), x), value,
                                f_sub(f_splat(0x1.921fb6p1f), value)), y);
}

HX_FAST_F32_INLINE ff eval_exp(ff x) {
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
}

HX_FAST_F32_INLINE ff eval_log(ff x) {
    const fu bits = f_bits(x);
    // Carry into the exponent exactly when the significand exceeds rounded sqrt(2).
    const fu scale = u_sub(u_shr23(u_add(bits, u_splat(0x00800000u - 0x003504f4u))), u_splat(127));
    const ff fraction = f_from_bits(u_sub(bits, u_shl23(scale)));
    const ff e = f_from_integer(scale);
    // u = fraction - 1 is exact by Sterbenz and needs no division.
    const ff u = f_sub(fraction, f_splat(1.0f));
    const ff u2 = f_mul(u, u);
    const ff u4 = f_mul(u2, u2);
    const ff p0 = f_madd(f_splat(0x1.555554p-2f), u, f_splat(-0x1.fffffep-2f));
    const ff p1 = f_madd(f_splat(0x1.99a012p-3f), u, f_splat(-0x1.00020cp-2f));
    const ff p2 = f_madd(f_splat(0x1.22ea5ap-3f), u, f_splat(-0x1.548382p-3f));
    const ff p3 = f_madd(f_splat(0x1.048f72p-3f), u, f_splat(-0x1.0cda32p-3f));
    const ff q0 = f_madd(p1, u2, p0);
    const ff q1 = f_madd(f_madd(f_splat(-0x1.3a4ff6p-4f), u2, p3), u2, p2);
    const ff p = f_madd(q1, u4, q0);
    const ff log_m = f_madd(p, u2, u);
    const ff low = f_madd(e, f_splat(0x1.7f7d1cp-20f), log_m);
    return f_madd(e, f_splat(0x1.62e4p-1f), low);
}

HX_FAST_F32_INLINE ff eval_pow(ff x, ff y) {
    // Bounding |y log(x)| limits the propagation of the binary32 logarithm's error.
    return eval_exp(f_mul(y, eval_log(x)));
}

#ifdef __cplusplus
}
#endif
