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
#if defined(__cplusplus) || HX_FAST_WIDTH == 1
    // The magnitude words of all normals form one contiguous unsigned interval.
    return f_bits(f_abs(x)) - 0x00800000u < 0x7f000000u &&
           f_bits(f_abs(y)) - 0x00800000u < 0x7f000000u;
#else
    return m_and(f_between(f_abs(y), FLT_MIN, FLT_MAX), f_between(f_abs(x), FLT_MIN, FLT_MAX));
#endif
}
HX_FAST_F32_INLINE fm valid_exp(ff x) { return f_le(f_abs(x), f_splat(80.0f)); }
HX_FAST_F32_INLINE fm valid_log(ff x) { return f_between(x, FLT_MIN, FLT_MAX); }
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

typedef struct {
    ff sine;
    ff cosine;
    fm odd;
    fm flip;
} FastQuadrant;

HX_FAST_F32_INLINE FastQuadrant quadrant(ff x) {
    const FastQuotient quotient = fast_quotient(f_mul(x, f_splat(0x1.45f306p-1f)));
    const ff q = quotient.value;
    const fu qi = quotient_low_bits(quotient);
    // The high and middle products are exact for this domain even without FMA. The third
    // term keeps the residual accurate in ulps close to a zero or pole.
    ff r = f_madd(q, f_splat(-0x1.921f00p0f), x);
    r = f_madd(q, f_splat(-0x1.6a8800p-17f), r);
    r = f_madd(q, f_splat(-0x1.0b4612p-34f), r);
    const ff z = f_mul(r, r);

    ff s = f_splat(1.0f / 362880.0f);
    s = f_madd(s, z, f_splat(-1.0f / 5040.0f));
    s = f_madd(s, z, f_splat(1.0f / 120.0f));
    s = f_madd(s, z, f_splat(-1.0f / 6.0f));
    s = f_madd(s, f_mul(z, r), r);

    ff c = f_splat(-1.0f / 3628800.0f);
    c = f_madd(c, z, f_splat(1.0f / 40320.0f));
    c = f_madd(c, z, f_splat(-1.0f / 720.0f));
    c = f_madd(c, z, f_splat(1.0f / 24.0f));
    c = f_madd(c, z, f_splat(-0.5f));
    c = f_madd(c, z, f_splat(1.0f));
    const fm odd = u_eq(u_and(qi, u_splat(1)), u_splat(1));
    const fm flip = u_eq(u_and(qi, u_splat(2)), u_splat(2));
    const FastQuadrant reduced = {s, c, odd, flip};
    return reduced;
}

HX_FAST_F32_INLINE ff eval_sin(ff x) {
    // Reducing modulo pi needs only one polynomial and keeps the vector constants live.
    const ff a = f_abs(x);
    const FastQuotient quotient = fast_quotient(f_mul(a, f_splat(0x1.45f306p-2f)));
    const ff q = quotient.value;
    ff r = f_madd(q, f_splat(-0x1.921f00p1f), a);
    r = f_madd(q, f_splat(-0x1.6a8800p-16f), r);
    r = f_madd(q, f_splat(-0x1.0b4612p-33f), r);
    const ff z = f_mul(r, r);
    ff p = f_splat(1.0f / 6227020800.0f);
    p = f_madd(p, z, f_splat(-1.0f / 39916800.0f));
    p = f_madd(p, z, f_splat(1.0f / 362880.0f));
    p = f_madd(p, z, f_splat(-1.0f / 5040.0f));
    p = f_madd(p, z, f_splat(1.0f / 120.0f));
    p = f_madd(p, z, f_splat(-1.0f / 6.0f));
    const ff value = f_madd(p, f_mul(r, z), r);
#if defined(__cplusplus) || HX_FAST_WIDTH == 1
    return f_flip_sign(f_from_bits(f_bits(value) ^ (quotient_low_bits(quotient) << 31)), x);
#else
    const fm flip = u_eq(u_and(quotient_low_bits(quotient), u_splat(1)), u_splat(1));
    return f_flip_sign(f_select(flip, f_neg(value), value), x);
#endif
}

HX_FAST_F32_INLINE ff eval_cos(ff x) {
    const FastQuadrant q = quadrant(f_abs(x));
    const ff value = f_select(q.odd, f_neg(q.sine), q.cosine);
    return f_select(q.flip, f_neg(value), value);
}

HX_FAST_F32_INLINE ff eval_tan(ff x) {
    const FastQuadrant q = quadrant(f_abs(x));
    const ff num = f_select(q.odd, f_neg(q.cosine), q.sine);
    const ff den = f_select(q.odd, q.sine, q.cosine);
    return f_flip_sign(f_div(num, den), x);
}

HX_FAST_F32_INLINE ff asin_reduced(ff x) {
    const ff z = f_mul(x, x);
    ff p = f_splat(0.009761609529194078f);
    p = f_madd(p, z, f_splat(0.011551800896139705f));
    p = f_madd(p, z, f_splat(0.01396484375f));
    p = f_madd(p, z, f_splat(0.017352764423076924f));
    p = f_madd(p, z, f_splat(0.022372159090909092f));
    p = f_madd(p, z, f_splat(0.030381944444444444f));
    p = f_madd(p, z, f_splat(0.044642857142857144f));
    p = f_madd(p, z, f_splat(0.075f));
    p = f_madd(p, z, f_splat(1.0f / 6.0f));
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

HX_FAST_F32_INLINE ff atan_unit(ff x) {
#if defined(__cplusplus) || HX_FAST_WIDTH == 1
    // Interpolating the odd residual over the full unit interval removes a second
    // dependent division after atan2's ratio. Two chains overlap on scalar cores.
    const ff z = f_mul(x, x);
    const ff w = f_mul(z, z);
    ff odd = f_madd(0x1.86406cp-10f, w, 0x1.aefb2cp-6f);
    ff even = f_madd(-0x1.2ba6b6p-7f, w, -0x1.9115a4p-5f);
    odd = f_madd(odd, w, 0x1.2006f8p-4f);
    even = f_madd(even, w, -0x1.6dd8fep-4f);
    odd = f_madd(odd, w, 0x1.c62cdap-4f);
    even = f_madd(even, w, -0x1.248952p-3f);
    odd = f_madd(odd, w, 0x1.999956p-3f);
    even = f_madd(even, w, -0x1.555556p-2f);
    return f_madd(f_madd(odd, z, even), f_mul(x, z), x);
#else
    // atan(x) = pi/4 + atan((x-1)/(x+1)) keeps the odd series inside tan(pi/8).
    const fm small = f_le(x, f_splat(0.414213562373095f));
    const ff shifted = f_div(f_sub(x, f_splat(1.0f)), f_add(x, f_splat(1.0f)));
    const ff r = f_select(small, x, shifted);
    const ff z = f_mul(r, r);
    ff p = f_splat(1.0f / 17.0f);
    p = f_madd(p, z, f_splat(-1.0f / 15.0f));
    p = f_madd(p, z, f_splat(1.0f / 13.0f));
    p = f_madd(p, z, f_splat(-1.0f / 11.0f));
    p = f_madd(p, z, f_splat(1.0f / 9.0f));
    p = f_madd(p, z, f_splat(-1.0f / 7.0f));
    p = f_madd(p, z, f_splat(1.0f / 5.0f));
    p = f_madd(p, z, f_splat(-1.0f / 3.0f));
    const ff t = f_madd(p, f_mul(r, z), r);
    return f_select(small, t, f_add(f_splat(0x1.921fb6p-1f), t));
#endif
}

HX_FAST_F32_INLINE ff eval_atan(ff x) {
    const ff a = f_abs(x);
    const fm small = f_le(a, f_splat(1.0f));
    const ff inv = f_div(f_splat(1.0f), f_select(small, f_splat(1.0f), a));
    const ff theta = atan_unit(f_select(small, a, inv));
    return f_flip_sign(f_select(small, theta, f_sub(f_splat(0x1.921fb6p0f), theta)), x);
}

HX_FAST_F32_INLINE ff eval_atan2(ff y, ff x) {
    const ff a = f_abs(x);
    const ff b = f_abs(y);
    const fm small = f_le(b, a);
    const ff ratio = f_div(f_select(small, b, a), f_select(small, a, b));
    const ff theta = atan_unit(ratio);
    const ff value = f_select(small, theta, f_sub(f_splat(0x1.921fb6p0f), theta));
    return f_flip_sign(f_select(f_le(f_splat(0.0f), x), value,
                                f_sub(f_splat(0x1.921fb6p1f), value)), y);
}

HX_FAST_F32_INLINE ff eval_exp(ff x) {
    // The domain keeps both the result and the reconstructed power of two normal.
    const FastQuotient quotient = fast_quotient(f_mul(x, f_splat(0x1.715476p0f)));
    const ff q = quotient.value;
    ff r = f_madd(q, f_splat(-0x1.62e4p-1f), x);
    r = f_madd(q, f_splat(-0x1.7f7d1cp-20f), r);
    ff p = f_splat(1.0f / 5040.0f);
    p = f_madd(p, r, f_splat(1.0f / 720.0f));
    p = f_madd(p, r, f_splat(1.0f / 120.0f));
    p = f_madd(p, r, f_splat(1.0f / 24.0f));
    p = f_madd(p, r, f_splat(1.0f / 6.0f));
    p = f_madd(p, r, f_splat(0.5f));
    const ff poly = f_add(f_splat(1.0f), f_madd(p, f_mul(r, r), r));
    const fu exponent = u_add(u_splat(127), quotient_low_bits(quotient));
    return f_mul(poly, f_from_bits(u_shl23(exponent)));
}

HX_FAST_F32_INLINE ff eval_log(ff x) {
    const fu bits = f_bits(x);
#if defined(__cplusplus) || HX_FAST_WIDTH == 1
    // Carry into the exponent exactly when the significand exceeds rounded sqrt(2).
    const fu scale = ((bits + (0x00800000u - 0x003504f4u)) >> 23) - 127u;
    const ff fraction = f_from_bits(bits - (scale << 23));
    const ff e = f_from_integer(scale);
#else
    const ff exponent = f_from_integer(u_sub(u_shr23(bits), u_splat(127)));
    const ff m = f_from_bits(u_add(u_and(bits, u_splat(0x7fffffu)), u_splat(0x3f800000u)));
    const fm small = f_le(m, f_splat(0x1.6a09e6p0f));
    const ff fraction = f_select(small, m, f_mul(m, f_splat(0.5f)));
    const ff e = f_add(exponent, f_select(small, f_splat(0.0f), f_splat(1.0f)));
#endif
    // The atanh series converges with |t| <= 0.172 and the numerator is exact by Sterbenz.
    const ff t = f_div(f_sub(fraction, f_splat(1.0f)), f_add(fraction, f_splat(1.0f)));
    const ff z = f_mul(t, t);
    ff p = f_splat(2.0f / 11.0f);
    p = f_madd(p, z, f_splat(2.0f / 9.0f));
    p = f_madd(p, z, f_splat(2.0f / 7.0f));
    p = f_madd(p, z, f_splat(2.0f / 5.0f));
    p = f_madd(p, z, f_splat(2.0f / 3.0f));
    const ff log_m = f_madd(p, f_mul(t, z), f_add(t, t));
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
