#include <float.h>

#ifdef __cplusplus
namespace hx::math::fast::f64_detail {
#endif

// Included after the scalar or per-ISA primitives. All arithmetic stays in unfused binary64
// so scalar, SSE4.2, AVX2, AVX-512 and NEON produce bit-identical results with zero FMA.
HX_FAST_F64_INLINE ff f_neg(ff x) { return f_from_bits(u_xor(f_bits(x), u_splat(UINT64_C(1) << 63))); }
HX_FAST_F64_INLINE ff f_abs(ff x) { return f_from_bits(u_and(f_bits(x), u_splat(UINT64_MAX >> 1))); }
HX_FAST_F64_INLINE ff f_flip_sign(ff a, ff b) {
    return f_from_bits(u_xor(f_bits(a), u_and(f_bits(b), u_splat(UINT64_C(1) << 63))));
}
HX_FAST_F64_INLINE fm f_between(ff x, double lo, double hi) {
    return m_and(f_le(f_splat(lo), x), f_le(x, f_splat(hi)));
}

HX_FAST_F64_INLINE fm valid_sin(ff x) { return f_le(f_abs(x), f_splat(32.0)); }
HX_FAST_F64_INLINE fm valid_cos(ff x) { return valid_sin(x); }
HX_FAST_F64_INLINE fm valid_tan(ff x) { return valid_sin(x); }
HX_FAST_F64_INLINE fm valid_asin(ff x) { return f_le(f_abs(x), f_splat(1.0)); }
HX_FAST_F64_INLINE fm valid_acos(ff x) { return valid_asin(x); }
HX_FAST_F64_INLINE fm valid_atan(ff x) { return f_le(f_abs(x), f_splat(DBL_MAX)); }
HX_FAST_F64_INLINE fm valid_atan2(ff y, ff x) {
#if defined(__cplusplus) || HX_FAST_WIDTH == 1
    const fu ay = u_and(f_bits(y), u_splat(UINT64_MAX >> 1));
    const fu ax = u_and(f_bits(x), u_splat(UINT64_MAX >> 1));
    return (ay - UINT64_C(0x0010000000000000)) < UINT64_C(0x7fe0000000000000) &&
           (ax - UINT64_C(0x0010000000000000)) < UINT64_C(0x7fe0000000000000);
#else
    return m_and(f_between(f_abs(y), DBL_MIN, DBL_MAX), f_between(f_abs(x), DBL_MIN, DBL_MAX));
#endif
}
HX_FAST_F64_INLINE fm valid_exp(ff x) { return f_between(x, -708.0, 0x1.62e42fefa39efp+9); }
HX_FAST_F64_INLINE fm valid_exp_fast(ff x) { return f_between(x, -708.0, 709.0); }
HX_FAST_F64_INLINE fm valid_log(ff x) { return f_between(x, DBL_MIN, DBL_MAX); }
HX_FAST_F64_INLINE fm valid_pow(ff x, ff y) {
    return m_and(f_between(x, 0.5, 2.0), f_le(f_abs(y), f_splat(1.0)));
}

// Adding this bias rounds a small quotient and encodes its integer in the low bits
// without a packed f64-to-i64 conversion (not present on all tiers).
#define HX_QUOTIENT_BIAS 0x1.8p52
#define HX_HALF_PI 0x1.921fb54442d18p0
#define HX_LN2_HI 0x1.62e42fee00000p-1
#define HX_LN2_LO 0x1.a39ef35793c76p-33
#define HX_LN2_HALF_HI 0x1.62e42fefa2000p-2
#define HX_LN2_HALF_LO 0x1.9ef35793c7673p-42

typedef struct {
    ff angle;
    fm odd;
    fm flip;
} FastQuadrant64;

HX_FAST_F64_INLINE FastQuadrant64 quadrant(ff x) {
    const ff biased = f_add(f_mul(x, f_splat(0x1.45f306dc9c883p-1)), f_splat(HX_QUOTIENT_BIAS));
    const ff q = f_sub(biased, f_splat(HX_QUOTIENT_BIAS));
    const fu qi = f_bits(biased);
    // The first two products are exact for all quotients, even without FMA.
    ff r = f_madd(q, f_splat(-0x1.921fb54400000p0), x);
    r = f_madd(q, f_splat(-0x1.0b4611a600000p-34), r);
    r = f_madd(q, f_splat(-0x1.3198a2e037073p-69), r);
    const fm odd = u_eq(u_and(qi, u_splat(1)), u_splat(1));
    const fm flip = u_eq(u_and(qi, u_splat(2)), u_splat(2));
    const FastQuadrant64 reduced = {r, odd, flip};
    return reduced;
}

HX_FAST_F64_INLINE ff sin_poly9(ff r) {
    // 9-term odd minimax residual on [-pi/2, pi/2] via Estrin (<= 2 ULP, exact -1 at -pi/2).
    const ff z = f_sqr_vec(r);
    const ff z2 = f_sqr_vec(z);
    const ff z4 = f_sqr_vec(z2);
    const ff z8 = f_sqr_vec(z4);
    const ff p0 = f_madd(f_splat(0x1.1111111111111p-7), z, f_splat(-0x1.5555555555555p-3));
    const ff p1 = f_madd(f_splat(0x1.71de3a556b9b6p-19), z, f_splat(-0x1.a01a01a01a00dp-13));
    const ff p2 = f_madd(f_splat(0x1.612460b6ab17ep-33), z, f_splat(-0x1.ae64567e733b7p-26));
    const ff p3 = f_madd(f_splat(0x1.9507ff1d2eab1p-49), z, f_splat(-0x1.ae7ee3a7e62e7p-41));
    const ff q0 = f_madd(p1, z2, p0);
    const ff q1 = f_madd(p3, z2, p2);
    const ff p = f_madd(f_splat(-0x1.275f3132d0bb5p-57), z8, f_madd(q1, z4, q0));
    return f_madd(p, f_mul(r, z), r);
}

HX_FAST_F64_INLINE ff eval_sin(ff x) {
    // Reducing modulo pi needs one minimax polynomial and flips sign via the quotient's low bit.
    const ff a = f_abs(x);
    const ff biased = f_add(f_mul(a, f_splat(0x1.45f306dc9c883p-2)), f_splat(HX_QUOTIENT_BIAS));
    const ff q = f_sub(biased, f_splat(HX_QUOTIENT_BIAS));
    ff r = f_madd(q, f_splat(-0x1.921fb54400000p+1), a);
    r = f_madd(q, f_splat(-0x1.0b4611a600000p-33), r);
    r = f_madd(q, f_splat(-0x1.3198a2e037073p-68), r);
    const ff value = sin_poly9(r);
    const fu sign_flip = u_shl63(f_bits(biased));
    return f_flip_sign(f_from_bits(u_xor(f_bits(value), sign_flip)), x);
}

HX_FAST_F64_INLINE ff eval_cos(ff x) {
    // Half-integer reduction modulo pi maps cos(|x|) to (-1)^(k+1) * sin(|x| - (k + 0.5) * pi).
    const ff a = f_abs(x);
    const ff biased = f_add(f_madd(a, f_splat(0x1.45f306dc9c883p-2), f_splat(-0.5)),
                            f_splat(HX_QUOTIENT_BIAS));
    const ff q = f_add(f_sub(biased, f_splat(HX_QUOTIENT_BIAS)), f_splat(0.5));
    ff r = f_madd(q, f_splat(-0x1.921fb54400000p+1), a);
    r = f_madd(q, f_splat(-0x1.0b4611a600000p-33), r);
    r = f_madd(q, f_splat(-0x1.3198a2e037073p-68), r);
    const ff value = sin_poly9(r);
    const fu sign_flip = u_xor(u_shl63(f_bits(biased)), u_splat(UINT64_C(1) << 63));
    return f_from_bits(u_xor(f_bits(value), sign_flip));
}

HX_FAST_F64_INLINE ff eval_tan(ff x) {
    const FastQuadrant64 q = quadrant(f_abs(x));
    const ff r = q.angle;
    const ff z = f_sqr_vec(r);
    const ff z2 = f_sqr_vec(z);
    const ff z4 = f_sqr_vec(z2);
    const ff z8 = f_sqr_vec(z4);
    // 15-term minimax polynomial on [0, pi/4] evaluated via 4-level Estrin (<= 3 ULP unfused).
    const ff p0 = f_madd(f_splat(0x1.1111111111099p-3), z, f_splat(0x1.5555555555555p-2));
    const ff p1 = f_madd(f_splat(0x1.664f487d825e1p-6), z, f_splat(0x1.ba1ba1ba29c21p-5));
    const ff p2 = f_madd(f_splat(0x1.d6d3944502de5p-9), z, f_splat(0x1.226e3662c71bfp-7));
    const ff p3 = f_madd(f_splat(0x1.351b7f935bf85p-11), z, f_splat(0x1.7da7fa99fca91p-10));
    const ff p4 = f_madd(f_splat(0x1.796ce0408401dp-14), z, f_splat(0x1.f9e369939f5edp-13));
    const ff p5 = f_madd(f_splat(-0x1.718e379a38137p-17), z, f_splat(0x1.d24dfe20bc85cp-15));
    const ff p6 = f_madd(f_splat(-0x1.3347cc60aa3fdp-16), z, f_splat(0x1.3251e75204829p-15));
    const ff q0 = f_madd(p1, z2, p0);
    const ff q1 = f_madd(p3, z2, p2);
    const ff q2 = f_madd(p5, z2, p4);
    const ff q3 = f_madd(f_splat(0x1.1ca765e4c003ap-17), z2, p6);
    const ff p = f_madd(f_madd(q3, z4, q2), z8, f_madd(q1, z4, q0));
    const ff t = f_madd(p, f_mul(z, r), r);
    const ff num = f_select(q.odd, f_splat(-1.0), t);
    const ff den = f_select(q.odd, t, f_splat(1.0));
    return f_flip_sign(f_div(num, den), x);
}

HX_FAST_F64_INLINE ff asin_poly(ff z) {
    const ff z2 = f_sqr_vec(z);
    const ff z4 = f_sqr_vec(z2);
    const ff z8 = f_sqr_vec(z4);
    const ff p0 = f_madd_vec(f_splat(0x1.3333333336da5p-4), z, f_splat(0x1.555555555554fp-3));
    const ff p1 = f_madd_vec(f_splat(0x1.f1c71f95269afp-6), z, f_splat(0x1.6db6db684b6a1p-5));
    const ff p2 = f_madd_vec(f_splat(0x1.1c593c7b1d958p-6), z, f_splat(0x1.6e8b2b3b10be4p-6));
    const ff p3 = f_madd_vec(f_splat(0x1.8522ddffa6208p-7), z, f_splat(0x1.c87265d47ef49p-7));
    const ff p4 = f_madd_vec(f_splat(0x1.06b9d26d10838p-6), z, f_splat(0x1.ff5fc4d14c735p-8));
    const ff p5 = f_madd_vec(f_splat(0x1.cd864394d2ff2p-6), z, f_splat(-0x1.603991d6060e0p-7));
    const ff q0 = f_madd_vec(p1, z2, p0);
    const ff q1 = f_madd_vec(p3, z2, p2);
    const ff q2 = f_madd_vec(p5, z2, p4);
    return f_madd_vec(q2, z8, f_madd_vec(q1, z4, q0));
}

HX_FAST_F64_INLINE ff eval_asin(ff x) {
    const ff a = f_abs(x);
    const fm small = f_le(a, f_splat(0.5));
    const ff half_one_minus_a = f_mul_vec(f_sub(f_splat(1.0), a), f_splat(0.5));
    // z = r^2 is known before sqrt finishes, overlapping the 12-term Estrin poly with sqrt.
    const ff z = f_select(small, f_sqr_vec(a), half_one_minus_a);
    const ff pz = f_mul_vec(asin_poly(z), z);
    const ff root = f_sqrt(half_one_minus_a);
    const ff r = f_select(small, a, f_neg(f_add(root, root)));
    const ff offset = f_select(small, f_splat(0.0), f_splat(HX_HALF_PI));
    const ff value = f_add(offset, f_madd_vec(pz, r, r));
    return f_flip_sign(value, x);
}

HX_FAST_F64_INLINE ff eval_acos(ff x) {
    const ff a = f_abs(x);
    const fm small = f_le(a, f_splat(0.5));
    const ff half_one_minus_a = f_mul_vec(f_sub(f_splat(1.0), a), f_splat(0.5));
    const ff z = f_select(small, f_sqr_vec(a), half_one_minus_a);
    const ff pz = f_mul_vec(asin_poly(z), z);
    const ff root = f_sqrt(half_one_minus_a);
    const ff r = f_select(small, a, root);
    const ff s = f_madd_vec(pz, r, r);
    const ff twice = f_add(s, s);
    const ff large = f_select(f_le(f_splat(0.0), x), twice,
                              f_sub(f_splat(2.0 * HX_HALF_PI), twice));
    return f_select(small, f_sub(f_splat(HX_HALF_PI), f_flip_sign(s, x)), large);
}

HX_FAST_F64_INLINE ff atan_poly10(ff r) {
    // 10-term odd minimax residual on [-tan(pi/8), tan(pi/8)] evaluated via Estrin (<= 2 ULP).
    const ff z = f_sqr_vec(r);
    const ff z2 = f_sqr_vec(z);
    const ff z4 = f_sqr_vec(z2);
    const ff z8 = f_sqr_vec(z4);
    const ff p0 = f_madd_vec(f_splat(0x1.9999999990a9fp-3), z, f_splat(-0x1.5555555555546p-2));
    const ff p1 = f_madd_vec(f_splat(0x1.c71c6dd1ca28cp-4), z, f_splat(-0x1.2492491dd4b29p-3));
    const ff p2 = f_madd_vec(f_splat(0x1.3b068efc532d3p-4), z, f_splat(-0x1.745c7f8421f5cp-4));
    const ff p3 = f_madd_vec(f_splat(0x1.d5eb9ad0804d0p-5), z, f_splat(-0x1.105e40d85ead1p-4));
    const ff p4 = f_madd_vec(f_splat(0x1.74bea059cee82p-6), z, f_splat(-0x1.6f4657797fec4p-5));
    const ff q0 = f_madd_vec(p1, z2, p0);
    const ff q1 = f_madd_vec(p3, z2, p2);
    const ff p = f_madd_vec(p4, z8, f_madd_vec(q1, z4, q0));
    return f_madd_vec(p, f_mul_vec(r, z), r);
}

HX_FAST_F64_INLINE ff atan_poly10_fenced(ff r) {
    // atan_poly10 for atan2, whose validity branch would let Clang fold the f_mul_vec barrier.
    // 10-term odd minimax residual on [-tan(pi/8), tan(pi/8)] evaluated via Estrin (<= 2 ULP).
    const ff z = f_sqr_vec(r);
    const ff z2 = f_sqr_vec(z);
    const ff z4 = f_sqr_vec(z2);
    const ff z8 = f_sqr_vec(z4);
    const ff p0 = f_madd(f_splat(0x1.9999999990a9fp-3), z, f_splat(-0x1.5555555555546p-2));
    const ff p1 = f_madd(f_splat(0x1.c71c6dd1ca28cp-4), z, f_splat(-0x1.2492491dd4b29p-3));
    const ff p2 = f_madd(f_splat(0x1.3b068efc532d3p-4), z, f_splat(-0x1.745c7f8421f5cp-4));
    const ff p3 = f_madd(f_splat(0x1.d5eb9ad0804d0p-5), z, f_splat(-0x1.105e40d85ead1p-4));
    const ff p4 = f_madd(f_splat(0x1.74bea059cee82p-6), z, f_splat(-0x1.6f4657797fec4p-5));
    const ff q0 = f_madd(p1, z2, p0);
    const ff q1 = f_madd(p3, z2, p2);
    const ff p = f_madd(p4, z8, f_madd(q1, z4, q0));
    return f_madd(p, f_mul(r, z), r);
}

HX_FAST_F64_INLINE ff eval_atan(ff x) {
    // Three-interval single-division fold keeps |r| <= tan(pi/8) and maps +/-inf to +/-pi/2.
    const ff a = f_abs(x);
    const fm gt_lo = f_lt(f_splat(0x1.a827999fcef32p-2), a);
    const fm gt_hi = f_lt(f_splat(0x1.3504f333f9de6p+1), a);
    const ff num = f_select(gt_hi, f_splat(-1.0), f_sub(a, f_splat(1.0)));
    const ff den = f_select(gt_hi, a, f_add(a, f_splat(1.0)));
    const ff r = f_select(gt_lo, f_div(num, den), a);
    const ff theta = atan_poly10(r);
    const ff offset = f_select(gt_hi, f_splat(HX_HALF_PI),
                               f_select(gt_lo, f_splat(0.5 * HX_HALF_PI), f_splat(0.0)));
    return f_flip_sign(f_add(offset, theta), x);
}

HX_FAST_F64_INLINE ff eval_atan2(ff y, ff x) {
    // Single-division fold on [0, 1] avoids a second division; halving prevents s + l overflow.
    const ff a = f_abs(x);
    const ff b = f_abs(y);
    const ff large = f_max(a, b);
    const ff small = f_min(a, b);
    const fm gt = f_lt(f_mul(large, f_splat(0x1.a827999fcef32p-2)), small);
    const ff half_s = f_mul(small, f_splat(0.5));
    const ff half_l = f_mul(large, f_splat(0.5));
    const ff num = f_select(gt, f_sub(half_s, half_l), small);
    const ff den = f_select(gt, f_add(half_s, half_l), large);
    const ff theta = f_add(f_select(gt, f_splat(0.5 * HX_HALF_PI), f_splat(0.0)),
                           atan_poly10_fenced(f_div(num, den)));
    const ff value = f_select(f_le(b, a), theta, f_sub(f_splat(HX_HALF_PI), theta));
    return f_flip_sign(f_select(f_le(f_splat(0.0), x), value,
                                f_sub(f_splat(2.0 * HX_HALF_PI), value)), y);
}

HX_FAST_F64_INLINE ff exp_impl(ff x, int has_high_exponent) {
    // Reduce modulo ln(2) and evaluate the exact-integer [6/6] Pade rational (<= 1 ULP unfused).
    const ff biased = f_add(f_mul(x, f_splat(0x1.71547652b82fep+0)), f_splat(HX_QUOTIENT_BIAS));
    const ff q = f_sub(biased, f_splat(HX_QUOTIENT_BIAS));
    ff r = f_madd(q, f_splat(-HX_LN2_HI), x);
    r = f_madd(q, f_splat(-HX_LN2_LO), r);
    const ff z = f_sqr_vec(r);
    const ff z2 = f_sqr_vec(z);
    const ff px = f_mul(
        r, f_madd(f_splat(42.0), z2,
                      f_madd(f_splat(10080.0), z, f_splat(332640.0))));
    const ff qx = f_madd(f_add(f_splat(840.0), z), z2,
                             f_madd(f_splat(75600.0), z, f_splat(665280.0)));
    ff poly = f_add(f_splat(1.0), f_div(f_add(px, px), f_sub(qx, px)));
    fu exponent = u_add(f_bits(biased), u_splat(1023));
    if (has_high_exponent) {
        const fm high = f_le(f_splat(1024.0), q);
        exponent = f_bits(f_select(high, f_from_bits(u_splat(2046)), f_from_bits(exponent)));
        poly = f_select(high, f_add(poly, poly), poly);
    }
    return f_mul(poly, f_from_bits(u_shl52(exponent)));
}

HX_FAST_F64_INLINE ff eval_exp(ff x) { return exp_impl(x, 1); }
HX_FAST_F64_INLINE ff eval_exp_fast(ff x) { return exp_impl(x, 0); }

HX_FAST_F64_INLINE ff log_fraction(ff fraction) {
    // The atanh series converges with |t| <= 0.172 and the numerator is exact.
    const ff t = f_div(f_sub(fraction, f_splat(1.0)), f_add(fraction, f_splat(1.0)));
    const ff z = f_sqr_vec(t);
    const ff w = f_sqr_vec(z);
    const ff p0 = f_madd(f_splat(0x1.99999999952e2p-2), z, f_splat(0x1.5555555555558p-1));
    const ff p1 = f_madd(f_splat(0x1.c71c62e5800a1p-3), z, f_splat(0x1.2492492df148dp-2));
    const ff p2 = f_madd(f_splat(0x1.39fe606542ddep-3), z, f_splat(0x1.7462b4ab2ef6bp-3));
    const ff hi = f_madd(f_splat(0x1.2b584aae78a57p-3), w, p2);
    const ff p = f_madd(f_madd(hi, w, p1), w, p0);
    return f_madd(p, f_mul(t, z), f_add(t, t));
}

HX_FAST_F64_INLINE ff eval_log(ff x) {
    const fu bits = f_bits(x);
    const ff biased = f_from_bits(u_add(u_shr52(bits), u_splat(UINT64_C(0x4330000000000000))));
    const ff m = f_from_bits(u_add(u_and(bits, u_splat(UINT64_C(0xfffffffffffff))),
                                  u_splat(UINT64_C(0x3ff0000000000000))));
    const fm small = f_le(m, f_splat(0x1.6a09e667f3bcdp0));
    const ff fraction = f_select(small, m, f_mul(m, f_splat(0.5)));
    const ff e = f_sub(biased, f_select(small, f_splat(0x1p52 + 1023), f_splat(0x1p52 + 1022)));
    const ff low = f_madd(e, f_splat(HX_LN2_LO), log_fraction(fraction));
    return f_madd(e, f_splat(HX_LN2_HI), low);
}

HX_FAST_F64_INLINE ff eval_pow(ff x, ff y) {
    // Bounding |y log(x)| limits the propagation of the logarithm's error.
    return exp_impl(f_mul(y, eval_log(x)), 0);
}

#undef HX_QUOTIENT_BIAS
#undef HX_HALF_PI
#undef HX_LN2_HI
#undef HX_LN2_LO
#undef HX_LN2_HALF_HI
#undef HX_LN2_HALF_LO

#ifdef __cplusplus
}
#endif
