#pragma once

#include "fast_f64_kernels.h"

#include <float.h>

static inline ff f_neg(ff x) { return f_from_bits(u_xor(f_bits(x), u_splat(UINT64_C(1) << 63))); }
static inline ff f_abs(ff x) { return f_from_bits(u_and(f_bits(x), u_splat(UINT64_MAX >> 1))); }
static inline ff f_flip_sign(ff a, ff b) {
    return f_from_bits(u_xor(f_bits(a), u_and(f_bits(b), u_splat(UINT64_C(1) << 63))));
}
static inline fm f_between(ff x, double lo, double hi) {
    return m_and(f_le(f_splat(lo), x), f_le(x, f_splat(hi)));
}

static inline fm valid_sin(ff x) { return f_le(f_abs(x), f_splat(32.0)); }
static inline fm valid_cos(ff x) { return valid_sin(x); }
static inline fm valid_tan(ff x) { return valid_sin(x); }
static inline fm valid_asin(ff x) { return f_le(f_abs(x), f_splat(1.0)); }
static inline fm valid_acos(ff x) { return valid_asin(x); }
static inline fm valid_atan(ff x) { return f_le(f_abs(x), f_splat(DBL_MAX)); }
static inline fm valid_atan2(ff y, ff x) {
    return m_and(f_between(f_abs(y), DBL_MIN, DBL_MAX), f_between(f_abs(x), DBL_MIN, DBL_MAX));
}
static inline fm valid_exp(ff x) { return f_between(x, -708.0, 0x1.62e42fefa39efp+9); }
static inline fm valid_log(ff x) { return f_between(x, DBL_MIN, DBL_MAX); }
static inline fm valid_pow(ff x, ff y) {
    return m_and(f_between(x, 0.5, 2.0), f_le(f_abs(y), f_splat(1.0)));
}

// Adding this bias rounds a small quotient and encodes its integer in the low bits
// without a packed f64-to-i64 conversion (not present on all tiers).
#define HX_QUOTIENT_BIAS 0x1.8p52
#define HX_HALF_PI 0x1.921fb54442d18p0
#define HX_LN2_HI 0x1.62e42fee00000p-1
#define HX_LN2_LO 0x1.a39ef35793c76p-33

typedef struct {
    ff angle;
    fm odd;
    fm flip;
} FastQuadrant;

static inline FastQuadrant quadrant(ff x) {
    const ff biased = f_add(f_mul(x, f_splat(0x1.45f306dc9c883p-1)), f_splat(HX_QUOTIENT_BIAS));
    const ff q = f_sub(biased, f_splat(HX_QUOTIENT_BIAS));
    const fu qi = f_bits(biased);
    // The first two products are exact for all quotients, even without FMA.
    ff r = f_madd(q, f_splat(-0x1.921fb54400000p0), x);
    r = f_madd(q, f_splat(-0x1.0b4611a600000p-34), r);
    r = f_madd(q, f_splat(-0x1.3198a2e037073p-69), r);
    const fm odd = u_eq(u_and(qi, u_splat(1)), u_splat(1));
    const fm flip = u_eq(u_and(qi, u_splat(2)), u_splat(2));
    const FastQuadrant reduced = {r, odd, flip};
    return reduced;
}

static inline ff reduced_sin(ff r) {
    const ff z = f_mul(r, r);

    ff s = f_splat(1.0 / 355687428096000.0);
    s = f_madd(s, z, f_splat(-1.0 / 1307674368000.0));
    s = f_madd(s, z, f_splat(1.0 / 6227020800.0));
    s = f_madd(s, z, f_splat(-1.0 / 39916800.0));
    s = f_madd(s, z, f_splat(1.0 / 362880.0));
    s = f_madd(s, z, f_splat(-1.0 / 5040.0));
    s = f_madd(s, z, f_splat(1.0 / 120.0));
    s = f_madd(s, z, f_splat(-1.0 / 6.0));
    return f_madd(s, f_mul(z, r), r);
}

static inline ff reduced_cos(ff r) {
    const ff z = f_mul(r, r);
    ff c = f_splat(1.0 / 20922789888000.0);
    c = f_madd(c, z, f_splat(-1.0 / 87178291200.0));
    c = f_madd(c, z, f_splat(1.0 / 479001600.0));
    c = f_madd(c, z, f_splat(-1.0 / 3628800.0));
    c = f_madd(c, z, f_splat(1.0 / 40320.0));
    c = f_madd(c, z, f_splat(-1.0 / 720.0));
    c = f_madd(c, z, f_splat(1.0 / 24.0));
    c = f_madd(c, z, f_splat(-0.5));
    return f_madd(c, z, f_splat(1.0));
}

static inline ff eval_sin(ff x) {
    const FastQuadrant q = quadrant(f_abs(x));
    const ff value = f_select(q.odd, reduced_cos(q.angle), reduced_sin(q.angle));
    return f_flip_sign(f_select(q.flip, f_neg(value), value), x);
}

static inline ff eval_cos(ff x) {
    const FastQuadrant q = quadrant(f_abs(x));
    const ff value = f_select(q.odd, f_neg(reduced_sin(q.angle)), reduced_cos(q.angle));
    return f_select(q.flip, f_neg(value), value);
}

static inline ff eval_tan(ff x) {
    const FastQuadrant q = quadrant(f_abs(x));
    const ff r = q.angle;
    const ff z = f_mul(r, r);
    // Direct evaluation avoids compounding rounding from separate sine and cosine results.
    ff p = f_splat(0x1.1ca765e4c003ap-17);
    p = f_madd(p, z, f_splat(-0x1.3347cc60aa3fdp-16));
    p = f_madd(p, z, f_splat(0x1.3251e75204829p-15));
    p = f_madd(p, z, f_splat(-0x1.718e379a38137p-17));
    p = f_madd(p, z, f_splat(0x1.d24dfe20bc85cp-15));
    p = f_madd(p, z, f_splat(0x1.796ce0408401dp-14));
    p = f_madd(p, z, f_splat(0x1.f9e369939f5edp-13));
    p = f_madd(p, z, f_splat(0x1.351b7f935bf85p-11));
    p = f_madd(p, z, f_splat(0x1.7da7fa99fca91p-10));
    p = f_madd(p, z, f_splat(0x1.d6d3944502de5p-9));
    p = f_madd(p, z, f_splat(0x1.226e3662c71bfp-7));
    p = f_madd(p, z, f_splat(0x1.664f487d825e1p-6));
    p = f_madd(p, z, f_splat(0x1.ba1ba1ba29c21p-5));
    p = f_madd(p, z, f_splat(0x1.1111111111099p-3));
    p = f_madd(p, z, f_splat(0x1.5555555555555p-2));
    const ff t = f_madd(p, f_mul(z, r), r);
    const ff num = f_select(q.odd, f_splat(-1.0), t);
    const ff den = f_select(q.odd, t, f_splat(1.0));
    return f_flip_sign(f_div(num, den), x);
}

static inline ff asin_reduced(ff x) {
    const ff z = f_mul(x, x);
    ff p = f_splat(0x1.d72b2bc8155f8p-6);
    p = f_madd(p, z, f_splat(-0x1.e6aaa8a0a04cep-7));
    p = f_madd(p, z, f_splat(0x1.1d189408314efp-6));
    p = f_madd(p, z, f_splat(0x1.65a9c4dfcf8b1p-8));
    p = f_madd(p, z, f_splat(0x1.52420b04b37bep-7));
    p = f_madd(p, z, f_splat(0x1.782651caa6547p-7));
    p = f_madd(p, z, f_splat(0x1.c9cf07674736ap-7));
    p = f_madd(p, z, f_splat(0x1.1c4d35cf95421p-6));
    p = f_madd(p, z, f_splat(0x1.6e8bb1c8209a2p-6));
    p = f_madd(p, z, f_splat(0x1.f1c71c1db0623p-6));
    p = f_madd(p, z, f_splat(0x1.6db6db6e31f13p-5));
    p = f_madd(p, z, f_splat(0x1.3333333332ecap-4));
    p = f_madd(p, z, f_splat(0x1.5555555555556p-3));
    return f_madd(p, f_mul(x, z), x);
}

static inline ff eval_asin(ff x) {
    const ff a = f_abs(x);
    const fm small = f_le(a, f_splat(0.5));
    const ff root = f_sqrt(f_mul(f_sub(f_splat(1.0), a), f_splat(0.5)));
    const ff s = asin_reduced(f_select(small, a, root));
    const ff value = f_select(small, s, f_madd(f_splat(-2.0), s, f_splat(HX_HALF_PI)));
    return f_flip_sign(value, x);
}

static inline ff eval_acos(ff x) {
    const ff a = f_abs(x);
    const fm small = f_le(a, f_splat(0.5));
    const ff root = f_sqrt(f_mul(f_sub(f_splat(1.0), a), f_splat(0.5)));
    const ff s = asin_reduced(f_select(small, a, root));
    const ff twice = f_add(s, s);
    const ff large = f_select(f_le(f_splat(0.0), x), twice,
                             f_sub(f_splat(2 * HX_HALF_PI), twice));
    return f_select(small, f_sub(f_splat(HX_HALF_PI), f_flip_sign(s, x)), large);
}

static inline ff atan_unit(ff x) {
    // Folding [0.5, 1] around pi/4 keeps x-1 exact and the polynomial in [-0.5, 0.5].
    const fm small = f_le(x, f_splat(0.5));
    const ff shifted = f_div(f_sub(x, f_splat(1.0)), f_add(x, f_splat(1.0)));
    const ff r = f_select(small, x, shifted);
    const ff z = f_mul(r, r);
    ff p = f_splat(0x1.f5c3523066ab0p-8);
    p = f_madd(p, z, f_splat(-0x1.633de283fb773p-6));
    p = f_madd(p, z, f_splat(0x1.166a8732cc738p-5));
    p = f_madd(p, z, f_splat(-0x1.56b2f82e012ddp-5));
    p = f_madd(p, z, f_splat(0x1.837a52499d8b8p-5));
    p = f_madd(p, z, f_splat(-0x1.aecb542412942p-5));
    p = f_madd(p, z, f_splat(0x1.e1d8a9bad8600p-5));
    p = f_madd(p, z, f_splat(-0x1.1110befb7253cp-4));
    p = f_madd(p, z, f_splat(0x1.3b13ad5571f07p-4));
    p = f_madd(p, z, f_splat(-0x1.745d172701e87p-4));
    p = f_madd(p, z, f_splat(0x1.c71c71c68a0c5p-4));
    p = f_madd(p, z, f_splat(-0x1.2492492491932p-3));
    p = f_madd(p, z, f_splat(0x1.999999999998ep-3));
    p = f_madd(p, z, f_splat(-0x1.5555555555555p-2));
    const ff t = f_madd(p, f_mul(r, z), r);
    return f_select(small, t, f_add(f_splat(0.5 * HX_HALF_PI), t));
}

static inline ff eval_atan(ff x) {
    const ff a = f_abs(x);
    const fm small = f_le(a, f_splat(1.0));
    const ff inv = f_div(f_splat(1.0), f_select(small, f_splat(1.0), a));
    const ff theta = atan_unit(f_select(small, a, inv));
    return f_flip_sign(f_select(small, theta, f_sub(f_splat(HX_HALF_PI), theta)), x);
}

static inline ff eval_atan2(ff y, ff x) {
    const ff a = f_abs(x);
    const ff b = f_abs(y);
    const fm small = f_le(b, a);
    const ff ratio = f_div(f_select(small, b, a), f_select(small, a, b));
    const ff theta = atan_unit(ratio);
    const ff value = f_select(small, theta, f_sub(f_splat(HX_HALF_PI), theta));
    return f_flip_sign(f_select(f_le(f_splat(0.0), x), value,
                                f_sub(f_splat(2 * HX_HALF_PI), value)), y);
}

static inline ff exp_impl(ff x, int has_high_exponent) {
    const ff biased = f_add(f_mul(x, f_splat(0x1.71547652b82fep0)), f_splat(HX_QUOTIENT_BIAS));
    const ff q = f_sub(biased, f_splat(HX_QUOTIENT_BIAS));
    ff r = f_madd(q, f_splat(-HX_LN2_HI), x);
    r = f_madd(q, f_splat(-HX_LN2_LO), r);
    // Parallel Horner chains shorten the dependency from pow's logarithm to its result.
    const ff z = f_mul(r, r);
    ff even = f_madd(f_splat(0x1.1f72fc730b4ffp-29), z, f_splat(0x1.27e4db67b4303p-22));
    ff odd = f_madd(f_splat(0x1.af4ddd84882fep-26), z, f_splat(0x1.71de02375656cp-19));
    even = f_madd(even, z, f_splat(0x1.a01a01a6d7808p-16));
    odd = f_madd(odd, z, f_splat(0x1.a01a01abe62ddp-13));
    even = f_madd(even, z, f_splat(0x1.6c16c16c162d6p-10));
    odd = f_madd(odd, z, f_splat(0x1.11111111100dfp-7));
    even = f_madd(even, z, f_splat(0x1.5555555555556p-5));
    odd = f_madd(odd, z, f_splat(0x1.5555555555557p-3));
    even = f_madd(even, z, f_splat(0.5));
    const ff p = f_madd(odd, r, even);
    ff poly = f_add(f_splat(1.0), f_madd(p, z, r));
    // Use 2*2^1023 in the top binade without constructing an infinite scale.
    fu exponent = u_add(f_bits(biased), u_splat(1023));
    if (has_high_exponent) {
        const fm high = f_le(f_splat(1024.0), q);
        exponent = f_bits(f_select(high, f_from_bits(u_splat(2046)), f_from_bits(exponent)));
        poly = f_select(high, f_add(poly, poly), poly);
    }
    return f_mul(poly, f_from_bits(u_shl52(exponent)));
}

static inline ff eval_exp(ff x) { return exp_impl(x, 1); }

static inline ff log_fraction(ff fraction) {
    // The atanh series converges with |t| <= 0.172 and the numerator is exact.
    const ff t = f_div(f_sub(fraction, f_splat(1.0)), f_add(fraction, f_splat(1.0)));
    const ff z = f_mul(t, t);
    const ff w = f_mul(z, z);
    ff even = f_madd(f_splat(0x1.2b584aae78a57p-3), w, f_splat(0x1.7462b4ab2ef6bp-3));
    ff odd = f_madd(f_splat(0x1.39fe606542ddep-3), w, f_splat(0x1.c71c62e5800a1p-3));
    even = f_madd(even, w, f_splat(0x1.2492492df148dp-2));
    odd = f_madd(odd, w, f_splat(0x1.99999999952e2p-2));
    even = f_madd(even, w, f_splat(0x1.5555555555558p-1));
    const ff p = f_madd(odd, z, even);
    return f_madd(p, f_mul(t, z), f_add(t, t));
}

static inline ff eval_log(ff x) {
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

static inline ff eval_pow(ff x, ff y) {
    // Bounding |y log(x)| limits the propagation of the logarithm's error.
    return exp_impl(f_mul(y, eval_log(x)), 0);
}

#undef HX_QUOTIENT_BIAS
#undef HX_HALF_PI
#undef HX_LN2_HI
#undef HX_LN2_LO

#if HX_FAST_WIDTH == 1
#define HX_FAST_SCALAR(prefix, name) \
    double prefix##name(double x) { \
        return valid_##name(x) ? eval_##name(x) : cogitar_scalar_##name##_f64(x); \
    }
#define HX_FAST_PAIR(prefix, name) \
    double prefix##name(double a, double b) { \
        return valid_##name(a, b) ? eval_##name(a, b) : cogitar_scalar_##name##_f64(a, b); \
    }
HX_FAST64_UNARY(HX_FAST_SCALAR, cogitar_fast64_scalar_)
HX_FAST64_BINARY(HX_FAST_PAIR, cogitar_fast64_scalar_)
#undef HX_FAST_SCALAR
#undef HX_FAST_PAIR
#else
// Mixed blocks use scalar fast calls, so fallback remains per input under exact aliasing.
#define HX_FAST_VECTOR(prefix, name) \
    void prefix##name(const double* in, double* out, size_t count) { \
        size_t i = 0; \
        for (; count - i >= HX_FAST_WIDTH; i += HX_FAST_WIDTH) { \
            const ff x = f_load(in + i); \
            if (m_all(valid_##name(x))) { \
                f_store(out + i, eval_##name(x)); \
            } else { \
                for (size_t lane = 0; lane < HX_FAST_WIDTH; ++lane) { \
                    out[i + lane] = cogitar_fast64_scalar_##name(in[i + lane]); \
                } \
            } \
        } \
        for (; i < count; ++i) out[i] = cogitar_fast64_scalar_##name(in[i]); \
    }
#define HX_FAST_VECTOR_PAIR(prefix, name) \
    void prefix##name(const double* a, const double* b, double* out, size_t count) { \
        size_t i = 0; \
        for (; count - i >= HX_FAST_WIDTH; i += HX_FAST_WIDTH) { \
            const ff x = f_load(a + i); \
            const ff y = f_load(b + i); \
            if (m_all(valid_##name(x, y))) { \
                f_store(out + i, eval_##name(x, y)); \
            } else { \
                for (size_t lane = 0; lane < HX_FAST_WIDTH; ++lane) { \
                    out[i + lane] = cogitar_fast64_scalar_##name(a[i + lane], b[i + lane]); \
                } \
            } \
        } \
        for (; i < count; ++i) out[i] = cogitar_fast64_scalar_##name(a[i], b[i]); \
    }
HX_FAST64_UNARY(HX_FAST_VECTOR, HX_FAST_PREFIX)
HX_FAST64_BINARY(HX_FAST_VECTOR_PAIR, HX_FAST_PREFIX)
#undef HX_FAST_VECTOR
#undef HX_FAST_VECTOR_PAIR
#endif
