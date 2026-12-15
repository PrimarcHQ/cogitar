/* Array forms of sin, cos, tan, exp, log, asin, acos, atan, atan2 and pow, written once over a
per-ISA vector layer.

Each fast path repeats the scalar function's operations or proves the same rounding
with an error bound (binary64 tan). Every other lane is recomputed by
the scalar function. The algorithms and constants come from CORE-MATH
(Copyright (c) 2022-2026 Alexei Sibidanov and Paul Zimmermann, MIT) and Arm Optimized
Routines (Copyright (c) 2018-2023 Arm Limited, MIT); see THIRD_PARTY_NOTICES.md.

The including file defines W (double lanes), BATCH_HAS_FMA, the types vd, vu and vm, the
operations used below and BATCH_NAME(name). */

#include "batch_kernels.h"
#include "vendor/arm-optimized-routines/binary64_config.h"

#include <string.h>

#define F32_BLOCK (2 * W)

// Padding lanes take a fast path in every function, and their lane bits are dropped anyway.
#define PAD_VALUE 0.5

static inline vm in_range(vd x, double lo, double hi) {
    return m_and(d_ge(x, d_splat(lo)), d_le(x, d_splat(hi)));
}

// The exponent of a nearest-even sum with 1.5 * 2^52 holds an integer below 2^51 in its low bits.
static inline vu integer_bits(vd integral) {
    return as_u(d_add(integral, d_splat(0x1.8p52)));
}

static inline vd select_constant(vm m, double if_set, double if_clear) {
    return d_select(m, d_splat(if_set), d_splat(if_clear));
}

/* binary32, evaluated in unfused binary64 with zero gathers and zero FMA.
   All 8 unary fast paths are exhaustively verified 0-ULP against CORE-MATH across 2^32 inputs;
   atan2 and pow use rigorous Ziv rounding bounds with scalar fallback on near-midpoint lanes. */

static inline vd d_copysign(vd magnitude, vd sign) {
    const vu bit = u_splat(0x8000000000000000ull);
    return as_d(u_or(u_and(as_u(magnitude), u_xor(bit, u_splat(~0ull))), u_and(as_u(sign), bit)));
}

static inline vd d_flip_sign(vd a, vd sign) {
    return as_d(u_xor(as_u(a), u_and(as_u(sign), u_splat(0x8000000000000000ull))));
}

static inline vd f32_sin_poly9(vd r) {
    const vd z = d_mul(r, r);
    const vd z2 = d_mul(z, z);
    const vd z4 = d_mul(z2, z2);
    const vd z8 = d_mul(z4, z4);
    const vd p0 = d_add(d_splat(-0x1.5555555555555p-3), d_mul(d_splat(0x1.1111111111111p-7), z));
    const vd p1 = d_add(d_splat(-0x1.a01a01a01a00dp-13), d_mul(d_splat(0x1.71de3a556b9b6p-19), z));
    const vd p2 = d_add(d_splat(-0x1.ae64567e733b7p-26), d_mul(d_splat(0x1.612460b6ab17ep-33), z));
    const vd p3 = d_add(d_splat(-0x1.ae7ee3a7e62e7p-41), d_mul(d_splat(0x1.9507ff1d2eab1p-49), z));
    const vd q0 = d_add(p0, d_mul(p1, z2));
    const vd q1 = d_add(p2, d_mul(p3, z2));
    const vd p = d_add(d_add(q0, d_mul(q1, z4)), d_mul(d_splat(-0x1.275f3132d0bb5p-57), z8));
    return d_add(r, d_mul(p, d_mul(r, z)));
}

static inline vd sin_f32_core(vd x, vm *slow) {
    const vd ax = d_abs(x);
    *slow = m_not(d_le(ax, d_splat(4096.0)));
    const vd biased = d_add(d_mul(ax, d_splat(0x1.45f306dc9c883p-2)), d_splat(0x1.8p52));
    const vd q = d_sub(biased, d_splat(0x1.8p52));
    vd r = d_add(ax, d_mul(q, d_splat(-0x1.921fb54400000p+1)));
    r = d_add(r, d_mul(q, d_splat(-0x1.0b4611a600000p-33)));
    r = d_add(r, d_mul(q, d_splat(-0x1.3198a2e037073p-68)));
    const vd v = f32_sin_poly9(r);
    const vu flip = u_xor(u_shl(as_u(biased), 63), u_and(as_u(x), u_splat(0x8000000000000000ull)));
    return as_d(u_xor(as_u(v), flip));
}

static inline vd cos_f32_core(vd x, vm *slow) {
    const vd ax = d_abs(x);
    *slow = m_not(d_le(ax, d_splat(4096.0)));
    const vd biased = d_add(d_add(d_mul(ax, d_splat(0x1.45f306dc9c883p-2)), d_splat(-0.5)),
                            d_splat(0x1.8p52));
    const vd q = d_add(d_sub(biased, d_splat(0x1.8p52)), d_splat(0.5));
    vd r = d_add(ax, d_mul(q, d_splat(-0x1.921fb54400000p+1)));
    r = d_add(r, d_mul(q, d_splat(-0x1.0b4611a600000p-33)));
    r = d_add(r, d_mul(q, d_splat(-0x1.3198a2e037073p-68)));
    const vd v = f32_sin_poly9(r);
    const vu flip = u_xor(u_shl(as_u(biased), 63), u_splat(0x8000000000000000ull));
    return as_d(u_xor(as_u(v), flip));
}

static inline vd tan_f32_core(vd x, vm *slow) {
    const vd ax = d_abs(x);
    *slow = m_not(d_le(ax, d_splat(4096.0)));
    const vd biased = d_add(d_mul(ax, d_splat(0x1.45f306dc9c883p-1)), d_splat(0x1.8p52));
    const vd q = d_sub(biased, d_splat(0x1.8p52));
    const vu qi = as_u(biased);
    vd r = d_add(ax, d_mul(q, d_splat(-0x1.921fb54400000p0)));
    r = d_add(r, d_mul(q, d_splat(-0x1.0b4611a600000p-34)));
    r = d_add(r, d_mul(q, d_splat(-0x1.3198a2e037073p-69)));
    const vd z = d_mul(r, r);
    const vd z2 = d_mul(z, z);
    const vd z4 = d_mul(z2, z2);
    const vd p0 = d_add(d_splat(1.0), d_mul(d_splat(-0x1.1127ce4471426p-3), z));
    const vd p1 = d_add(d_splat(0x1.c0cc7e6a4fbd5p-9), d_mul(d_splat(-0x1.2b7013dc08874p-16), z));
    const vd rp = d_mul(r, d_add(p0, d_mul(p1, z2)));
    const vd q0 = d_add(d_splat(1.0), d_mul(d_splat(-0x1.dde93c778df68p-2), z));
    const vd q1 = d_add(d_splat(0x1.a46cf46d0be77p-6), d_mul(d_splat(-0x1.46d15249624d4p-12), z));
    const vd qv = d_add(d_add(q0, d_mul(q1, z2)), d_mul(d_splat(0x1.0b1c23ba1dbf0p-21), z4));
    const vm odd = u_eq(u_and(qi, u_splat(1)), u_splat(1));
    const vd num = d_select(odd, d_neg(qv), rp);
    const vd den = d_select(odd, rp, qv);
    return d_flip_sign(d_div(num, den), x);
}

static inline vd f32_exp_eval(vd d) {
    const vd biased = d_add(d_mul(d, d_splat(0x1.71547652b82fep+1)), d_splat(0x1.8p52));
    const vd q = d_sub(biased, d_splat(0x1.8p52));
    vd r = d_add(d, d_mul(q, d_splat(-0x1.62e42fefa2000p-2)));
    r = d_add(r, d_mul(q, d_splat(-0x1.9ef35793c7673p-42)));
    const vd z = d_mul(r, r);
    const vd z2 = d_mul(z, z);
    const vd p0 = d_add(d_splat(0x1.fffffffffffe0p-2), d_mul(d_splat(0x1.5555555555550p-3), r));
    const vd p1 = d_add(d_splat(0x1.5555555596fedp-5), d_mul(d_splat(0x1.1111111128f13p-7), r));
    const vd p2 = d_add(d_splat(0x1.6c16bc15790cep-10), d_mul(d_splat(0x1.a019fdbe42f9fp-13), r));
    const vd p3 = d_add(d_splat(0x1.a0611c3b5946fp-16), d_mul(d_splat(0x1.7211eff4b1e4ep-19), r));
    const vd p = d_add(d_add(p0, d_mul(p1, z)), d_mul(d_add(p2, d_mul(p3, z)), z2));
    const vd poly = d_add(d_splat(1.0), d_add(r, d_mul(p, z)));
    const vu qb = as_u(biased);
    const vu exp_u = u_shr(u_add(qb, u_splat(2046)), 1);
    const vm odd = u_eq(u_and(qb, u_splat(1)), u_splat(1));
    const vu mant = as_u(d_select(odd, as_d(u_splat(0x0006a09e667f3bcdull)), as_d(u_splat(0))));
    return d_mul(poly, as_d(u_add(u_shl(exp_u, 52), mant)));
}

static inline vd exp_f32_core(vd z, vm *slow) {
    const vm valid = m_and(d_ge(z, d_splat(-0x1.9fe368p+6)), d_lt(z, d_splat(0x1.62e43p+6)));
    *slow = m_not(valid);
    return f32_exp_eval(d_select(valid, z, d_splat(0.0)));
}

static inline vd f32_log_eval(vd x) {
    const vu bits = as_u(x);
    const vd biased = as_d(u_add(u_shr(bits, 52), u_splat(0x4330000000000000ull)));
    const vd m = as_d(u_or(u_and(bits, u_splat(0x000fffffffffffffull)),
                           u_splat(0x3ff0000000000000ull)));
    const vm small = d_le(m, d_splat(0x1.6a09e667f3bcdp0));
    const vd frac = d_select(small, m, d_mul(m, d_splat(0.5)));
    const vd e = d_sub(biased, select_constant(small, 0x1p52 + 1023.0, 0x1p52 + 1022.0));
    const vd t = d_div(d_sub(frac, d_splat(1.0)), d_add(frac, d_splat(1.0)));
    const vd z = d_mul(t, t);
    const vd w = d_mul(z, z);
    const vd p0 = d_add(d_splat(0x1.5555555555558p-1), d_mul(d_splat(0x1.99999999952e2p-2), z));
    const vd p1 = d_add(d_splat(0x1.2492492df148dp-2), d_mul(d_splat(0x1.c71c62e5800a1p-3), z));
    const vd p2 = d_add(d_splat(0x1.7462b4ab2ef6bp-3), d_mul(d_splat(0x1.39fe606542ddep-3), z));
    const vd hi = d_add(p2, d_mul(d_splat(0x1.2b584aae78a57p-3), w));
    const vd p = d_add(p0, d_mul(d_add(p1, d_mul(hi, w)), w));
    const vd log_m = d_add(d_add(t, t), d_mul(p, d_mul(t, z)));
    const vd low = d_add(log_m, d_mul(e, d_splat(0x1.a39ef35793c76p-33)));
    return d_add(low, d_mul(e, d_splat(0x1.62e42fee00000p-1)));
}

static inline vd log_f32_core(vd x, vm *slow) {
    const vm valid = m_and(d_lt(d_splat(0.0), x), d_lt(x, d_splat(INFINITY)));
    const vd res = f32_log_eval(d_select(valid, x, d_splat(1.0)));
    // Only 5 binary32 inputs in all of (0, +inf) need refinement; the midpoint check catches them all.
    const vu tail = u_and(u_add(as_u(res), u_splat(0x10000040ull)), u_splat(0x1fffffffull));
    *slow = m_or(m_not(valid), u_lt(tail, u_splat(128)));
    return res;
}

static inline vd f32_asin_poly12(vd z) {
    const vd z2 = d_mul(z, z);
    const vd z4 = d_mul(z2, z2);
    const vd z8 = d_mul(z4, z4);
    const vd p0 = d_add(d_splat(0x1.555555555554fp-3), d_mul(d_splat(0x1.3333333336da5p-4), z));
    const vd p1 = d_add(d_splat(0x1.6db6db684b6a1p-5), d_mul(d_splat(0x1.f1c71f95269afp-6), z));
    const vd p2 = d_add(d_splat(0x1.6e8b2b3b10be4p-6), d_mul(d_splat(0x1.1c593c7b1d958p-6), z));
    const vd p3 = d_add(d_splat(0x1.c87265d47ef49p-7), d_mul(d_splat(0x1.8522ddffa6208p-7), z));
    const vd p4 = d_add(d_splat(0x1.ff5fc4d14c735p-8), d_mul(d_splat(0x1.06b9d26d10838p-6), z));
    const vd p5 = d_add(d_splat(-0x1.603991d6060e0p-7), d_mul(d_splat(0x1.cd864394d2ff2p-6), z));
    const vd q0 = d_add(p0, d_mul(p1, z2));
    const vd q1 = d_add(p2, d_mul(p3, z2));
    const vd q2 = d_add(p4, d_mul(p5, z2));
    return d_add(d_add(q0, d_mul(q1, z4)), d_mul(q2, z8));
}

static inline vd asin_f32_core(vd x, vm *slow) {
    const vd a = d_abs(x);
    const vm valid = d_le(a, d_splat(1.0));
    *slow = m_not(valid);
    const vm small = d_le(a, d_splat(0.5));
    const vd h = d_mul(d_sub(d_splat(1.0), a), d_splat(0.5));
    const vd z = d_select(small, d_mul(a, a), h);
    const vd pz = d_mul(f32_asin_poly12(z), z);
    const vd root = d_sqrt(d_select(valid, h, d_splat(0.0)));
    const vd r = d_select(small, a, d_neg(d_add(root, root)));
    const vd off = select_constant(small, 0.0, 0x1.921fb54442d18p0);
    const vd val = d_add(off, d_add(r, d_mul(pz, r)));
    return d_flip_sign(val, x);
}

static inline vd acos_f32_core(vd x, vm *slow) {
    const vd a = d_abs(x);
    const vm valid = d_le(a, d_splat(1.0));
    const vm exc = m_or(d_eq(x, d_splat(0x1.04c444p-12)), d_eq(x, d_splat(0x1.110b46p-26)));
    *slow = m_or(m_not(valid), exc);
    const vm small = d_le(a, d_splat(0.5));
    const vd h = d_mul(d_sub(d_splat(1.0), a), d_splat(0.5));
    const vd z = d_select(small, d_mul(a, a), h);
    const vd pz = d_mul(f32_asin_poly12(z), z);
    const vd root = d_sqrt(d_select(valid, h, d_splat(0.0)));
    const vd r = d_select(small, a, root);
    const vd s = d_add(r, d_mul(pz, r));
    const vd twice = d_add(s, s);
    const vd large = d_select(d_ge(x, d_splat(0.0)), twice,
                              d_sub(d_splat(2.0 * 0x1.921fb54442d18p0), twice));
    return d_select(small, d_sub(d_splat(0x1.921fb54442d18p0), d_flip_sign(s, x)), large);
}

static inline vd f32_atan_poly11(vd r) {
    const vd z = d_mul(r, r);
    const vd z2 = d_mul(z, z);
    const vd z4 = d_mul(z2, z2);
    const vd z8 = d_mul(z4, z4);
    const vd p0 = d_add(d_splat(-0x1.5555555555555p-2), d_mul(d_splat(0x1.999999999934cp-3), z));
    const vd p1 = d_add(d_splat(-0x1.2492492436201p-3), d_mul(d_splat(0x1.c71c71853d7fap-4), z));
    const vd p2 = d_add(d_splat(-0x1.745d0b28a7e37p-4), d_mul(d_splat(0x1.3b1263064f6b9p-4), z));
    const vd p3 = d_add(d_splat(-0x1.10fa77b1a6d57p-4), d_mul(d_splat(0x1.dfe6497e96323p-5), z));
    const vd p4 = d_add(d_splat(-0x1.a0999c632b6edp-5), d_mul(d_splat(0x1.4162c02b1dda3p-5), z));
    const vd q0 = d_add(p0, d_mul(p1, z2));
    const vd q1 = d_add(p2, d_mul(p3, z2));
    const vd q2 = d_add(p4, d_mul(d_splat(-0x1.3a31b1c0fd3b7p-6), z2));
    const vd p = d_add(d_add(q0, d_mul(q1, z4)), d_mul(q2, z8));
    return d_add(r, d_mul(p, d_mul(r, z)));
}

static inline vd atan_f32_core(vd x, vm *slow) {
    const vd a = d_abs(x);
    *slow = m_or(d_ne(x, x), d_eq(a, d_splat(0x1.1ad646p-4)));
    const vm gt_lo = d_lt(d_splat(0x1.a827999fcef32p-2), a);
    const vm gt_hi = d_lt(d_splat(0x1.3504f333f9de6p+1), a);
    const vd num = d_select(gt_hi, d_splat(-1.0), d_sub(a, d_splat(1.0)));
    const vd den = d_select(gt_hi, a, d_add(a, d_splat(1.0)));
    const vd r = d_select(gt_lo, d_div(num, den), a);
    const vd theta = f32_atan_poly11(r);
    const vd off = d_select(gt_hi, d_splat(0x1.921fb54442d18p0),
                            select_constant(gt_lo, 0x1.921fb54442d18p-1, 0.0));
    return d_flip_sign(d_add(off, theta), x);
}

static inline vd atan2_f32_core(vd y, vd x, vu y_bits, vu x_bits, vm *slow) {
    (void)y_bits;
    (void)x_bits;
    const vd a = d_abs(x);
    const vd b = d_abs(y);
    const vm finite = m_and(d_lt(a, d_splat(INFINITY)), d_lt(b, d_splat(INFINITY)));
    const vm nonzero = m_and(d_lt(d_splat(0.0), a), d_lt(d_splat(0.0), b));
    const vm valid = m_and(finite, nonzero);
    const vm swap = d_lt(a, b);
    const vd large = d_select(valid, d_select(swap, b, a), d_splat(1.0));
    const vd small = d_select(valid, d_select(swap, a, b), d_splat(0.0));
    const vm gt = d_lt(d_mul(large, d_splat(0x1.a827999fcef32p-2)), small);
    const vd num = d_select(gt, d_sub(small, large), small);
    const vd den = d_select(gt, d_add(small, large), large);
    const vd theta = d_add(select_constant(gt, 0x1.921fb54442d18p-1, 0.0),
                           f32_atan_poly11(d_div(num, den)));
    const vd val = d_select(swap, d_sub(d_splat(0x1.921fb54442d18p0), theta), theta);
    const vd qval = d_select(d_ge(x, d_splat(0.0)), val,
                             d_sub(d_splat(2.0 * 0x1.921fb54442d18p0), val));
    const vd res = d_flip_sign(qval, y);
    const vu tail = u_and(u_add(as_u(res), u_splat(0x10000040ull)), u_splat(0x1fffffffull));
    *slow = m_or(m_not(valid), m_or(u_lt(tail, u_splat(128)), d_lt(d_abs(res), d_splat(0x1p-126))));
    return res;
}

static inline vd pow_f32_core(vd x, vd y, vu x_bits, vu y_bits, vm *slow) {
    (void)x_bits;
    (void)y_bits;
    const vd ay = d_abs(y);
    const vm valid = m_and(m_and(d_lt(d_splat(0.0), x), d_lt(x, d_splat(INFINITY))),
                           m_and(m_not(d_eq(x, d_splat(1.0))),
                                 m_and(d_lt(d_splat(0.0), ay), d_lt(ay, d_splat(INFINITY)))));
    const vd d = d_mul(y, f32_log_eval(d_select(valid, x, d_splat(1.0))));
    const vm in_exp = d_le(d_abs(d), d_splat(87.0));
    const vd res = f32_exp_eval(d_select(m_and(valid, in_exp), d, d_splat(0.0)));
    const vu tail = u_and(u_add(as_u(res), u_splat(0x10001000ull)), u_splat(0x1fffffffull));
    *slow = m_or(m_not(m_and(valid, in_exp)), u_lt(tail, u_splat(8192)));
    return res;
}

// Converts an integer below 2^51 in magnitude, held as two's complement, exactly.
static inline vd small_int_to_double(vu value) {
    return d_sub(as_d(u_add(as_u(d_splat(0x1.8p52)), value)), d_splat(0x1.8p52));
}

/* binary64 exp and log from Arm Optimized Routines, without FMA as built here. */

static inline vd exp_f64_core(vd x, vm *slow) {
    const struct exp_data *data = &hx_arm_exp_data;
    *slow = m_not(m_and(d_ge(d_abs(x), d_splat(0x1p-54)), d_lt(d_abs(x), d_splat(512.0))));
    const vd z = d_mul(d_splat(data->invln2N), x);
    vd kd = d_add(z, d_splat(data->shift));
    const vu ki = as_u(kd);
    kd = d_sub(kd, d_splat(data->shift));
    const vd r = d_add(d_add(x, d_mul(kd, d_splat(data->negln2hiN))),
                       d_mul(kd, d_splat(data->negln2loN)));
    const vu idx = u_shl(u_and(ki, u_splat((1u << EXP_TABLE_BITS) - 1)), 1);
    const vu top = u_shl(ki, 52 - EXP_TABLE_BITS);
    const vd tail = as_d(d_gather_u(data->tab, idx));
    const vu sbits = u_add(d_gather_u(data->tab + 1, idx), top);
    const vd r2 = d_mul(r, r);
    const double *c = data->poly;
    const vd tmp = d_add(d_add(d_add(tail, r), d_mul(r2, d_add(d_splat(c[0]), d_mul(r, d_splat(c[1]))))),
                         d_mul(d_mul(r2, r2), d_add(d_splat(c[2]), d_mul(r, d_splat(c[3])))));
    const vd scale = as_d(sbits);
    return d_add(scale, d_mul(scale, tmp));
}

static inline vd log_near_one(vd x) {
    const double *b = hx_arm_log_data.poly1;
    const vd r = d_sub(x, d_splat(1.0));
    const vd r2 = d_mul(r, r), r3 = d_mul(r, r2);
    const vd p3 = d_add(d_add(d_add(d_splat(b[7]), d_mul(r, d_splat(b[8]))), d_mul(r2, d_splat(b[9]))),
                        d_mul(r3, d_splat(b[10])));
    const vd p2 = d_add(d_add(d_add(d_splat(b[4]), d_mul(r, d_splat(b[5]))), d_mul(r2, d_splat(b[6]))),
                        d_mul(r3, p3));
    const vd p1 = d_add(d_add(d_add(d_splat(b[1]), d_mul(r, d_splat(b[2]))), d_mul(r2, d_splat(b[3]))),
                        d_mul(r3, p2));
    vd y = d_mul(r3, p1);
    vd w = d_mul(r, d_splat(0x1p27));
    const vd rhi = d_sub(d_add(r, w), w);
    const vd rlo = d_sub(r, rhi);
    w = d_mul(d_mul(rhi, rhi), d_splat(b[0]));
    const vd hi = d_add(r, w);
    vd lo = d_add(d_sub(r, hi), w);
    lo = d_add(lo, d_mul(d_mul(d_splat(b[0]), rlo), d_add(rhi, r)));
    y = d_add(y, lo);
    return d_add(y, hi);
}

static inline vd log_f64_core(vd x, vm *slow) {
    const struct log_data *data = &hx_arm_log_data;
    *slow = m_not(m_and(d_ge(x, d_splat(0x1p-1022)), d_lt(x, d_splat(INFINITY))));
    const vu ix = as_u(x);
    const vu tmp = u_sub(ix, u_splat(0x3fe6000000000000));
    const vu i = u_and(u_shr(tmp, 52 - LOG_TABLE_BITS), u_splat((1u << LOG_TABLE_BITS) - 1));
    // Sign-extend the top 12 bits of tmp, then convert them exactly through the 1.5 * 2^52 sum.
    const vu k = u_sub(u_xor(u_shr(tmp, 52), u_splat(0x800)), u_splat(0x800));
    const vd kd = d_sub(as_d(u_add(u_splat(0x4338000000000000), k)), d_splat(0x1.8p52));
    const vu iz = u_sub(ix, u_and(tmp, u_splat(0xfffull << 52)));
    const vu i2 = u_shl(i, 1);
    const vd invc = d_gather(&data->tab[0].invc, i2);
    const vd logc = d_gather(&data->tab[0].logc, i2);
    const vd chi = d_gather(&data->tab2[0].chi, i2);
    const vd clo = d_gather(&data->tab2[0].clo, i2);
    const vd z = as_d(iz);
    const vd r = d_mul(d_sub(d_sub(z, chi), clo), invc);
    const vd w = d_add(d_mul(kd, d_splat(data->ln2hi)), logc);
    const vd hi = d_add(w, r);
    const vd lo = d_add(d_add(d_sub(w, hi), r), d_mul(kd, d_splat(data->ln2lo)));
    const vd r2 = d_mul(r, r);
    const double *a = data->poly;
    const vd inner = d_add(d_add(d_splat(a[1]), d_mul(r, d_splat(a[2]))),
                           d_mul(r2, d_add(d_splat(a[3]), d_mul(r, d_splat(a[4])))));
    const vd y = d_add(d_add(d_add(lo, d_mul(r2, d_splat(a[0]))), d_mul(d_mul(r, r2), inner)), hi);
    const vm near_one = m_and(d_ge(x, d_splat(1.0 - 0x1p-4)), d_lt(x, d_splat(1.0 + 0x1.09p-4)));
    if (m_bits(near_one) == 0) return y;
    return d_select(near_one, log_near_one(x), y);
}

#if BATCH_HAS_FMA

/* binary64 sin and cos from CORE-MATH: their fast paths use fma, so they need hardware FMA. */

static inline vd mul_dd(vd xh, vd xl, vd ch, vd cl, vd *l) {
    const vd ahhh = d_mul(xh, ch);
    *l = d_add(d_add(d_mul(xh, cl), d_mul(xl, ch)), d_fma(xh, ch, d_neg(ahhh)));
    return ahhh;
}

static inline vd fast_sum(vd xh, vd xl, vd yh, vd yl, vd *e) {
    const vd s = d_add(xh, yh), z = d_sub(s, xh);
    *e = d_add(d_add(xl, yl), d_sub(yh, z));
    return s;
}

typedef struct {
    vd r, r2, u1[4], u2[4];
    vu j;
} SinCosReduced;

static inline SinCosReduced reduce_sincos(vd ax) {
    SinCosReduced out;
    const vd k = d_roundeven(d_mul(d_splat(0x1.45f306dc9c883p+12), ax));
    const vd rh = d_fma(k, d_splat(-0x1.921fb54442d18p-13), ax);
    const vd rl = d_mul(k, d_splat(-0x1.1a62633145c07p-67));
    out.r = d_add(rh, rl);
    out.r2 = d_mul(out.r, out.r);
    out.j = integer_bits(k);
    const vu i1 = u_shl(u_and(u_shr(out.j, 7), u_splat(0x7f)), 2);
    const vu i2 = u_shl(u_and(out.j, u_splat(0x7f)), 2);
    for (int c = 0; c < 4; ++c) {
        out.u1[c] = d_gather(&cogitar_core_math_sin_u1[0][c], i1);
        out.u2[c] = d_gather(&cogitar_core_math_sin_u2[0][c], i2);
    }
    return out;
}

static inline vd sincos_finish(vd fh, vd fl, vu sbit, vm special, vm *slow) {
    const vd sign = d_select(u_eq(sbit, u_splat(1)), d_splat(-1.0), d_splat(1.0));
    fh = d_mul(sign, fh);
    fl = d_mul(sign, fl);
    const vd eps = d_splat(0x1.dep-64);
    const vd lb = d_add(fh, d_sub(fl, eps)), ub = d_add(fh, d_add(fl, eps));
    *slow = m_or(special, d_ne(lb, ub));
    return lb;
}

static inline vd sin_f64_core(vd x, vm *slow) {
    const vd ax = d_abs(x);
    const vm special = m_not(m_and(d_ge(ax, d_splat(0x1p-26)), d_lt(ax, d_splat(0x1p31))));
    const SinCosReduced s = reduce_sincos(ax);
    const vu sbit = u_xor(u_shr(as_u(x), 63), u_and(u_shr(s.j, 14), u_splat(1)));
    vd s1l, s2l, sl;
    const vd s1h = mul_dd(s.u1[0], s.u1[1], s.u2[2], s.u2[3], &s1l);
    const vd s2h = mul_dd(s.u2[0], s.u2[1], s.u1[2], s.u1[3], &s2l);
    const vd sh_sum = fast_sum(s1h, s1l, s2h, s2l, &sl);
    const vd ch_sum = d_sub(d_mul(s.u1[2], s.u2[2]), d_mul(s.u1[0], s.u2[0]));
    const vd sh = d_mul(s.r, d_sub(d_splat(1.0), d_mul(d_splat(0x1.55555553068fp-3), s.r2)));
    const vd ch = d_mul(s.r2, d_add(d_splat(-0.5), d_mul(d_splat(0x1.55555553bfd3p-5), s.r2)));
    const vd fl = d_add(d_add(sl, d_mul(sh_sum, ch)), d_mul(ch_sum, sh));
    return sincos_finish(sh_sum, fl, sbit, special, slow);
}

static inline vd cos_f64_core(vd x, vm *slow) {
    const vd ax = d_abs(x);
    const vm special = m_not(m_and(d_ge(ax, d_splat(0x1p-27)), d_lt(ax, d_splat(0x1p31))));
    const SinCosReduced s = reduce_sincos(ax);
    const vu sbit = u_and(u_shr(s.j, 14), u_splat(1));
    vd c1l, c2l, cl;
    const vd c1h = mul_dd(s.u1[2], s.u1[3], s.u2[2], s.u2[3], &c1l);
    const vd c2h = mul_dd(s.u2[0], s.u2[1], s.u1[0], s.u1[1], &c2l);
    const vd ch_sum = fast_sum(c1h, c1l, d_neg(c2h), d_neg(c2l), &cl);
    const vd sh_sum = d_add(d_mul(s.u1[0], s.u2[2]), d_mul(s.u1[2], s.u2[0]));
    const vd sh = d_mul(s.r, d_sub(d_splat(1.0), d_mul(d_splat(0x1.55555553068fp-3), s.r2)));
    const vd ch = d_mul(s.r2, d_add(d_splat(-0.5), d_mul(d_splat(0x1.55555553bfd3p-5), s.r2)));
    const vd fl = d_sub(d_add(cl, d_mul(ch_sum, ch)), d_mul(sh_sum, sh));
    return sincos_finish(ch_sum, fl, sbit, special, slow);
}

/* binary64 tan from CORE-MATH, with a guarded extension of the short reduction. */

typedef struct {
    vd h, l;
} DoubleDouble;

static inline DoubleDouble exact_mul(vd a, vd b) {
    DoubleDouble out;
    out.h = d_mul(a, b);
    out.l = d_fma(a, b, d_neg(out.h));
    return out;
}

static inline DoubleDouble scaled_mul(vd a, vd bh, vd bl) {
    DoubleDouble out = exact_mul(a, bh);
    out.l = d_fma(a, bl, out.l);
    return out;
}

static inline DoubleDouble quick_two_sum(vd a, vd b) {
    DoubleDouble out;
    out.h = d_add(a, b);
    out.l = d_sub(b, d_sub(out.h, a));
    return out;
}

static inline DoubleDouble tan_even_odd_poly(const double *p, vd uh, vd ul) {
    vd t = d_splat(p[4]);
    t = d_fma(t, uh, d_splat(p[3]));
    t = d_fma(t, uh, d_splat(p[2]));
    const DoubleDouble product = scaled_mul(t, uh, ul);
    DoubleDouble out = quick_two_sum(d_splat(p[0]), product.h);
    out.l = d_add(product.l, d_add(d_splat(p[1]), out.l));
    return out;
}

static inline DoubleDouble divide_dd(DoubleDouble b, DoubleDouble a) {
    const vd y = d_div(d_splat(1.0), a.h);
    DoubleDouble out;
    out.h = d_mul(b.h, y);
    const vd eh = d_fma(a.h, d_neg(out.h), b.h);
    const vd el = d_fma(a.l, d_neg(out.h), b.l);
    out.l = d_mul(y, d_add(eh, el));
    return out;
}

static inline vd tan_f64_core(vd x, vm *slow) {
    const vd ax = d_abs(x);
    vm special = m_not(m_and(d_lt(d_splat(0x1.d12ed0af1a27ep-27), ax),
                             d_le(ax, d_splat(0x1p8))));
    DoubleDouble red = exact_mul(d_splat(0x1.45f306dc9c883p-3), ax);
    red.l = d_fma(d_splat(-0x1.6b01ec5417056p-57), ax, red.l);
    const vd octant = d_floor(d_mul(red.h, d_splat(0x1p11)));
    red.h = d_fma(octant, d_splat(-0x1p-11), red.h);
    // As in the scalar short reduction, up to 256, CH*x < 41,
    // so its exact residual is <= 2^-48 and |CL*x| < 2^-48. Rounding their sum and
    // truncating 1/(2*pi) (error < 2^-110.523 in tan.c) cost < 2^-99 turns together.
    // Stay 2^-23 turns from either cell edge: neither folding nor the table correction
    // (< 2^-24) can lose the low word. Both sin and cos exceed 2^-22 in magnitude,
    // so the reduction contributes < 2*pi*2^-77 relative, below tan_fast's 2^-67.814.
    const vm interior = in_range(red.h, 0x1p-23, 0x1p-11 - 0x1p-23);
    special = m_or(special, m_and(d_lt(d_splat(0x1.921fb54442d17p+2), ax), m_not(interior)));
    vu i = u_and(integer_bits(octant), u_splat(0x3ff));
    const vu half = u_shr(i, 9);
    vu is_tan = u_xor(half, u_splat(1));
    const vu neg = u_xor(u_shr(as_u(x), 63), half);
    i = u_and(i, u_splat(0x1ff));
    // The upper half of the quadrant mirrors to cot of the complement.
    const vm mirror = u_eq(u_and(i, u_splat(0x100)), u_splat(0x100));
    is_tan = u_xor(is_tan, u_shr(u_and(i, u_splat(0x100)), 8));
    i = as_u(d_select(mirror, as_d(u_sub(u_splat(0x1ff), i)), as_d(i)));
    red.h = d_select(mirror, d_sub(d_splat(0x1p-11), red.h), red.h);
    red.l = d_select(mirror, d_neg(red.l), red.l);
    special = m_or(special, m_and(u_eq(i, u_splat(0)), d_lt(red.h, d_splat(0x1p-37))));
    const vu row = u_add(u_shl(i, 1), i);
    const vd sc0 = d_gather(&cogitar_core_math_tan_sc[0][0], row);
    const vd sc1 = d_gather(&cogitar_core_math_tan_sc[0][1], row);
    const vd sc2 = d_gather(&cogitar_core_math_tan_sc[0][2], row);
    red = quick_two_sum(d_sub(red.h, sc0), red.l);
    DoubleDouble u = exact_mul(red.h, red.h);
    u.l = d_fma(d_add(red.h, red.h), red.l, u.l);
    // sin2pi needs one more product by h + l; cos2pi is the polynomial itself.
    const DoubleDouble ps = tan_even_odd_poly(cogitar_core_math_tan_ps_fast, u.h, u.l);
    DoubleDouble s = exact_mul(ps.h, red.h);
    s.l = d_fma(ps.h, red.l, d_fma(ps.l, red.h, s.l));
    DoubleDouble c = tan_even_odd_poly(cogitar_core_math_tan_pc_fast, u.h, u.l);
    const DoubleDouble s0 = scaled_mul(sc2, s.h, s.l);
    const DoubleDouble c0 = scaled_mul(sc1, c.h, c.l);
    DoubleDouble sine = quick_two_sum(c0.h, s0.h);
    sine.l = d_add(sine.l, d_add(s0.l, c0.l));
    c = scaled_mul(sc2, c.h, c.l);
    s = scaled_mul(sc1, s.h, s.l);
    DoubleDouble cosine = quick_two_sum(c.h, d_neg(s.h));
    cosine.l = d_add(cosine.l, d_sub(c.l, s.l));
    const vm tan_lane = u_eq(is_tan, u_splat(1));
    DoubleDouble num, den;
    num.h = d_select(tan_lane, sine.h, cosine.h);
    num.l = d_select(tan_lane, sine.l, cosine.l);
    den.h = d_select(tan_lane, cosine.h, sine.h);
    den.l = d_select(tan_lane, cosine.l, sine.l);
    DoubleDouble t = divide_dd(num, den);
    const vd sign = d_select(u_eq(neg, u_splat(1)), d_splat(-1.0), d_splat(1.0));
    t.h = d_mul(t.h, sign);
    t.l = d_mul(t.l, sign);
    const vd err = d_mul(t.h, d_splat(0x1.1ap-66));
    const vd left = d_add(t.h, d_sub(t.l, err)), right = d_add(t.h, d_add(t.l, err));
    *slow = m_or(special, d_ne(left, right));
    return left;
}

// CORE-MATH cr_atan2's first interval. Extreme scales, exponent gaps, axes and
// ambiguous roundings stay with the scalar kernel, including both refinement stages.
static inline vd atan2_f64_core(vd y0, vd x0, vu y_bits, vu x_bits, vm *slow) {
    const vd ax = d_abs(x0), ay = d_abs(y0);
    const vm swap = d_lt(ax, ay);
    const vd large = d_select(swap, ay, ax), small = d_select(swap, ax, ay);
    const vm valid = m_and(in_range(large, 0x1p-450, 0x1p450),
                           d_ge(small, d_mul(large, d_splat(0x1p-52))));
    // Clamp before division so the table index is always in [0,64], even for 0/0.
    const vd x = d_select(valid, large, d_splat(1.0));
    const vd y = d_select(valid, small, d_splat(0.0));
    const vd jj = d_add(d_div(y, x), d_splat(2.0 + 0x1p-7));
    const vu j = u_and(u_shr(as_u(jj), 45), u_splat(127));
    const vd t = d_mul(small_int_to_double(j), d_splat(0x1p-6));
    const vd num = d_fma(d_neg(t), x, y), den = d_fma(t, y, x);
    const vd ratio = d_div(num, den);
    const vu sign_bit = u_splat(1ull << 63);
    const vu sign = u_xor(u_and(u_xor(x_bits, y_bits), sign_bit),
                          as_u(select_constant(swap, -0.0, 0.0)));
    // The quadrant offset is +/-pi/2 on swapped lanes and +/-pi or zero otherwise.
    const vd factor = d_select(swap, d_splat(1.0), select_constant(d_lt(x0, d_splat(0)), 2, 0));
    const vd quadrant = as_d(u_xor(as_u(factor), u_and(y_bits, sign_bit)));
    const vu row = u_shl(j, 1);
    const vd hi = d_gather(&cogitar_core_math_atan2_f2[0][1], row);
    const vd lo = d_gather(&cogitar_core_math_atan2_f2[0][0], row);
    const vd fh = d_add(as_d(u_xor(as_u(hi), sign)), d_mul(quadrant, d_splat(0x1.921fb54442d18p+0)));
    const vd fl = d_add(as_d(u_xor(as_u(lo), sign)), d_mul(quadrant, d_splat(0x1.1a62633145c07p-54)));
    const vd z = as_d(u_xor(as_u(ratio), sign)), z2 = d_mul(z, z);
    const vd p = d_add(d_splat(0x1.999999860e1cap-3), d_mul(z2, d_splat(-0x1.248ad469844a1p-3)));
    const vd dz = d_mul(d_mul(z, z2), d_add(d_splat(-0x1.55555555554d2p-2), d_mul(z2, p)));
    const vd eps = d_add(d_mul(d_abs(z), d_splat(0x1.051p-51)), d_splat(0x1p-90));
    const DoubleDouble r = quick_two_sum(fh, z);
    const vd rl = d_add(d_add(fl, dz), r.l);
    const vd lb = d_add(r.h, d_sub(rl, eps)), ub = d_add(r.h, d_add(rl, eps));
    *slow = m_or(m_not(valid), d_ne(lb, ub));
    return ub;
}

/* Phase 1 of CORE-MATH binary64 pow (Copyright (c) 2022-2025 CERN and Inria,
   MIT; see THIRD_PARTY_NOTICES.md). Keep the scalar grouping, including explicit FMAs. */

static inline DoubleDouble pow_product(DoubleDouble a, DoubleDouble b) {
    DoubleDouble p = exact_mul(a.h, b.h);
    p.l = d_fma(a.h, b.l, d_fma(a.l, b.h, p.l));
    return p;
}

static inline DoubleDouble pow_log(vu bits, vm *slow) {
    const vu mantissa = u_and(bits, u_splat((1ull << 52) - 1));
    const vd norm = as_d(u_or(mantissa, u_splat(0x3ffull << 52)));
    const vm upper = d_ge(norm, d_splat(0x1.6a09e667f3bcdp+0));
    const vd t = d_mul(norm, select_constant(upper, 0.5, 1.0));
    const vd e = d_sub(small_int_to_double(u_shr(bits, 52)), select_constant(upper, 1022, 1023));
    // Normalising from the fraction bits alone bounds the index even on a rejected lane.
    const vu i = u_and(integer_bits(d_floor(d_mul(t, d_splat(256.0)))), u_splat(511));
    const vu index = u_sub(i, u_splat(181));
    const vu row = u_shl(index, 1);
    const vd z = d_fma(d_gather(cogitar_core_math_pow_inverse, index), t, d_splat(-1.0));
    const vd th = d_fma(e, d_splat(0x1.62e42fefa38p-1),
                        d_gather(&cogitar_core_math_pow_log_inv[0][0], row));
    const vd tl = d_fma(e, d_splat(0x1.ef35793c7673p-45),
                        d_gather(&cogitar_core_math_pow_log_inv[0][1], row));
    const double *p = cogitar_core_math_pow_p1;
    const DoubleDouble square = exact_mul(z, z);
    const vd high = d_fma(d_splat(p[5]), z, d_splat(p[4]));
    const vd mid = d_fma(d_splat(p[3]), z, d_splat(p[2]));
    const vd low = d_fma(d_splat(p[1]), z, d_splat(p[0]));
    const vd poly = d_fma(d_fma(high, square.h, mid), square.h, low);
    const vd ph = d_mul(d_splat(-0.5), square.h);
    const vd pl = d_fma(d_mul(poly, square.h), z, d_mul(d_splat(-0.5), square.l));
    const DoubleDouble sum = quick_two_sum(th, z);
    DoubleDouble log = quick_two_sum(sum.h, ph);
    log.l = d_add(log.l, d_add(d_add(sum.l, tl), pl));
    // Scalar log_1 renormalises and widens its interval on cancellation; defer those lanes.
    *slow = d_lt(d_mul(d_abs(log.h), d_splat(0x1p-24)), d_abs(log.l));
    return log;
}

static inline DoubleDouble pow_exp(DoubleDouble r) {
    const vd k = d_roundeven(d_mul(r.h, d_splat(0x1.71547652b82fep+12)));
    const vd zh = d_fma(d_splat(-0x1.62e42fefa39efp-13), k, r.h);
    const vd zl = d_fma(d_splat(-0x1.abc9e3b39803fp-68), k, r.l);
    const vd z = d_add(zh, zl);
    const double *q = cogitar_core_math_pow_q1;
    vd p = d_fma(d_splat(q[4]), z, d_splat(q[3]));
    p = d_fma(p, z, d_splat(q[2]));
    p = d_fma(p, z, d_splat(q[1]));
    const DoubleDouble term = exact_mul(z, p);
    DoubleDouble poly = quick_two_sum(d_splat(q[0]), term.h);
    poly.l = d_add(poly.l, term.l);

    // Only the low 24 bits of k matter: two six-bit table indices followed by
    // the signed scale exponent. The bias from integer_bits vanishes in the shift.
    const vu bits = integer_bits(k);
    const vu i1 = u_shl(u_and(bits, u_splat(63)), 1);
    const vu i2 = u_shl(u_and(u_shr(bits, 6), u_splat(63)), 1);
    const DoubleDouble a = {d_gather(&cogitar_core_math_pow_t2[0][0], i1),
                            d_gather(&cogitar_core_math_pow_t2[0][1], i1)};
    const DoubleDouble b = {d_gather(&cogitar_core_math_pow_t1[0][0], i2),
                            d_gather(&cogitar_core_math_pow_t1[0][1], i2)};
    const vd scale = as_d(u_shl(u_add(u_shr(bits, 12), u_splat(1023)), 52));
    DoubleDouble result = pow_product(pow_product(a, b), poly);
    result.h = d_mul(result.h, scale);
    result.l = d_mul(result.l, scale);
    return result;
}

static inline vd pow_f64_core(vd x, vd y, vu x_bits, vu y_bits, vm *slow) {
    (void)y_bits;
    const vm valid = m_and(in_range(x, 0x1p-512, 0x1p512), in_range(d_abs(y), 0x1p-100, 0x1p16));
    const DoubleDouble log = pow_log(x_bits, slow);
    const DoubleDouble r = scaled_mul(d_select(valid, y, d_splat(1.0)), log.h, log.l);
    // Stay strictly inside exp_1's normal range; scalar handles special values, signs,
    // very small products, overflow, underflow and every unresolved rounding.
    const vm normal = in_range(d_abs(r.h), 0x1p-100, 512.0);
    const DoubleDouble bounded = {d_select(normal, r.h, d_splat(0.0)),
                                  d_select(normal, r.l, d_splat(0.0))};
    const DoubleDouble result = pow_exp(bounded);
    const vd err = d_splat(0x1.27p-64);
    const vd lb = d_add(result.h, d_fma(err, d_neg(result.h), result.l));
    const vd ub = d_add(result.h, d_fma(err, result.h, result.l));
    *slow = m_or(*slow, m_or(m_not(m_and(valid, normal)), d_ne(lb, ub)));
    return ub;
}

/* binary64 atan, asin and acos from CORE-MATH; their fast paths also need fma. */

static inline vd atan_f64_core(vd x, vm *slow) {
    static const double ch[] = {0x1p+0, -0x1.555555555552bp-2, 0x1.9999999069c2p-3,
                                -0x1.248d2c8444ac6p-3};
    const vd ax = d_abs(x);
    const vm special = m_not(m_and(d_ge(ax, d_splat(0x1p-27)), d_lt(ax, d_splat(0x1.d02967c31cdb5p+53))));
    const vm small = d_lt(ax, d_splat(0x1.b21c475e6362ap-8));
    const vm big = d_lt(d_splat(0x1.2ded8e34a9035p+7), ax);
    const vm mid = m_not(m_or(small, big));
    const vd sign = d_copysign(d_splat(1.0), x);
    vu row = u_sub(u_shr(as_u(ax), 51), u_splat(2030));
    row = as_u(d_select(mid, as_d(row), as_d(u_splat(1))));
    uint64_t rows[W], c0[W], c1[W], c2[W];
    u_store(rows, row);
    for (int lane = 0; lane < W; ++lane) {
        c0[lane] = cogitar_core_math_atan_c[rows[lane]][0];
        c1[lane] = cogitar_core_math_atan_c[rows[lane]][1];
        c2[lane] = cogitar_core_math_atan_c[rows[lane]][2];
    }
    const vu ut = u_shr(u_and(as_u(x), u_splat(~0ull >> 13)), 51 - 16);
    const vu ut2 = u_shr(u_mul32(ut, ut), 16);
    vu i = u_shr(u_sub(u_add(u_shl(u_load(c0), 16), u_mul32(ut, u_load(c1))), u_mul32(ut2, u_load(c2))),
                 16 + 9);
    i = as_u(d_select(u_lt(i, u_splat(129)), as_d(i), as_d(u_splat(0))));
    const vu i2 = u_shl(i, 1);
    const vd ta = d_mul(sign, d_gather(&cogitar_core_math_atan_a[0][0], i2));
    const vd id = d_mul(sign, small_int_to_double(i));
    const vd al_mid = d_add(d_mul(sign, d_gather(&cogitar_core_math_atan_a[0][1], i2)),
                            d_mul(d_splat(0x1.8469898cc517p-55), id));
    const vd h_mid = d_div(d_sub(x, ta), d_add(d_splat(1.0), d_mul(x, ta)));
    const vd ah_mid = d_mul(d_splat(0x1.921fb54442dp-7), id);
    const vd h = d_select(big, d_div(d_splat(-1.0), x), h_mid);
    vd al = d_select(big, d_copysign(d_splat(0x1.1a62633145c07p-54), x), al_mid);
    const vd ah = d_select(big, d_copysign(d_splat(0x1.921fb54442d18p+0), x), ah_mid);
    const vd h2 = d_mul(h, h), h4 = d_mul(h2, h2);
    const vd f = d_add(d_add(d_splat(ch[0]), d_mul(h2, d_splat(ch[1]))),
                       d_mul(h4, d_add(d_splat(ch[2]), d_mul(h2, d_splat(ch[3])))));
    al = d_fma(h, f, al);
    const vd e = d_mul(h, d_splat(0x3.fp-52));
    vd ub = d_add(d_add(al, e), ah);
    vd lb = d_add(d_sub(al, e), ah);
    if (m_bits(small) != 0) {
        static const double c[] = {-0x1.5555555555555p-2, 0x1.99999999998c1p-3, -0x1.249249176aecp-3,
                                   0x1.c711fd121ae8p-4};
        const vd x2 = d_mul(x, x), x3 = d_mul(x, x2), x4 = d_mul(x2, x2);
        const vd fs = d_mul(x3, d_add(d_add(d_splat(c[0]), d_mul(x2, d_splat(c[1]))),
                                      d_mul(x4, d_add(d_splat(c[2]), d_mul(x2, d_splat(c[3]))))));
        ub = d_select(small, d_add(d_add(fs, d_mul(fs, d_splat(0x1.6p-50))), x), ub);
        lb = d_select(small, d_add(d_sub(fs, d_mul(fs, d_splat(0x1.6p-51))), x), lb);
    }
    *slow = m_or(special, d_ne(ub, lb));
    return ub;
}

// Shared tail of asin and acos: x (cc[j][0] + cc[j][1] + t P(t)) plus an offset, with its bound.
static inline vd asin_finish(vd t, vd z, vd zl, vd jd, vd f0h, vd f0l, vd eps, vm special, vm *slow) {
    const vu row = u_shl(u_and(integer_bits(jd), u_splat(63)), 3);
    const vu safe_row = as_u(d_select(u_lt(row, u_splat(33 * 8)), as_d(row), as_d(u_splat(0))));
    vd c[8];
    for (int k = 0; k < 8; ++k) c[k] = d_gather(&cogitar_core_math_asin_cc[0][k], safe_row);
    const vd t2 = d_mul(t, t);
    const vd d = d_mul(t, d_add(d_add(c[2], d_mul(t, c[3])),
                                d_mul(t2, d_add(d_add(c[4], d_mul(t, c[5])),
                                                d_mul(t2, d_add(c[6], d_mul(t, c[7])))))));
    vd fl;
    const vd fh = mul_dd(z, zl, c[0], d_add(c[1], d), &fl);
    vd sl;
    const vd sh = fast_sum(f0h, f0l, fh, fl, &sl);
    const vd lb = d_add(sh, d_sub(sl, eps)), ub = d_add(sh, d_add(sl, eps));
    *slow = m_or(special, d_ne(lb, ub));
    return lb;
}

static inline vd asin_f64_core(vd x, vm *slow) {
    const vd ax = d_abs(x);
    const vm special = m_not(m_and(d_ge(ax, d_splat(0x1.7137449123ef6p-26)), d_lt(ax, d_splat(1.0))));
    const vm big = d_lt(d_splat(0.5), ax);
    const vm negative = d_lt(x, d_splat(0.0));
    // |x| > 0.5 halves the angle around 1; smaller |x| expands around x^2.
    const vd tb = d_sub(d_splat(2.0), d_mul(d_splat(2.0), ax));
    const vd jb = d_roundeven(d_mul(tb, d_splat(0x1p5)));
    const vd zb = d_copysign(d_sqrt(tb), d_neg(x));
    const vd zlb = d_mul(d_fma(zb, zb, d_neg(tb)), d_mul(d_div(d_splat(-0.5), tb), zb));
    const vd tb2 = d_sub(d_mul(d_splat(0.25), tb), d_mul(jb, d_splat(0x1p-7)));
    const vd epsb = d_mul(d_abs(d_mul(zb, tb2)), d_splat(0x1.99p-52));
    const vd ts = d_mul(x, x);
    const vd js = d_roundeven(d_mul(ts, d_splat(0x1p7)));
    const vd ts2 = d_fma(x, x, d_mul(d_splat(-0x1p-7), js));
    const vd epss = d_mul(d_abs(d_mul(x, ts2)), d_splat(0x1.77p-52));
    const vd f0h = d_select(big, select_constant(negative, -0x1.921fb54442d18p+0, 0x1.921fb54442d18p+0),
                            d_splat(0.0));
    const vd f0l = d_select(big, select_constant(negative, -0x1.1a62633145c07p-54, 0x1.1a62633145c07p-54),
                            d_splat(0.0));
    return asin_finish(d_select(big, tb2, ts2), d_select(big, zb, x), d_select(big, zlb, d_splat(0.0)),
                       d_select(big, jb, js), f0h, f0l, d_select(big, epsb, epss), special, slow);
}

static inline vd acos_f64_core(vd x, vm *slow) {
    const vd ax = d_abs(x);
    // At or below 2^-15 the scalar function has its own short path.
    const vm special = m_not(m_and(d_lt(d_splat(0x1p-15), ax), d_lt(ax, d_splat(1.0))));
    const vm big = d_lt(d_splat(0.5), ax);
    const vm negative = d_lt(x, d_splat(0.0));
    const vd tb = d_sub(d_splat(2.0), d_mul(d_splat(2.0), ax));
    const vd jb = d_roundeven(d_mul(tb, d_splat(0x1p5)));
    const vd zb = d_copysign(d_sqrt(tb), x);
    const vd zlb = d_mul(d_fma(zb, zb, d_neg(tb)), d_mul(d_div(d_splat(-0.5), tb), zb));
    const vd tb2 = d_sub(d_mul(d_splat(0.25), tb), d_mul(jb, d_splat(0x1p-7)));
    const vd epsb = d_add(d_mul(d_abs(d_mul(zb, tb2)), d_splat(0x1.8cp-52)), d_splat(0x1p-105));
    const vd ts = d_mul(x, x);
    const vd js = d_roundeven(d_mul(ts, d_splat(0x1p7)));
    const vd ts2 = d_fma(x, x, d_mul(d_splat(-0x1p-7), js));
    const vd zs = d_neg(x);
    const vd epss = d_mul(d_mul(zs, ts2), d_splat(0x1.81p-52));
    const vd f0h = d_select(big, select_constant(negative, 0x1.921fb54442d18p+1, 0.0),
                            d_splat(0x1.921fb54442d18p+0));
    const vd f0l = d_select(big, select_constant(negative, 0x1.1a62633145c07p-53, 0.0),
                            d_splat(0x1.1a62633145c07p-54));
    return asin_finish(d_select(big, tb2, ts2), d_select(big, zb, zs), d_select(big, zlb, d_splat(0.0)),
                       d_select(big, jb, js), f0h, f0l, d_select(big, epsb, epss), special, slow);
}

#endif

/* Drivers. A block reads all of its input before writing, so in-place calls are safe.
   Keeping slow-lane and tail fallbacks out of line turns every hot vector loop into a
   leaf function so constants remain in vector registers without spilling across iterations. */

typedef vd CoreFn(vd x, vm *slow);
typedef vd Core2Fn(vd a, vd b, vu a_bits, vu b_bits, vm *slow);

static inline void f32_block_mixed(const float *in, float *out, unsigned live, CoreFn *core,
                                   float (*scalar)(float)) {
    vm slow_lo, slow_hi;
    const vd lo = core(d_load_f32(in), &slow_lo);
    const vd hi = core(d_load_f32(in + W), &slow_hi);
    const unsigned slow = (m_bits(slow_lo) | (m_bits(slow_hi) << W)) & live;
    if (HX_EXPECT(slow == 0, 1)) {
        d_store_f32(out, lo);
        d_store_f32(out + W, hi);
        return;
    }
    float result[F32_BLOCK], input[F32_BLOCK];
    memcpy(input, in, sizeof input);
    d_store_f32(result, lo);
    d_store_f32(result + W, hi);
    for (unsigned lane = 0; lane < F32_BLOCK; ++lane) {
        if (slow >> lane & 1u) result[lane] = scalar(input[lane]);
    }
    memcpy(out, result, sizeof result);
}

static inline void f64_block_mixed(const double *in, double *out, unsigned live, CoreFn *core,
                                   double (*scalar)(double)) {
    vm slow_mask;
    const vd value = core(d_load(in), &slow_mask);
    const unsigned slow = m_bits(slow_mask) & live;
    if (HX_EXPECT(slow == 0, 1)) {
        d_store(out, value);
        return;
    }
    double result[W], input[W];
    memcpy(input, in, sizeof input);
    d_store(result, value);
    for (unsigned lane = 0; lane < W; ++lane) {
        if (slow >> lane & 1u) result[lane] = scalar(input[lane]);
    }
    memcpy(out, result, sizeof result);
}

static inline void f32_block2_mixed(const float *a, const float *b, float *out, unsigned live,
                                    Core2Fn *core, float (*scalar)(float, float)) {
    vm slow_lo, slow_hi;
    const vd lo = core(d_load_f32(a), d_load_f32(b), u_load_f32_bits(a), u_load_f32_bits(b), &slow_lo);
    const vd hi = core(d_load_f32(a + W), d_load_f32(b + W), u_load_f32_bits(a + W),
                       u_load_f32_bits(b + W), &slow_hi);
    const unsigned slow = (m_bits(slow_lo) | (m_bits(slow_hi) << W)) & live;
    if (HX_EXPECT(slow == 0, 1)) {
        d_store_f32(out, lo);
        d_store_f32(out + W, hi);
        return;
    }
    float result[F32_BLOCK], first[F32_BLOCK], second[F32_BLOCK];
    memcpy(first, a, sizeof first);
    memcpy(second, b, sizeof second);
    d_store_f32(result, lo);
    d_store_f32(result + W, hi);
    for (unsigned lane = 0; lane < F32_BLOCK; ++lane) {
        if (slow >> lane & 1u) result[lane] = scalar(first[lane], second[lane]);
    }
    memcpy(out, result, sizeof result);
}

static inline void f64_block2_mixed(const double *a, const double *b, double *out, unsigned live,
                                    Core2Fn *core, double (*scalar)(double, double)) {
    vm slow_mask;
    const vd va = d_load(a), vb = d_load(b);
    const vd value = core(va, vb, as_u(va), as_u(vb), &slow_mask);
    const unsigned slow = m_bits(slow_mask) & live;
    if (HX_EXPECT(slow == 0, 1)) {
        d_store(out, value);
        return;
    }
    double result[W], first[W], second[W];
    memcpy(first, a, sizeof first);
    memcpy(second, b, sizeof second);
    d_store(result, value);
    for (unsigned lane = 0; lane < W; ++lane) {
        if (slow >> lane & 1u) result[lane] = scalar(first[lane], second[lane]);
    }
    memcpy(out, result, sizeof result);
}

#if !BATCH_HAS_FMA
static void scalar_run_f64(const double *in, double *out, size_t count, double (*scalar)(double)) {
    for (size_t i = 0; i < count; ++i) out[i] = scalar(in[i]);
}
#endif

#define BATCH_F32(name)                                                                           \
    static HX_NOINLINE BATCH_TARGET void BATCH_NAME(name##_f32_slow)(const float *in, float *out, \
                                                                     size_t count) {              \
        const unsigned all = (1u << F32_BLOCK) - 1u;                                              \
        size_t i = 0;                                                                             \
        for (; i + F32_BLOCK <= count; i += F32_BLOCK) {                                          \
            f32_block_mixed(in + i, out + i, all, name##_f32_core, cogitar_scalar_##name##_f32);  \
        }                                                                                         \
        const size_t rest = count - i;                                                            \
        if (rest == 0) return;                                                                    \
        float pad_in[F32_BLOCK], pad_out[F32_BLOCK];                                              \
        for (size_t lane = 0; lane < F32_BLOCK; ++lane) pad_in[lane] = (float)PAD_VALUE;          \
        memcpy(pad_in, in + i, rest * sizeof(float));                                             \
        f32_block_mixed(pad_in, pad_out, (1u << rest) - 1u, name##_f32_core,                      \
                        cogitar_scalar_##name##_f32);                                             \
        memcpy(out + i, pad_out, rest * sizeof(float));                                           \
    }                                                                                             \
    BATCH_TARGET void BATCH_NAME(name##_f32)(const float *in, float *out, size_t count) {         \
        size_t i = 0;                                                                             \
        for (; i + F32_BLOCK <= count; i += F32_BLOCK) {                                          \
            vm slow_lo, slow_hi;                                                                  \
            const vd lo = name##_f32_core(d_load_f32(in + i), &slow_lo);                          \
            const vd hi = name##_f32_core(d_load_f32(in + i + W), &slow_hi);                      \
            if (HX_EXPECT(m_bits(m_or(slow_lo, slow_hi)) != 0, 0)) {                              \
                BATCH_NAME(name##_f32_slow)(in + i, out + i, count - i);                          \
                return;                                                                           \
            }                                                                                     \
            d_store_f32(out + i, lo);                                                             \
            d_store_f32(out + i + W, hi);                                                         \
        }                                                                                         \
        if (HX_EXPECT(i < count, 0)) {                                                            \
            BATCH_NAME(name##_f32_slow)(in + i, out + i, count - i);                              \
        }                                                                                         \
    }

#define BATCH2_F32(name)                                                                           \
    static HX_NOINLINE BATCH_TARGET void BATCH_NAME(name##_f32_slow)(const float *a,               \
                                                                     const float *b, float *out,   \
                                                                     size_t count) {               \
        const unsigned all = (1u << F32_BLOCK) - 1u;                                               \
        size_t i = 0;                                                                              \
        for (; i + F32_BLOCK <= count; i += F32_BLOCK) {                                           \
            f32_block2_mixed(a + i, b + i, out + i, all, name##_f32_core,                          \
                             cogitar_scalar_##name##_f32);                                         \
        }                                                                                          \
        const size_t rest = count - i;                                                             \
        if (rest == 0) return;                                                                     \
        float pad_a[F32_BLOCK], pad_b[F32_BLOCK], pad_out[F32_BLOCK];                              \
        for (size_t lane = 0; lane < F32_BLOCK; ++lane) pad_a[lane] = pad_b[lane] = (float)PAD_VALUE; \
        memcpy(pad_a, a + i, rest * sizeof(float));                                                \
        memcpy(pad_b, b + i, rest * sizeof(float));                                                \
        f32_block2_mixed(pad_a, pad_b, pad_out, (1u << rest) - 1u, name##_f32_core,                \
                         cogitar_scalar_##name##_f32);                                             \
        memcpy(out + i, pad_out, rest * sizeof(float));                                            \
    }                                                                                              \
    BATCH_TARGET void BATCH_NAME(name##_f32)(const float *a, const float *b, float *out,           \
                                             size_t count) {                                       \
        size_t i = 0;                                                                              \
        for (; i + F32_BLOCK <= count; i += F32_BLOCK) {                                           \
            vm slow_lo, slow_hi;                                                                   \
            const vd lo = name##_f32_core(d_load_f32(a + i), d_load_f32(b + i),                    \
                                          u_load_f32_bits(a + i), u_load_f32_bits(b + i),          \
                                          &slow_lo);                                               \
            const vd hi = name##_f32_core(d_load_f32(a + i + W), d_load_f32(b + i + W),            \
                                          u_load_f32_bits(a + i + W), u_load_f32_bits(b + i + W),  \
                                          &slow_hi);                                               \
            if (HX_EXPECT(m_bits(m_or(slow_lo, slow_hi)) != 0, 0)) {                               \
                BATCH_NAME(name##_f32_slow)(a + i, b + i, out + i, count - i);                     \
                return;                                                                            \
            }                                                                                      \
            d_store_f32(out + i, lo);                                                              \
            d_store_f32(out + i + W, hi);                                                          \
        }                                                                                          \
        if (HX_EXPECT(i < count, 0)) {                                                             \
            BATCH_NAME(name##_f32_slow)(a + i, b + i, out + i, count - i);                         \
        }                                                                                          \
    }

#define BATCH_F64(name)                                                                             \
    static HX_NOINLINE BATCH_TARGET void BATCH_NAME(name##_f64_slow)(const double *in, double *out, \
                                                                     size_t count) {                \
        const unsigned all = (1u << W) - 1u;                                                        \
        size_t i = 0;                                                                               \
        for (; i + W <= count; i += W) {                                                            \
            f64_block_mixed(in + i, out + i, all, name##_f64_core, cogitar_scalar_##name##_f64);    \
        }                                                                                           \
        const size_t rest = count - i;                                                              \
        if (rest == 0) return;                                                                      \
        double pad_in[W], pad_out[W];                                                               \
        for (size_t lane = 0; lane < W; ++lane) pad_in[lane] = PAD_VALUE;                           \
        memcpy(pad_in, in + i, rest * sizeof(double));                                              \
        f64_block_mixed(pad_in, pad_out, (1u << rest) - 1u, name##_f64_core,                        \
                        cogitar_scalar_##name##_f64);                                               \
        memcpy(out + i, pad_out, rest * sizeof(double));                                            \
    }                                                                                               \
    BATCH_TARGET void BATCH_NAME(name##_f64)(const double *in, double *out, size_t count) {         \
        size_t i = 0;                                                                               \
        for (; i + W <= count; i += W) {                                                            \
            vm slow_mask;                                                                           \
            const vd value = name##_f64_core(d_load(in + i), &slow_mask);                           \
            if (HX_EXPECT(m_bits(slow_mask) != 0, 0)) {                                             \
                BATCH_NAME(name##_f64_slow)(in + i, out + i, count - i);                            \
                return;                                                                             \
            }                                                                                       \
            d_store(out + i, value);                                                                \
        }                                                                                           \
        if (HX_EXPECT(i < count, 0)) {                                                              \
            BATCH_NAME(name##_f64_slow)(in + i, out + i, count - i);                                \
        }                                                                                           \
    }

#define BATCH2_F64(name)                                                                           \
    static HX_NOINLINE BATCH_TARGET void BATCH_NAME(name##_f64_slow)(const double *a,              \
                                                                     const double *b, double *out, \
                                                                     size_t count) {               \
        const unsigned all = (1u << W) - 1u;                                                       \
        size_t i = 0;                                                                              \
        for (; i + W <= count; i += W) {                                                           \
            f64_block2_mixed(a + i, b + i, out + i, all, name##_f64_core,                          \
                             cogitar_scalar_##name##_f64);                                         \
        }                                                                                          \
        const size_t rest = count - i;                                                             \
        if (rest == 0) return;                                                                     \
        double pad_a[W], pad_b[W], pad_out[W];                                                     \
        for (size_t lane = 0; lane < W; ++lane) pad_a[lane] = pad_b[lane] = PAD_VALUE;             \
        memcpy(pad_a, a + i, rest * sizeof(double));                                               \
        memcpy(pad_b, b + i, rest * sizeof(double));                                               \
        f64_block2_mixed(pad_a, pad_b, pad_out, (1u << rest) - 1u, name##_f64_core,                \
                         cogitar_scalar_##name##_f64);                                             \
        memcpy(out + i, pad_out, rest * sizeof(double));                                           \
    }                                                                                              \
    BATCH_TARGET void BATCH_NAME(name##_f64)(const double *a, const double *b, double *out,        \
                                             size_t count) {                                       \
        size_t i = 0;                                                                              \
        for (; i + W <= count; i += W) {                                                           \
            vm slow_mask;                                                                          \
            const vd va = d_load(a + i), vb = d_load(b + i);                                       \
            const vd value = name##_f64_core(va, vb, as_u(va), as_u(vb), &slow_mask);              \
            if (HX_EXPECT(m_bits(slow_mask) != 0, 0)) {                                            \
                BATCH_NAME(name##_f64_slow)(a + i, b + i, out + i, count - i);                     \
                return;                                                                            \
            }                                                                                      \
            d_store(out + i, value);                                                               \
        }                                                                                          \
        if (HX_EXPECT(i < count, 0)) {                                                             \
            BATCH_NAME(name##_f64_slow)(a + i, b + i, out + i, count - i);                         \
        }                                                                                          \
    }

// Binary64 pairs without an applicable SIMD kernel use the scalar function.
#define BATCH2_F64_SCALAR(name)                                                              \
    BATCH_TARGET void BATCH_NAME(name##_f64)(const double *a, const double *b, double *out,  \
                                             size_t count) {                                 \
        for (size_t i = 0; i < count; ++i) out[i] = cogitar_scalar_##name##_f64(a[i], b[i]);  \
    }

// Without FMA the fast path cannot match the scalar fma bit for bit, so every lane is scalar.
#define BATCH_F64_SCALAR(name)                                                             \
    BATCH_TARGET void BATCH_NAME(name##_f64)(const double *in, double *out, size_t count) { \
        scalar_run_f64(in, out, count, cogitar_scalar_##name##_f64);                        \
    }

BATCH_F32(sin)
BATCH_F32(cos)
BATCH_F32(tan)
BATCH_F32(exp)
BATCH_F32(log)
BATCH_F32(asin)
BATCH_F32(acos)
BATCH_F32(atan)
BATCH2_F32(atan2)
BATCH2_F32(pow)
BATCH_F64(exp)
BATCH_F64(log)
#if BATCH_HAS_FMA
BATCH2_F64(pow)
BATCH2_F64(atan2)
BATCH_F64(sin)
BATCH_F64(cos)
BATCH_F64(tan)
BATCH_F64(asin)
BATCH_F64(acos)
BATCH_F64(atan)
#else
BATCH2_F64_SCALAR(pow)
BATCH2_F64_SCALAR(atan2)
BATCH_F64_SCALAR(sin)
BATCH_F64_SCALAR(cos)
BATCH_F64_SCALAR(tan)
BATCH_F64_SCALAR(asin)
BATCH_F64_SCALAR(acos)
BATCH_F64_SCALAR(atan)
#endif

#include "cull_body.h"
