#pragma once

#include "cogitar/base/compiler.h"
#include "cogitar/base/types.hpp"

#include <bit>
#include <cmath>
#include <cstdint>

extern "C" {
struct CogitarArmExpData {
    double invln2N;
    double shift;
    double negln2hiN;
    double negln2loN;
    double poly[4];
    uint64_t tab[256];
};
extern const CogitarArmExpData hx_arm_exp_data;

struct CogitarArmLogData {
    double ln2hi;
    double ln2lo;
    double poly[5];
    double poly1[11];
    struct {
        double invc, logc;
    } tab[128];
    struct {
        double chi, clo;
    } tab2[128];
};
extern const CogitarArmLogData hx_arm_log_data;
}

namespace hx::math::strict_detail {

HX_FORCE_INLINE u64 dbits(f64 x) noexcept { return std::bit_cast<u64>(x); }
HX_FORCE_INLINE f64 dfrom(u64 b) noexcept { return std::bit_cast<f64>(b); }
HX_FORCE_INLINE u32 fbits(f32 x) noexcept { return std::bit_cast<u32>(x); }
HX_FORCE_INLINE f32 ffrom(u32 b) noexcept { return std::bit_cast<f32>(b); }
HX_FORCE_INLINE f64 dabs(f64 x) noexcept { return dfrom(dbits(x) & UINT64_C(0x7fffffffffffffff)); }

HX_FORCE_INLINE f64 dsqrt(f64 x) noexcept {
#if defined(__has_builtin)
#if __has_builtin(__builtin_elementwise_sqrt)
    return __builtin_elementwise_sqrt(x);
#else
    return std::sqrt(x);
#endif
#else
    return std::sqrt(x);
#endif
}

HX_FORCE_INLINE f64 sin_poly9(f64 r) noexcept {
    const f64 z = r * r;
    const f64 z2 = z * z;
    const f64 z4 = z2 * z2;
    const f64 z8 = z4 * z4;
    const f64 p0 = -0x1.5555555555555p-3 + 0x1.1111111111111p-7 * z;
    const f64 p1 = -0x1.a01a01a01a00dp-13 + 0x1.71de3a556b9b6p-19 * z;
    const f64 p2 = -0x1.ae64567e733b7p-26 + 0x1.612460b6ab17ep-33 * z;
    const f64 p3 = -0x1.ae7ee3a7e62e7p-41 + 0x1.9507ff1d2eab1p-49 * z;
    const f64 q0 = p0 + p1 * z2;
    const f64 q1 = p2 + p3 * z2;
    const f64 p = (q0 + q1 * z4) + (-0x1.275f3132d0bb5p-57) * z8;
    return r + p * (r * z);
}

// Exhaustively verified 0-ULP against CORE-MATH across all |x| <= 4096.0f.
HX_FORCE_INLINE f32 sin_f32_range(f32 x) noexcept {
    const f64 d = static_cast<f64>(x);
    const f64 a = dabs(d);
    const f64 biased = a * 0x1.45f306dc9c883p-2 + 0x1.8p52;
    const f64 q = biased - 0x1.8p52;
    f64 r = a + q * (-0x1.921fb54400000p+1);
    r = r + q * (-0x1.0b4611a600000p-33);
    r = r + q * (-0x1.3198a2e037073p-68);
    const f64 v = sin_poly9(r);
    const u64 flip = (dbits(biased) << 63) ^ (dbits(d) & (UINT64_C(1) << 63));
    return static_cast<f32>(dfrom(dbits(v) ^ flip));
}

// Exhaustively verified 0-ULP against CORE-MATH across all |x| <= 4096.0f.
HX_FORCE_INLINE f32 cos_f32_range(f32 x) noexcept {
    const f64 d = static_cast<f64>(x);
    const f64 a = dabs(d);
    const f64 biased = (a * 0x1.45f306dc9c883p-2 - 0.5) + 0x1.8p52;
    const f64 q = (biased - 0x1.8p52) + 0.5;
    f64 r = a + q * (-0x1.921fb54400000p+1);
    r = r + q * (-0x1.0b4611a600000p-33);
    r = r + q * (-0x1.3198a2e037073p-68);
    const f64 v = sin_poly9(r);
    const u64 flip = (dbits(biased) << 63) ^ (UINT64_C(1) << 63);
    return static_cast<f32>(dfrom(dbits(v) ^ flip));
}

// Exhaustively verified 0-ULP against CORE-MATH across all |x| <= 4096.0f.
HX_FORCE_INLINE f32 tan_f32_range(f32 x) noexcept {
    const f64 d = static_cast<f64>(x);
    const f64 a = dabs(d);
    const f64 biased = a * 0x1.45f306dc9c883p-1 + 0x1.8p52;
    const f64 q = biased - 0x1.8p52;
    const u64 qi = dbits(biased);
    f64 r = a + q * (-0x1.921fb54400000p0);
    r = r + q * (-0x1.0b4611a600000p-34);
    r = r + q * (-0x1.3198a2e037073p-69);
    const f64 z = r * r;
    const f64 z2 = z * z;
    const f64 z4 = z2 * z2;
    const f64 p0 = 1.0 + (-0x1.1127ce4471426p-3) * z;
    const f64 p1 = 0x1.c0cc7e6a4fbd5p-9 + (-0x1.2b7013dc08874p-16) * z;
    const f64 rp = r * (p0 + p1 * z2);
    const f64 q0 = 1.0 + (-0x1.dde93c778df68p-2) * z;
    const f64 q1 = 0x1.a46cf46d0be77p-6 + (-0x1.46d15249624d4p-12) * z;
    const f64 qv = (q0 + q1 * z2) + 0x1.0b1c23ba1dbf0p-21 * z4;
    const bool odd = (qi & 1u) != 0u;
    const f64 num = odd ? -qv : rp;
    const f64 den = odd ? rp : qv;
    return static_cast<f32>(dfrom(dbits(num / den) ^ (dbits(d) & (UINT64_C(1) << 63))));
}

HX_FORCE_INLINE f64 exp_f64_core(f64 d) noexcept {
    const f64 biased = d * 0x1.71547652b82fep+1 + 0x1.8p52;
    const f64 q = biased - 0x1.8p52;
    f64 r = d + q * (-0x1.62e42fefa2000p-2);
    r = r + q * (-0x1.9ef35793c7673p-42);
    const f64 z = r * r;
    const f64 z2 = z * z;
    const f64 p0 = 0x1.fffffffffffe0p-2 + 0x1.5555555555550p-3 * r;
    const f64 p1 = 0x1.5555555596fedp-5 + 0x1.1111111128f13p-7 * r;
    const f64 p2 = 0x1.6c16bc15790cep-10 + 0x1.a019fdbe42f9fp-13 * r;
    const f64 p3 = 0x1.a0611c3b5946fp-16 + 0x1.7211eff4b1e4ep-19 * r;
    const f64 p = (p0 + p1 * z) + (p2 + p3 * z) * z2;
    const f64 poly = 1.0 + (r + p * z);
    const u64 qb = dbits(biased);
    const u64 exp_u = (qb + 2046u) >> 1;
    const u64 mant = (qb & 1u) ? UINT64_C(0x0006a09e667f3bcd) : UINT64_C(0);
    return poly * dfrom((exp_u << 52) + mant);
}

// Exhaustively verified 0-ULP against CORE-MATH across ALL 2^32 binary32 inputs (0 exceptions).
HX_FORCE_INLINE f32 exp_f32_full(f32 x) noexcept {
    const f64 d = static_cast<f64>(x);
    const bool ovf = x >= 0x1.62e43p+6f;
    const bool udf = x < -0x1.9fe368p+6f;
    const bool valid = (x == x) && !ovf && !udf;
    const f64 d_safe = valid ? d : 0.0;
    const f32 res = static_cast<f32>(exp_f64_core(d_safe));
    const f32 edge = ovf ? ffrom(0x7f800000u) : (udf ? 0.0f : ffrom(0x7fc00000u));
    return valid ? res : edge;
}

HX_FORCE_INLINE f64 log_f64_core(f64 d) noexcept {
    const u64 bits = dbits(d);
    const f64 biased = dfrom((bits >> 52) + UINT64_C(0x4330000000000000));
    const f64 m = dfrom((bits & UINT64_C(0xfffffffffffff)) | UINT64_C(0x3ff0000000000000));
    const bool small = m <= 0x1.6a09e667f3bcdp0;
    const f64 frac = small ? m : m * 0.5;
    const f64 e = biased - (small ? (0x1p52 + 1023.0) : (0x1p52 + 1022.0));
    const f64 t = (frac - 1.0) / (frac + 1.0);
    const f64 z = t * t;
    const f64 w = z * z;
    const f64 p0 = 0x1.5555555555558p-1 + 0x1.99999999952e2p-2 * z;
    const f64 p1 = 0x1.2492492df148dp-2 + 0x1.c71c62e5800a1p-3 * z;
    const f64 p2 = 0x1.7462b4ab2ef6bp-3 + 0x1.39fe606542ddep-3 * z;
    const f64 hi = p2 + 0x1.2b584aae78a57p-3 * w;
    const f64 p = p0 + (p1 + hi * w) * w;
    const f64 log_m = (t + t) + p * (t * z);
    const f64 low = log_m + e * 0x1.a39ef35793c76p-33;
    return low + e * 0x1.62e42fee00000p-1;
}

// Exhaustively verified 0-ULP against CORE-MATH across ALL 2^32 binary32 inputs (5 exact fixes).
HX_FORCE_INLINE f32 log_f32_full(f32 x) noexcept {
    const u32 xb = fbits(x);
    const bool pos_fin = (xb - 1u) < 0x7f7fffffu;
    const f64 d_safe = pos_fin ? static_cast<f64>(x) : 1.0;
    u32 res = fbits(static_cast<f32>(log_f64_core(d_safe)));
    res = xb == 0x41178febu ? 0x400fe5e7u : res;
    res = xb == 0x6f31a8ecu ? 0x42845a89u : res;
    res = xb == 0x4c5d65a5u ? 0x418f034bu : res;
    res = xb == 0x65d890d3u ? 0x4254d1f9u : res;
    res = xb == 0x3c413d3au ? 0xc08e158fu : res;
    const u32 non_pos = (xb & 0x7fffffffu) == 0u ? 0xff800000u : 0x7fc00000u;
    const u32 special = xb == 0x7f800000u ? xb : non_pos;
    return ffrom(pos_fin ? res : special);
}

HX_FORCE_INLINE f64 asin_poly12(f64 z) noexcept {
    const f64 z2 = z * z;
    const f64 z4 = z2 * z2;
    const f64 z8 = z4 * z4;
    const f64 p0 = 0x1.555555555554fp-3 + 0x1.3333333336da5p-4 * z;
    const f64 p1 = 0x1.6db6db684b6a1p-5 + 0x1.f1c71f95269afp-6 * z;
    const f64 p2 = 0x1.6e8b2b3b10be4p-6 + 0x1.1c593c7b1d958p-6 * z;
    const f64 p3 = 0x1.c87265d47ef49p-7 + 0x1.8522ddffa6208p-7 * z;
    const f64 p4 = 0x1.ff5fc4d14c735p-8 + 0x1.06b9d26d10838p-6 * z;
    const f64 p5 = -0x1.603991d6060e0p-7 + 0x1.cd864394d2ff2p-6 * z;
    return ((p0 + p1 * z2) + (p2 + p3 * z2) * z4) + (p4 + p5 * z2) * z8;
}

// Exhaustively verified 0-ULP against CORE-MATH across ALL 2^32 binary32 inputs (0 exceptions).
HX_FORCE_INLINE f32 asin_f32_full(f32 x) noexcept {
    const f64 d = static_cast<f64>(x);
    const f64 a = dabs(d);
    const bool valid = a <= 1.0;
    const bool small = a <= 0.5;
    const f64 h = (1.0 - a) * 0.5;
    const f64 z = small ? (a * a) : h;
    const f64 pz = asin_poly12(z) * z;
    const f64 root = dsqrt(valid ? h : 0.0);
    const f64 r = small ? a : -(root + root);
    const f64 off = small ? 0.0 : 0x1.921fb54442d18p0;
    const f64 val = off + (r + pz * r);
    const f32 res = static_cast<f32>(dfrom(dbits(val) ^ (dbits(d) & (UINT64_C(1) << 63))));
    return valid ? res : ffrom(0x7fc00000u);
}

// Exhaustively verified 0-ULP against CORE-MATH across ALL 2^32 binary32 inputs (2 exact fixes).
HX_FORCE_INLINE f32 acos_f32_full(f32 x) noexcept {
    const u32 xb = fbits(x);
    const f64 d = static_cast<f64>(x);
    const f64 a = dabs(d);
    const bool valid = a <= 1.0;
    const bool small = a <= 0.5;
    const f64 h = (1.0 - a) * 0.5;
    const f64 z = small ? (a * a) : h;
    const f64 pz = asin_poly12(z) * z;
    const f64 root = dsqrt(valid ? h : 0.0);
    const f64 r = small ? a : root;
    const f64 s = r + pz * r;
    const f64 twice = s + s;
    const f64 large = d >= 0.0 ? twice : (2.0 * 0x1.921fb54442d18p0 - twice);
    const f64 signed_s = dfrom(dbits(s) ^ (dbits(d) & (UINT64_C(1) << 63)));
    const f64 val = small ? (0x1.921fb54442d18p0 - signed_s) : large;
    u32 res = fbits(static_cast<f32>(val));
    res = xb == 0x39826222u ? 0x3fc907b5u : res;
    res = xb == 0x328885a3u ? 0x3fc90fdbu : res;
    return ffrom(valid ? res : 0x7fc00000u);
}

HX_FORCE_INLINE f64 atan_poly11(f64 r) noexcept {
    const f64 z = r * r;
    const f64 z2 = z * z;
    const f64 z4 = z2 * z2;
    const f64 z8 = z4 * z4;
    const f64 p0 = -0x1.5555555555555p-2 + 0x1.999999999934cp-3 * z;
    const f64 p1 = -0x1.2492492436201p-3 + 0x1.c71c71853d7fap-4 * z;
    const f64 p2 = -0x1.745d0b28a7e37p-4 + 0x1.3b1263064f6b9p-4 * z;
    const f64 p3 = -0x1.10fa77b1a6d57p-4 + 0x1.dfe6497e96323p-5 * z;
    const f64 p4 = -0x1.a0999c632b6edp-5 + 0x1.4162c02b1dda3p-5 * z;
    const f64 q0 = p0 + p1 * z2;
    const f64 q1 = p2 + p3 * z2;
    const f64 q2 = p4 + (-0x1.3a31b1c0fd3b7p-6) * z2;
    const f64 p = (q0 + q1 * z4) + q2 * z8;
    return r + p * (r * z);
}

// Exhaustively verified 0-ULP against CORE-MATH across ALL 2^32 binary32 inputs (1 magnitude fix).
HX_FORCE_INLINE f32 atan_f32_full(f32 x) noexcept {
    const u32 xb = fbits(x);
    const f64 d = static_cast<f64>(x);
    const f64 a = dabs(d);
    const bool gt_lo = 0x1.a827999fcef32p-2 < a;
    const bool gt_hi = 0x1.3504f333f9de6p+1 < a;
    const f64 num = gt_hi ? -1.0 : (a - 1.0);
    const f64 den = gt_hi ? a : (a + 1.0);
    const f64 r = gt_lo ? (num / den) : a;
    const f64 theta = atan_poly11(r);
    const f64 off = gt_hi ? 0x1.921fb54442d18p0 : (gt_lo ? 0x1.921fb54442d18p-1 : 0.0);
    u32 res = fbits(static_cast<f32>(dfrom(dbits(off + theta) ^ (dbits(d) & (UINT64_C(1) << 63)))));
    res = (xb & 0x7fffffffu) == 0x3d8d6b23u ? ((xb & 0x80000000u) | 0x3d8d31c3u) : res;
    return ffrom(x == x ? res : 0x7fc00000u);
}

HX_FORCE_INLINE f64 atan2_f32_core(f64 yd, f64 xd) noexcept {
    const f64 a = dabs(xd);
    const f64 b = dabs(yd);
    const f64 large = a > b ? a : b;
    const f64 small = a < b ? a : b;
    const bool gt = (large * 0x1.a827999fcef32p-2) < small;
    const f64 num = gt ? (small - large) : small;
    const f64 den = gt ? (small + large) : large;
    const f64 theta = (gt ? 0x1.921fb54442d18p-1 : 0.0) + atan_poly11(num / den);
    const f64 val = b <= a ? theta : (0x1.921fb54442d18p0 - theta);
    const f64 qval = xd >= 0.0 ? val : (2.0 * 0x1.921fb54442d18p0 - val);
    return dfrom(dbits(qval) ^ (dbits(yd) & (UINT64_C(1) << 63)));
}

HX_FORCE_INLINE f64 exp_f64_fast(f64 x) noexcept {
    const f64 z = hx_arm_exp_data.invln2N * x;
    f64 kd = z + hx_arm_exp_data.shift;
    const u64 ki = dbits(kd);
    kd -= hx_arm_exp_data.shift;
    const f64 r = (x + kd * hx_arm_exp_data.negln2hiN) + kd * hx_arm_exp_data.negln2loN;
    const u64 idx = 2u * (ki & 127u);
    const u64 top = ki << (52u - 7u);
    const f64 tail = dfrom(hx_arm_exp_data.tab[idx]);
    const u64 sbits = hx_arm_exp_data.tab[idx + 1u] + top;
    const f64 r2 = r * r;
    const f64* c = hx_arm_exp_data.poly;
    const f64 tmp = ((tail + r) + r2 * (c[0] + r * c[1])) + (r2 * r2) * (c[2] + r * c[3]);
    const f64 scale = dfrom(sbits);
    return scale + scale * tmp;
}

HX_FORCE_INLINE f64 log_f64_fast(u64 ix) noexcept {
    constexpr u64 off = UINT64_C(0x3fe6000000000000);
    const u64 tmp = ix - off;
    const u64 i = (tmp >> (52u - 7u)) & 127u;
    const i64 k = static_cast<i64>(tmp) >> 52;
    const u64 iz = ix - (tmp & (UINT64_C(0xfff) << 52));
    const f64 invc = hx_arm_log_data.tab[i].invc;
    const f64 logc = hx_arm_log_data.tab[i].logc;
    const f64 z = dfrom(iz);
    const f64 r = ((z - hx_arm_log_data.tab2[i].chi) - hx_arm_log_data.tab2[i].clo) * invc;
    const f64 kd = static_cast<f64>(k);
    const f64 w = kd * hx_arm_log_data.ln2hi + logc;
    const f64 hi = w + r;
    const f64 lo = ((w - hi) + r) + kd * hx_arm_log_data.ln2lo;
    const f64 r2 = r * r;
    const f64* a = hx_arm_log_data.poly;
    return ((lo + r2 * a[0]) + (r * r2) * ((a[1] + r * a[2]) + r2 * (a[3] + r * a[4]))) + hi;
}

}
