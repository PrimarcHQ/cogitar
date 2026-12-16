#include "cogitar/base/compiler.h"

#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define W 2
#define BATCH_TARGET
#define BATCH_NAME(name) cogitar_batch_neon_##name
typedef float64x2_t vd;
typedef uint64x2_t vu;
typedef uint64x2_t vm;

#define u_shl(v, n) vshlq_n_u64((v), (n))
#define u_shr(v, n) vshrq_n_u64((v), (n))
static inline vd d_splat(double x) { return vdupq_n_f64(x); }
static inline vu u_splat(uint64_t x) { return vdupq_n_u64(x); }
static inline vd d_load(const double *p) { return vld1q_f64(p); }
static inline void d_store(double *p, vd v) { vst1q_f64(p, v); }
static inline vd d_load_f32(const float *p) { return vcvt_f64_f32(vld1_f32(p)); }
static inline void d_store_f32(float *p, vd v) { vst1_f32(p, vcvt_f32_f64(v)); }
static inline vd d_round_f32(vd v) { return vcvt_f64_f32(vcvt_f32_f64(v)); }
static inline vd d_add(vd a, vd b) { return vaddq_f64(a, b); }
static inline vd d_sub(vd a, vd b) { return vsubq_f64(a, b); }
static inline vd d_mul(vd a, vd b) { return vmulq_f64(a, b); }
static inline vd d_div(vd a, vd b) { return vdivq_f64(a, b); }
static inline vd d_sqrt(vd v) { return vsqrtq_f64(v); }
// memcpy sidesteps the differing uint64_t spellings of NEON headers across platforms.
static inline vu u_load(const uint64_t *p) {
    vu v;
    memcpy(&v, p, sizeof v);
    return v;
}
static inline void u_store(uint64_t *p, vu v) { memcpy(p, &v, sizeof v); }
static inline vu u_load_f32_bits(const float *p) {
    uint32_t bits[2];
    memcpy(bits, p, sizeof bits);
    return vmovl_u32(vld1_u32(bits));
}
static inline vu u_mul32(vu a, vu b) { return vmull_u32(vmovn_u64(a), vmovn_u64(b)); }
static inline vd d_roundeven(vd v) { return vrndnq_f64(v); }
static inline vd d_floor(vd v) { return vrndmq_f64(v); }
static inline vd d_abs(vd v) { return vabsq_f64(v); }
static inline vd d_neg(vd v) { return vnegq_f64(v); }
static inline vu as_u(vd v) { return vreinterpretq_u64_f64(v); }
static inline vd as_d(vu v) { return vreinterpretq_f64_u64(v); }
static inline vu u_add(vu a, vu b) { return vaddq_u64(a, b); }
static inline vu u_sub(vu a, vu b) { return vsubq_u64(a, b); }
static inline vu u_and(vu a, vu b) { return vandq_u64(a, b); }
static inline vu u_or(vu a, vu b) { return vorrq_u64(a, b); }
static inline vu u_xor(vu a, vu b) { return veorq_u64(a, b); }
static inline vd d_gather(const double *base, vu index) {
    return vcombine_f64(vld1_f64(base + vgetq_lane_u64(index, 0)),
                        vld1_f64(base + vgetq_lane_u64(index, 1)));
}
static inline vu d_gather_u(const uint64_t *base, vu index) {
    const vu low = vdupq_n_u64(base[vgetq_lane_u64(index, 0)]);
    return vsetq_lane_u64(base[vgetq_lane_u64(index, 1)], low, 1);
}
static inline void d_load_pair(const double *base, vu offset, vd *c0, vd *c1) {
    const float64x2_t r0 = vld1q_f64(base + vgetq_lane_u64(offset, 0));
    const float64x2_t r1 = vld1q_f64(base + vgetq_lane_u64(offset, 1));
    *c0 = vuzp1q_f64(r0, r1);
    *c1 = vuzp2q_f64(r0, r1);
}
static inline void d_load_quad(const double *base, vu offset, vd out[4]) {
    d_load_pair(base, offset, &out[0], &out[1]);
    d_load_pair(base + 2, offset, &out[2], &out[3]);
}
static inline vm d_ge(vd a, vd b) { return vcgeq_f64(a, b); }
static inline vm d_le(vd a, vd b) { return vcleq_f64(a, b); }
static inline vm d_lt(vd a, vd b) { return vcltq_f64(a, b); }
static inline vm d_eq(vd a, vd b) { return vceqq_f64(a, b); }
static inline vm m_not(vm a) { return veorq_u64(a, vdupq_n_u64(~(uint64_t)0)); }
static inline vm d_ne(vd a, vd b) { return m_not(vceqq_f64(a, b)); }
static inline vm u_eq(vu a, vu b) { return vceqq_u64(a, b); }
static inline vm u_lt(vu a, vu b) { return vcltq_u64(a, b); }
static inline vm m_or(vm a, vm b) { return vorrq_u64(a, b); }
static inline vm m_and(vm a, vm b) { return vandq_u64(a, b); }
static inline unsigned m_bits(vm m) {
    return (unsigned)((vgetq_lane_u64(m, 0) & 1u) | ((vgetq_lane_u64(m, 1) & 1u) << 1));
}
static inline vd d_select(vm m, vd if_set, vd if_clear) { return vbslq_f64(m, if_set, if_clear); }

#include "batch_body.h"
