#include <arm_neon.h>
#include <stdint.h>

#define HX_FAST_WIDTH 4
#define HX_FAST_PREFIX cogitar_fast_neon_
typedef float32x4_t ff;
typedef uint32x4_t fu;
typedef uint32x4_t fm;

static inline ff f_splat(float x) { return vdupq_n_f32(x); }
static inline fu u_splat(uint32_t x) { return vdupq_n_u32(x); }
static inline ff f_load(const float* p) { return vld1q_f32(p); }
static inline void f_store(float* p, ff x) { vst1q_f32(p, x); }
static inline ff f_add(ff a, ff b) { return vaddq_f32(a, b); }
static inline ff f_sub(ff a, ff b) { return vsubq_f32(a, b); }
static inline ff f_mul(ff a, ff b) { return vmulq_f32(a, b); }
static inline ff f_mul_vec(ff a, ff b) { return vmulq_f32(a, b); }
static inline ff f_sqr_vec(ff a) { return vmulq_f32(a, a); }
static inline ff f_div(ff a, ff b) { return vdivq_f32(a, b); }
static inline ff f_rcp_approx(ff b) { return vdivq_f32(vdupq_n_f32(1.0f), b); }
static inline ff f_div_approx(ff a, ff b) { return vdivq_f32(a, b); }
static inline ff f_min(ff a, ff b) { return vminq_f32(a, b); }
static inline ff f_max(ff a, ff b) { return vmaxq_f32(a, b); }
static inline ff f_select_sign(ff sign_src, ff if_neg, ff if_pos) {
    return vbslq_f32(vcltq_f32(sign_src, vdupq_n_f32(0.0f)), if_neg, if_pos);
}
static inline ff f_madd(ff a, ff b, ff c) { return vfmaq_f32(c, a, b); }
static inline ff f_madd_vec(ff a, ff b, ff c) { return vfmaq_f32(c, a, b); }
static inline ff f_sqrt(ff x) { return vsqrtq_f32(x); }
static inline ff f_round(ff x) { return vrndnq_f32(x); }
static inline fm f_le(ff a, ff b) { return vcleq_f32(a, b); }
static inline fm f_lt(ff a, ff b) { return vcltq_f32(a, b); }
static inline fm m_and(fm a, fm b) { return vandq_u32(a, b); }
static inline int m_all(fm m) { return vminvq_u32(m) == UINT32_MAX; }
static inline fm u_eq(fu a, fu b) { return vceqq_u32(a, b); }
static inline ff f_select(fm m, ff yes, ff no) { return vbslq_f32(m, yes, no); }
static inline fu u_and(fu a, fu b) { return vandq_u32(a, b); }
static inline fu u_xor(fu a, fu b) { return veorq_u32(a, b); }
static inline fu u_add(fu a, fu b) { return vaddq_u32(a, b); }
static inline fu u_sub(fu a, fu b) { return vsubq_u32(a, b); }
static inline fu u_shl23(fu value) { return vshlq_n_u32(value, 23); }
static inline fu u_shr23(fu value) { return vshrq_n_u32(value, 23); }
static inline fu u_shl31(fu value) { return vshlq_n_u32(value, 31); }
static inline fm f_is_pos_normal(ff x) {
    return vcltq_u32(vsubq_u32(f_bits(x), u_splat(0x00800000u)), u_splat(0x7f000000u));
}
static inline fm f_is_pos_atan2_fast(ff x) { return f_is_pos_normal(x); }
static inline fu u_from_integral(ff x) { return vreinterpretq_u32_s32(vcvtq_s32_f32(x)); }
static inline ff f_from_integer(fu x) { return vcvtq_f32_s32(vreinterpretq_s32_u32(x)); }
static inline fu f_bits(ff x) { return vreinterpretq_u32_f32(x); }
static inline ff f_from_bits(fu x) { return vreinterpretq_f32_u32(x); }

#include "fast_f32_entry.h"
