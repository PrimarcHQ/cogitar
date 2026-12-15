#include <arm_neon.h>
#include <stdint.h>

#define HX_FAST_WIDTH 2
#define HX_FAST_PREFIX cogitar_fast64_neon_
typedef float64x2_t ff;
typedef uint64x2_t fu;
typedef uint64x2_t fm;

static inline ff f_splat(double x) { return vdupq_n_f64(x); }
static inline fu u_splat(uint64_t x) { return vdupq_n_u64(x); }
static inline ff f_load(const double* p) { return vld1q_f64(p); }
static inline void f_store(double* p, ff x) { vst1q_f64(p, x); }
static inline ff f_add(ff a, ff b) { return vaddq_f64(a, b); }
static inline ff f_sub(ff a, ff b) { return vsubq_f64(a, b); }
static inline ff f_mul(ff a, ff b) { return vmulq_f64(a, b); }
static inline ff f_mul_vec(ff a, ff b) { return vmulq_f64(a, b); }
static inline ff f_sqr_vec(ff a) { return vmulq_f64(a, a); }
static inline ff f_div(ff a, ff b) { return vdivq_f64(a, b); }
static inline ff f_min(ff a, ff b) { return vminq_f64(a, b); }
static inline ff f_max(ff a, ff b) { return vmaxq_f64(a, b); }
static inline ff f_madd(ff a, ff b, ff c) { return f_add(f_mul(a, b), c); }
static inline ff f_madd_vec(ff a, ff b, ff c) { return f_add(f_mul(a, b), c); }
static inline ff f_sqrt(ff x) { return vsqrtq_f64(x); }
static inline fm f_le(ff a, ff b) { return vcleq_f64(a, b); }
static inline fm f_lt(ff a, ff b) { return vcltq_f64(a, b); }
static inline fm f_eq(ff a, ff b) { return vceqq_f64(a, b); }
static inline fm m_and(fm a, fm b) { return vandq_u64(a, b); }
static inline int m_all(fm m) { return vgetq_lane_u64(vandq_u64(m, vextq_u64(m, m, 1)), 0) != 0; }
static inline fm u_eq(fu a, fu b) { return vceqq_u64(a, b); }
static inline ff f_select(fm m, ff yes, ff no) { return vbslq_f64(m, yes, no); }
static inline fu u_and(fu a, fu b) { return vandq_u64(a, b); }
static inline fu u_xor(fu a, fu b) { return veorq_u64(a, b); }
static inline fu u_add(fu a, fu b) { return vaddq_u64(a, b); }
static inline fu u_shl52(fu value) { return vshlq_n_u64(value, 52); }
static inline fu u_shl63(fu value) { return vshlq_n_u64(value, 63); }
static inline fu u_shr52(fu value) { return vshrq_n_u64(value, 52); }
static inline fu u_shr1(fu value) { return vshrq_n_u64(value, 1); }
static inline fu f_bits(ff x) { return vreinterpretq_u64_f64(x); }
static inline ff f_from_bits(fu x) { return vreinterpretq_f64_u64(x); }

#include "fast_f64_body.h"
