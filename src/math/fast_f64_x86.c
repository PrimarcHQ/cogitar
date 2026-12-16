#include <immintrin.h>
#include <stdint.h>
#include <string.h>

// Each definition is emitted only into its matching per-ISA object.
#if HX_TARGET_LEVEL == 2
#define HX_FAST_WIDTH 2
#define HX_FAST_PREFIX cogitar_fast64_v2_
#define HX_X86(name) _mm_##name
typedef __m128d ff;
typedef __m128i fu;
typedef __m128d fm;
#elif HX_TARGET_LEVEL == 3
#define HX_FAST_WIDTH 4
#define HX_FAST_PREFIX cogitar_fast64_v3_
#define HX_X86(name) _mm256_##name
typedef __m256d ff;
typedef __m256i fu;
typedef __m256d fm;
#elif HX_TARGET_LEVEL == 4
#define HX_FAST_WIDTH 8
#define HX_FAST_PREFIX cogitar_fast64_v4_
#define HX_X86(name) _mm512_##name
typedef __m512d ff;
typedef __m512i fu;
typedef __mmask8 fm;
#else
#error "Unexpected fast f64 x86 target level."
#endif

#if HX_TARGET_LEVEL == 2
static inline fu f_bits(ff x) { return _mm_castpd_si128(x); }
static inline ff f_from_bits(fu x) { return _mm_castsi128_pd(x); }
static inline fm f_le(ff a, ff b) { return _mm_cmple_pd(a, b); }
static inline fm f_lt(ff a, ff b) { return _mm_cmplt_pd(a, b); }
static inline fm f_eq(ff a, ff b) { return _mm_cmpeq_pd(a, b); }
#elif HX_TARGET_LEVEL == 3
static inline fu f_bits(ff x) { return _mm256_castpd_si256(x); }
static inline ff f_from_bits(fu x) { return _mm256_castsi256_pd(x); }
static inline fm f_le(ff a, ff b) { return _mm256_cmp_pd(a, b, _CMP_LE_OQ); }
static inline fm f_lt(ff a, ff b) { return _mm256_cmp_pd(a, b, _CMP_LT_OQ); }
static inline fm f_eq(ff a, ff b) { return _mm256_cmp_pd(a, b, _CMP_EQ_OQ); }
#else
static inline fu f_bits(ff x) { return _mm512_castpd_si512(x); }
static inline ff f_from_bits(fu x) { return _mm512_castsi512_pd(x); }
static inline fm f_le(ff a, ff b) { return _mm512_cmp_pd_mask(a, b, _CMP_LE_OQ); }
static inline fm f_lt(ff a, ff b) { return _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ); }
static inline fm f_eq(ff a, ff b) { return _mm512_cmp_pd_mask(a, b, _CMP_EQ_OQ); }
#endif

#if HX_TARGET_LEVEL == 4
static inline fm m_and(fm a, fm b) { return (fm)(a & b); }
static inline int m_all(fm m) { return m == 0xffu; }
static inline fm u_eq(fu a, fu b) { return _mm512_cmpeq_epi64_mask(a, b); }
static inline ff f_select(fm m, ff yes, ff no) { return _mm512_mask_blend_pd(m, no, yes); }
static inline fu u_and(fu a, fu b) { return _mm512_and_si512(a, b); }
static inline fu u_xor(fu a, fu b) { return _mm512_xor_si512(a, b); }
#else
static inline fm m_and(fm a, fm b) { return HX_X86(and_pd)(a, b); }
static inline int m_all(fm m) { return HX_X86(movemask_pd)(m) == (1 << HX_FAST_WIDTH) - 1; }
static inline fm u_eq(fu a, fu b) { return f_from_bits(HX_X86(cmpeq_epi64)(a, b)); }
static inline ff f_select(fm m, ff yes, ff no) { return HX_X86(blendv_pd)(no, yes, m); }
static inline fu u_and(fu a, fu b) {
    return f_bits(HX_X86(and_pd)(f_from_bits(a), f_from_bits(b)));
}
static inline fu u_xor(fu a, fu b) {
    return f_bits(HX_X86(xor_pd)(f_from_bits(a), f_from_bits(b)));
}
#endif

static inline ff f_splat(double x) { return HX_X86(set1_pd)(x); }
static inline fu u_splat(uint64_t x) {
    int64_t bits;
    memcpy(&bits, &x, sizeof bits);
#if HX_TARGET_LEVEL == 4
    return _mm512_set1_epi64(bits);
#else
    return HX_X86(set1_epi64x)(bits);
#endif
}
static inline ff f_load(const double* p) { return HX_X86(loadu_pd)(p); }
static inline void f_store(double* p, ff x) { HX_X86(storeu_pd)(p, x); }
static inline ff f_add(ff a, ff b) { return HX_X86(add_pd)(a, b); }
static inline ff f_sub(ff a, ff b) { return HX_X86(sub_pd)(a, b); }
static inline ff f_mul(ff a, ff b) { return HX_X86(mul_pd)(a, b); }
static inline ff f_mul_vec(ff a, ff b) { return f_mul(a, b); }
static inline ff f_sqr_vec(ff a) { return f_mul(a, a); }
static inline ff f_div(ff a, ff b) { return HX_X86(div_pd)(a, b); }
static inline ff f_min(ff a, ff b) { return HX_X86(min_pd)(a, b); }
static inline ff f_max(ff a, ff b) { return HX_X86(max_pd)(a, b); }
static inline ff f_madd(ff a, ff b, ff c) { return f_add(f_mul(a, b), c); }
static inline ff f_madd_vec(ff a, ff b, ff c) { return f_add(f_mul(a, b), c); }
static inline ff f_sqrt(ff x) { return HX_X86(sqrt_pd)(x); }
static inline fu u_add(fu a, fu b) { return HX_X86(add_epi64)(a, b); }
static inline fu u_shl52(fu x) { return HX_X86(slli_epi64)(x, 52); }
static inline fu u_shl63(fu x) { return HX_X86(slli_epi64)(x, 63); }
static inline fu u_shr52(fu x) { return HX_X86(srli_epi64)(x, 52); }
static inline fu u_shr1(fu x) { return HX_X86(srli_epi64)(x, 1); }

#include "fast_f64_body.h"
