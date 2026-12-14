#include <immintrin.h>
#include <stdint.h>
#include <string.h>

// Each definition is emitted only into its matching per-ISA object.
#if HX_TARGET_LEVEL == 2
#define HX_FAST_WIDTH 4
#define HX_FAST_PREFIX cogitar_fast_v2_
#define HX_X86(name) _mm_##name
typedef __m128 ff;
typedef __m128i fu;
typedef __m128 fm;
#elif HX_TARGET_LEVEL == 3
#define HX_FAST_WIDTH 8
#define HX_FAST_PREFIX cogitar_fast_v3_
#define HX_X86(name) _mm256_##name
typedef __m256 ff;
typedef __m256i fu;
typedef __m256 fm;
#elif HX_TARGET_LEVEL == 4
#define HX_FAST_WIDTH 16
#define HX_FAST_PREFIX cogitar_fast_v4_
#define HX_X86(name) _mm512_##name
typedef __m512 ff;
typedef __m512i fu;
typedef __mmask16 fm;
#else
#error "Unexpected fast f32 x86 target level."
#endif

#if HX_TARGET_LEVEL == 2
static inline fu f_bits(ff x) { return _mm_castps_si128(x); }
static inline ff f_from_bits(fu x) { return _mm_castsi128_ps(x); }
static inline fm f_le(ff a, ff b) { return _mm_cmple_ps(a, b); }
static inline fm f_lt(ff a, ff b) { return _mm_cmplt_ps(a, b); }
#elif HX_TARGET_LEVEL == 3
static inline fu f_bits(ff x) { return _mm256_castps_si256(x); }
static inline ff f_from_bits(fu x) { return _mm256_castsi256_ps(x); }
static inline fm f_le(ff a, ff b) { return _mm256_cmp_ps(a, b, _CMP_LE_OQ); }
static inline fm f_lt(ff a, ff b) { return _mm256_cmp_ps(a, b, _CMP_LT_OQ); }
#else
static inline fu f_bits(ff x) { return _mm512_castps_si512(x); }
static inline ff f_from_bits(fu x) { return _mm512_castsi512_ps(x); }
static inline fm f_le(ff a, ff b) { return _mm512_cmp_ps_mask(a, b, _CMP_LE_OQ); }
static inline fm f_lt(ff a, ff b) { return _mm512_cmp_ps_mask(a, b, _CMP_LT_OQ); }
#endif

#if HX_TARGET_LEVEL == 4
static inline fm m_and(fm a, fm b) { return (fm)(a & b); }
static inline int m_all(fm m) { return m == 0xffffu; }
static inline fm u_eq(fu a, fu b) { return _mm512_cmpeq_epi32_mask(a, b); }
static inline ff f_select(fm m, ff yes, ff no) { return _mm512_mask_blend_ps(m, no, yes); }
static inline fu u_and(fu a, fu b) { return _mm512_and_si512(a, b); }
static inline fu u_xor(fu a, fu b) { return _mm512_xor_si512(a, b); }
static inline ff f_round(ff x) {
    return _mm512_roundscale_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
#else
static inline fm m_and(fm a, fm b) { return HX_X86(and_ps)(a, b); }
static inline int m_all(fm m) { return HX_X86(movemask_ps)(m) == (1 << HX_FAST_WIDTH) - 1; }
static inline fm u_eq(fu a, fu b) { return f_from_bits(HX_X86(cmpeq_epi32)(a, b)); }
static inline ff f_select(fm m, ff yes, ff no) { return HX_X86(blendv_ps)(no, yes, m); }
static inline fu u_and(fu a, fu b) {
    return f_bits(HX_X86(and_ps)(f_from_bits(a), f_from_bits(b)));
}
static inline fu u_xor(fu a, fu b) {
    return f_bits(HX_X86(xor_ps)(f_from_bits(a), f_from_bits(b)));
}
static inline ff f_round(ff x) {
    return HX_X86(round_ps)(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
#endif

static inline ff f_splat(float x) { return HX_X86(set1_ps)(x); }
static inline fu u_splat(uint32_t x) {
    int32_t bits;
    memcpy(&bits, &x, sizeof bits);
    return HX_X86(set1_epi32)(bits);
}
static inline ff f_load(const float* p) { return HX_X86(loadu_ps)(p); }
static inline void f_store(float* p, ff x) { HX_X86(storeu_ps)(p, x); }
static inline ff f_add(ff a, ff b) { return HX_X86(add_ps)(a, b); }
static inline ff f_sub(ff a, ff b) { return HX_X86(sub_ps)(a, b); }
static inline ff f_mul(ff a, ff b) { return HX_X86(mul_ps)(a, b); }
static inline ff f_mul_vec(ff a, ff b) { return f_mul(a, b); }
static inline ff f_sqr_vec(ff a) { return f_mul(a, a); }
static inline ff f_div(ff a, ff b) { return HX_X86(div_ps)(a, b); }
static inline ff f_rcp_approx(ff b) {
#if HX_TARGET_LEVEL == 3
    const ff r = _mm256_rcp_ps(b);
    return _mm256_fmadd_ps(r, _mm256_fnmadd_ps(b, r, _mm256_set1_ps(1.0f)), r);
#elif HX_TARGET_LEVEL == 4
    const ff r = _mm512_rcp14_ps(b);
    return _mm512_fmadd_ps(r, _mm512_fnmadd_ps(b, r, _mm512_set1_ps(1.0f)), r);
#else
    return f_div(f_splat(1.0f), b);
#endif
}
static inline ff f_div_approx(ff a, ff b) {
#if HX_TARGET_LEVEL >= 3
    return f_mul(a, f_rcp_approx(b));
#else
    return f_div(a, b);
#endif
}
static inline ff f_min(ff a, ff b) { return HX_X86(min_ps)(a, b); }
static inline ff f_max(ff a, ff b) { return HX_X86(max_ps)(a, b); }
static inline ff f_select_sign(ff sign_src, ff if_neg, ff if_pos) {
#if HX_TARGET_LEVEL == 4
    return _mm512_mask_blend_ps(_mm512_cmplt_ps_mask(sign_src, _mm512_setzero_ps()), if_pos, if_neg);
#else
    return HX_X86(blendv_ps)(if_pos, if_neg, sign_src);
#endif
}
static inline ff f_madd(ff a, ff b, ff c) {
#if HX_TARGET_LEVEL == 2
    return f_add(f_mul(a, b), c);
#else
    return HX_X86(fmadd_ps)(a, b, c);
#endif
}
static inline ff f_madd_vec(ff a, ff b, ff c) { return f_madd(a, b, c); }
static inline ff f_sqrt(ff x) { return HX_X86(sqrt_ps)(x); }
static inline fu u_add(fu a, fu b) { return HX_X86(add_epi32)(a, b); }
static inline fu u_sub(fu a, fu b) { return HX_X86(sub_epi32)(a, b); }
static inline fu u_shl23(fu x) { return HX_X86(slli_epi32)(x, 23); }
static inline fu u_shr23(fu x) { return HX_X86(srli_epi32)(x, 23); }
static inline fu u_shl31(fu x) { return HX_X86(slli_epi32)(x, 31); }
static inline fm f_is_pos_normal(ff x) {
#if HX_TARGET_LEVEL == 4
    return _mm512_cmplt_epu32_mask(u_sub(f_bits(x), u_splat(0x00800000u)), u_splat(0x7f000000u));
#else
    return f_from_bits(
        HX_X86(cmpgt_epi32)(u_splat(0xff000000u), u_sub(f_bits(x), u_splat(0x80800000u))));
#endif
}
// Restrict hardware-reciprocal atan2 blocks to |x|, |y| < 2^126 so rcp stays normal without scaling.
static inline fm f_is_pos_atan2_fast(ff x) {
#if HX_TARGET_LEVEL == 4
    return _mm512_cmplt_epu32_mask(u_sub(f_bits(x), u_splat(0x00800000u)), u_splat(0x7e000000u));
#elif HX_TARGET_LEVEL == 3
    return f_from_bits(
        HX_X86(cmpgt_epi32)(u_splat(0xfe000000u), u_sub(f_bits(x), u_splat(0x80800000u))));
#else
    return f_is_pos_normal(x);
#endif
}
static inline fu u_from_integral(ff x) { return HX_X86(cvttps_epi32)(x); }
static inline ff f_from_integer(fu x) { return HX_X86(cvtepi32_ps)(x); }

#include "fast_f32_entry.h"
