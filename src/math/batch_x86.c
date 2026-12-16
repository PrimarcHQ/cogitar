#include "cogitar/base/compiler.h"

#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

// Each ISA level is its own object, so no inline function here can leak into another level.
// Every level runs unfused (zero FMA) so scalar and SIMD tiers match bit for bit everywhere.
#if HX_TARGET_LEVEL == 2

#define W 2
#define BATCH_TARGET HX_TARGET("sse4.2")
#define BATCH_NAME(name) cogitar_batch_v2_##name
typedef __m128d vd;
typedef __m128i vu;
typedef __m128d vm;

#define u_shl(v, n) _mm_slli_epi64((v), (n))
#define u_shr(v, n) _mm_srli_epi64((v), (n))
static inline vd d_splat(double x) { return _mm_set1_pd(x); }
static inline vu u_splat(uint64_t x) { return _mm_set1_epi64x((long long)x); }
static inline vd d_load(const double *p) { return _mm_loadu_pd(p); }
static inline void d_store(double *p, vd v) { _mm_storeu_pd(p, v); }
static inline vd d_load_f32(const float *p) {
    return _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)p)));
}
static inline void d_store_f32(float *p, vd v) {
    _mm_storel_epi64((__m128i *)p, _mm_castps_si128(_mm_cvtpd_ps(v)));
}
static inline vd d_round_f32(vd v) { return _mm_cvtps_pd(_mm_cvtpd_ps(v)); }
static inline vd d_add(vd a, vd b) { return _mm_add_pd(a, b); }
static inline vd d_sub(vd a, vd b) { return _mm_sub_pd(a, b); }
static inline vd d_mul(vd a, vd b) { return _mm_mul_pd(a, b); }
static inline vd d_div(vd a, vd b) { return _mm_div_pd(a, b); }
static inline vd d_sqrt(vd v) { return _mm_sqrt_pd(v); }
static inline vu u_load(const uint64_t *p) { return _mm_loadu_si128((const __m128i *)p); }
static inline void u_store(uint64_t *p, vu v) { _mm_storeu_si128((__m128i *)p, v); }
static inline vu u_load_f32_bits(const float *p) {
    return _mm_cvtepu32_epi64(_mm_loadl_epi64((const __m128i *)p));
}
static inline vu u_mul32(vu a, vu b) { return _mm_mul_epu32(a, b); }
static inline vd d_roundeven(vd v) {
    return _mm_round_pd(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
static inline vd d_floor(vd v) {
    return _mm_round_pd(v, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
}
static inline vd d_abs(vd v) { return _mm_andnot_pd(_mm_set1_pd(-0.0), v); }
static inline vd d_neg(vd v) { return _mm_xor_pd(_mm_set1_pd(-0.0), v); }
static inline vu as_u(vd v) { return _mm_castpd_si128(v); }
static inline vd as_d(vu v) { return _mm_castsi128_pd(v); }
static inline vu u_add(vu a, vu b) { return _mm_add_epi64(a, b); }
static inline vu u_sub(vu a, vu b) { return _mm_sub_epi64(a, b); }
static inline vu u_and(vu a, vu b) { return _mm_and_si128(a, b); }
static inline vu u_or(vu a, vu b) { return _mm_or_si128(a, b); }
static inline vu u_xor(vu a, vu b) { return _mm_xor_si128(a, b); }
static inline vd d_gather(const double *base, vu index) {
    return _mm_set_pd(base[(size_t)_mm_extract_epi64(index, 1)],
                      base[(size_t)_mm_cvtsi128_si64(index)]);
}
static inline vu d_gather_u(const uint64_t *base, vu index) {
    return _mm_set_epi64x((long long)base[(size_t)_mm_extract_epi64(index, 1)],
                          (long long)base[(size_t)_mm_cvtsi128_si64(index)]);
}
static inline void d_load_pair(const double *base, vu offset, vd *c0, vd *c1) {
    const __m128d r0 = _mm_loadu_pd(base + (size_t)_mm_cvtsi128_si64(offset));
    const __m128d r1 = _mm_loadu_pd(base + (size_t)_mm_extract_epi64(offset, 1));
    *c0 = _mm_unpacklo_pd(r0, r1);
    *c1 = _mm_unpackhi_pd(r0, r1);
}
static inline void d_load_quad(const double *base, vu offset, vd out[4]) {
    d_load_pair(base, offset, &out[0], &out[1]);
    d_load_pair(base + 2, offset, &out[2], &out[3]);
}
static inline vm d_ge(vd a, vd b) { return _mm_cmpge_pd(a, b); }
static inline vm d_le(vd a, vd b) { return _mm_cmple_pd(a, b); }
static inline vm d_lt(vd a, vd b) { return _mm_cmplt_pd(a, b); }
static inline vm d_eq(vd a, vd b) { return _mm_cmpeq_pd(a, b); }
static inline vm d_ne(vd a, vd b) { return _mm_cmpneq_pd(a, b); }
static inline vm u_eq(vu a, vu b) { return _mm_castsi128_pd(_mm_cmpeq_epi64(a, b)); }
// Operands stay below 2^63, so the signed compare orders them as unsigned.
static inline vm u_lt(vu a, vu b) { return _mm_castsi128_pd(_mm_cmpgt_epi64(b, a)); }
static inline vm m_or(vm a, vm b) { return _mm_or_pd(a, b); }
static inline vm m_and(vm a, vm b) { return _mm_and_pd(a, b); }
static inline vm m_not(vm a) { return _mm_xor_pd(a, _mm_castsi128_pd(_mm_set1_epi32(-1))); }
static inline unsigned m_bits(vm m) { return (unsigned)_mm_movemask_pd(m); }
static inline vd d_select(vm m, vd if_set, vd if_clear) { return _mm_blendv_pd(if_clear, if_set, m); }

#elif HX_TARGET_LEVEL == 3

#define W 4
#define BATCH_TARGET HX_TARGET("avx2")
#define BATCH_NAME(name) cogitar_batch_v3_##name
typedef __m256d vd;
typedef __m256i vu;
typedef __m256d vm;

#define u_shl(v, n) _mm256_slli_epi64((v), (n))
#define u_shr(v, n) _mm256_srli_epi64((v), (n))
static inline vd d_splat(double x) { return _mm256_set1_pd(x); }
static inline vu u_splat(uint64_t x) { return _mm256_set1_epi64x((long long)x); }
static inline vd d_load(const double *p) { return _mm256_loadu_pd(p); }
static inline void d_store(double *p, vd v) { _mm256_storeu_pd(p, v); }
static inline vd d_load_f32(const float *p) { return _mm256_cvtps_pd(_mm_loadu_ps(p)); }
static inline void d_store_f32(float *p, vd v) { _mm_storeu_ps(p, _mm256_cvtpd_ps(v)); }
static inline vd d_round_f32(vd v) { return _mm256_cvtps_pd(_mm256_cvtpd_ps(v)); }
static inline vd d_add(vd a, vd b) { return _mm256_add_pd(a, b); }
static inline vd d_sub(vd a, vd b) { return _mm256_sub_pd(a, b); }
static inline vd d_mul(vd a, vd b) { return _mm256_mul_pd(a, b); }
static inline vd d_div(vd a, vd b) { return _mm256_div_pd(a, b); }
static inline vd d_sqrt(vd v) { return _mm256_sqrt_pd(v); }
static inline vu u_load(const uint64_t *p) { return _mm256_loadu_si256((const __m256i *)p); }
static inline void u_store(uint64_t *p, vu v) { _mm256_storeu_si256((__m256i *)p, v); }
static inline vu u_load_f32_bits(const float *p) {
    return _mm256_cvtepu32_epi64(_mm_loadu_si128((const __m128i *)p));
}
static inline vu u_mul32(vu a, vu b) { return _mm256_mul_epu32(a, b); }
static inline vd d_roundeven(vd v) {
    return _mm256_round_pd(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
static inline vd d_floor(vd v) {
    return _mm256_round_pd(v, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
}
static inline vd d_abs(vd v) { return _mm256_andnot_pd(_mm256_set1_pd(-0.0), v); }
static inline vd d_neg(vd v) { return _mm256_xor_pd(_mm256_set1_pd(-0.0), v); }
static inline vu as_u(vd v) { return _mm256_castpd_si256(v); }
static inline vd as_d(vu v) { return _mm256_castsi256_pd(v); }
static inline vu u_add(vu a, vu b) { return _mm256_add_epi64(a, b); }
static inline vu u_sub(vu a, vu b) { return _mm256_sub_epi64(a, b); }
static inline vu u_and(vu a, vu b) { return _mm256_and_si256(a, b); }
static inline vu u_or(vu a, vu b) { return _mm256_or_si256(a, b); }
static inline vu u_xor(vu a, vu b) { return _mm256_xor_si256(a, b); }
static inline vd d_gather(const double *base, vu index) {
    const __m128i lo = _mm256_castsi256_si128(index);
    const __m128i hi = _mm256_extracti128_si256(index, 1);
    const __m128d v01 = _mm_set_pd(base[(size_t)_mm_extract_epi64(lo, 1)],
                                   base[(size_t)_mm_cvtsi128_si64(lo)]);
    const __m128d v23 = _mm_set_pd(base[(size_t)_mm_extract_epi64(hi, 1)],
                                   base[(size_t)_mm_cvtsi128_si64(hi)]);
    return _mm256_insertf128_pd(_mm256_castpd128_pd256(v01), v23, 1);
}
static inline vu d_gather_u(const uint64_t *base, vu index) {
    const __m128i lo = _mm256_castsi256_si128(index);
    const __m128i hi = _mm256_extracti128_si256(index, 1);
    const __m128i v01 = _mm_set_epi64x((long long)base[(size_t)_mm_extract_epi64(lo, 1)],
                                       (long long)base[(size_t)_mm_cvtsi128_si64(lo)]);
    const __m128i v23 = _mm_set_epi64x((long long)base[(size_t)_mm_extract_epi64(hi, 1)],
                                       (long long)base[(size_t)_mm_cvtsi128_si64(hi)]);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(v01), v23, 1);
}
static inline void d_load_pair(const double *base, vu offset, vd *c0, vd *c1) {
    const __m128i lo = _mm256_castsi256_si128(offset);
    const __m128i hi = _mm256_extracti128_si256(offset, 1);
    const __m128d r0 = _mm_loadu_pd(base + (size_t)_mm_cvtsi128_si64(lo));
    const __m128d r1 = _mm_loadu_pd(base + (size_t)_mm_extract_epi64(lo, 1));
    const __m128d r2 = _mm_loadu_pd(base + (size_t)_mm_cvtsi128_si64(hi));
    const __m128d r3 = _mm_loadu_pd(base + (size_t)_mm_extract_epi64(hi, 1));
    const __m256d r02 = _mm256_insertf128_pd(_mm256_castpd128_pd256(r0), r2, 1);
    const __m256d r13 = _mm256_insertf128_pd(_mm256_castpd128_pd256(r1), r3, 1);
    *c0 = _mm256_unpacklo_pd(r02, r13);
    *c1 = _mm256_unpackhi_pd(r02, r13);
}
static inline void d_load_quad(const double *base, vu offset, vd out[4]) {
    const __m128i lo = _mm256_castsi256_si128(offset);
    const __m128i hi = _mm256_extracti128_si256(offset, 1);
    const __m256d r0 = _mm256_loadu_pd(base + (size_t)_mm_cvtsi128_si64(lo));
    const __m256d r1 = _mm256_loadu_pd(base + (size_t)_mm_extract_epi64(lo, 1));
    const __m256d r2 = _mm256_loadu_pd(base + (size_t)_mm_cvtsi128_si64(hi));
    const __m256d r3 = _mm256_loadu_pd(base + (size_t)_mm_extract_epi64(hi, 1));
    const __m256d t0 = _mm256_unpacklo_pd(r0, r1);
    const __m256d t1 = _mm256_unpackhi_pd(r0, r1);
    const __m256d t2 = _mm256_unpacklo_pd(r2, r3);
    const __m256d t3 = _mm256_unpackhi_pd(r2, r3);
    out[0] = _mm256_permute2f128_pd(t0, t2, 0x20);
    out[1] = _mm256_permute2f128_pd(t1, t3, 0x20);
    out[2] = _mm256_permute2f128_pd(t0, t2, 0x31);
    out[3] = _mm256_permute2f128_pd(t1, t3, 0x31);
}
static inline vm d_ge(vd a, vd b) { return _mm256_cmp_pd(a, b, _CMP_GE_OQ); }
static inline vm d_le(vd a, vd b) { return _mm256_cmp_pd(a, b, _CMP_LE_OQ); }
static inline vm d_lt(vd a, vd b) { return _mm256_cmp_pd(a, b, _CMP_LT_OQ); }
static inline vm d_eq(vd a, vd b) { return _mm256_cmp_pd(a, b, _CMP_EQ_OQ); }
static inline vm d_ne(vd a, vd b) { return _mm256_cmp_pd(a, b, _CMP_NEQ_UQ); }
static inline vm u_eq(vu a, vu b) { return _mm256_castsi256_pd(_mm256_cmpeq_epi64(a, b)); }
// Operands stay below 2^63, so the signed compare orders them as unsigned.
static inline vm u_lt(vu a, vu b) { return _mm256_castsi256_pd(_mm256_cmpgt_epi64(b, a)); }
static inline vm m_or(vm a, vm b) { return _mm256_or_pd(a, b); }
static inline vm m_and(vm a, vm b) { return _mm256_and_pd(a, b); }
static inline vm m_not(vm a) {
    return _mm256_xor_pd(a, _mm256_castsi256_pd(_mm256_set1_epi32(-1)));
}
static inline unsigned m_bits(vm m) { return (unsigned)_mm256_movemask_pd(m); }
static inline vd d_select(vm m, vd if_set, vd if_clear) {
    return _mm256_blendv_pd(if_clear, if_set, m);
}

#elif HX_TARGET_LEVEL == 4

#define W 8
#define BATCH_TARGET HX_TARGET("avx512f,avx512bw,avx512cd,avx512dq,avx512vl")
#define BATCH_NAME(name) cogitar_batch_v4_##name
typedef __m512d vd;
typedef __m512i vu;
typedef __mmask8 vm;

#define u_shl(v, n) _mm512_slli_epi64((v), (n))
#define u_shr(v, n) _mm512_srli_epi64((v), (n))
static inline vd d_splat(double x) { return _mm512_set1_pd(x); }
static inline vu u_splat(uint64_t x) { return _mm512_set1_epi64((long long)x); }
static inline vd d_load(const double *p) { return _mm512_loadu_pd(p); }
static inline void d_store(double *p, vd v) { _mm512_storeu_pd(p, v); }
static inline vd d_load_f32(const float *p) { return _mm512_cvtps_pd(_mm256_loadu_ps(p)); }
static inline void d_store_f32(float *p, vd v) { _mm256_storeu_ps(p, _mm512_cvtpd_ps(v)); }
static inline vd d_round_f32(vd v) { return _mm512_cvtps_pd(_mm512_cvtpd_ps(v)); }
static inline vd d_add(vd a, vd b) { return _mm512_add_pd(a, b); }
static inline vd d_sub(vd a, vd b) { return _mm512_sub_pd(a, b); }
static inline vd d_mul(vd a, vd b) { return _mm512_mul_pd(a, b); }
static inline vd d_div(vd a, vd b) { return _mm512_div_pd(a, b); }
static inline vd d_sqrt(vd v) { return _mm512_sqrt_pd(v); }
static inline vu u_load(const uint64_t *p) { return _mm512_loadu_si512(p); }
static inline void u_store(uint64_t *p, vu v) { _mm512_storeu_si512(p, v); }
static inline vu u_load_f32_bits(const float *p) {
    return _mm512_cvtepu32_epi64(_mm256_loadu_si256((const __m256i *)p));
}
static inline vu u_mul32(vu a, vu b) { return _mm512_mul_epu32(a, b); }
static inline vd d_roundeven(vd v) {
    return _mm512_roundscale_pd(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
static inline vd d_floor(vd v) {
    return _mm512_roundscale_pd(v, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
}
static inline vu as_u(vd v) { return _mm512_castpd_si512(v); }
static inline vd as_d(vu v) { return _mm512_castsi512_pd(v); }
static inline vu u_add(vu a, vu b) { return _mm512_add_epi64(a, b); }
static inline vu u_sub(vu a, vu b) { return _mm512_sub_epi64(a, b); }
static inline vu u_and(vu a, vu b) { return _mm512_and_si512(a, b); }
static inline vu u_or(vu a, vu b) { return _mm512_or_si512(a, b); }
static inline vu u_xor(vu a, vu b) { return _mm512_xor_si512(a, b); }
static inline vd d_abs(vd v) { return as_d(u_and(as_u(v), u_splat(0x7fffffffffffffffull))); }
static inline vd d_neg(vd v) { return as_d(u_xor(as_u(v), u_splat(0x8000000000000000ull))); }
static inline vd d_gather(const double *base, vu index) {
    return _mm512_i64gather_pd(index, base, 8);
}
static inline vu d_gather_u(const uint64_t *base, vu index) {
    return _mm512_i64gather_epi64(index, (const long long *)base, 8);
}
static inline void d_load_pair(const double *base, vu offset, vd *c0, vd *c1) {
    *c0 = _mm512_i64gather_pd(offset, base, 8);
    *c1 = _mm512_i64gather_pd(offset, base + 1, 8);
}
static inline void d_load_quad(const double *base, vu offset, vd out[4]) {
    out[0] = _mm512_i64gather_pd(offset, base, 8);
    out[1] = _mm512_i64gather_pd(offset, base + 1, 8);
    out[2] = _mm512_i64gather_pd(offset, base + 2, 8);
    out[3] = _mm512_i64gather_pd(offset, base + 3, 8);
}
static inline vm d_ge(vd a, vd b) { return _mm512_cmp_pd_mask(a, b, _CMP_GE_OQ); }
static inline vm d_le(vd a, vd b) { return _mm512_cmp_pd_mask(a, b, _CMP_LE_OQ); }
static inline vm d_lt(vd a, vd b) { return _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ); }
static inline vm d_eq(vd a, vd b) { return _mm512_cmp_pd_mask(a, b, _CMP_EQ_OQ); }
static inline vm d_ne(vd a, vd b) { return _mm512_cmp_pd_mask(a, b, _CMP_NEQ_UQ); }
static inline vm u_eq(vu a, vu b) { return _mm512_cmpeq_epu64_mask(a, b); }
static inline vm u_lt(vu a, vu b) { return _mm512_cmplt_epu64_mask(a, b); }
static inline vm m_or(vm a, vm b) { return (vm)(a | b); }
static inline vm m_and(vm a, vm b) { return (vm)(a & b); }
static inline vm m_not(vm a) { return (vm)~a; }
static inline unsigned m_bits(vm m) { return (unsigned)m; }
static inline vd d_select(vm m, vd if_set, vd if_clear) {
    return _mm512_mask_blend_pd(m, if_clear, if_set);
}

#else
#error "Unknown x86 batch kernel level."
#endif

#include "batch_body.h"
