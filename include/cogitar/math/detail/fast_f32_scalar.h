#pragma once

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#if (defined(__SSE2__) || defined(_M_X64)) && !defined(HX_SIMD_FORCE_SCALAR)
#if defined(__SSE4_1__)
#include <smmintrin.h>
#define HX_FAST_F32_SCALAR_SSE41
#else
#include <emmintrin.h>
#endif
#define HX_FAST_F32_SCALAR_SSE2
#endif

#ifdef __cplusplus
extern "C" {
#endif
extern const double cogitar_fast_f32_sin_tab[80];
extern const float cogitar_fast_f32_exp2_f32[64];
extern const double cogitar_fast_f32_exp2_f64[64];
extern const double cogitar_fast_f32_log_inv[65];
extern const double cogitar_fast_f32_log_val[65];
extern const float cogitar_fast_f32_log_inv_f32[128];
extern const float cogitar_fast_f32_log_val_f32[128];
#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
namespace hx::math::fast::f32_detail {
#define HX_FAST_F32_INLINE inline
#ifdef __has_builtin
#if __has_builtin(__builtin_assoc_barrier)
#define HX_FAST_F32_HAS_MUL_BARRIER
#endif
#if __has_builtin(__builtin_canonicalizef)
#define HX_FAST_F32_HAS_CANONICALIZE
#endif
#if __has_builtin(__builtin_elementwise_sqrt)
#define HX_FAST_F32_HAS_ELEM_SQRT
#endif
#endif
#else
#define HX_FAST_F32_INLINE static inline
#endif

typedef float ff;
typedef uint32_t fu;
typedef int fm;

HX_FAST_F32_INLINE ff f_splat(float x) { return x; }
HX_FAST_F32_INLINE fu u_splat(uint32_t x) { return x; }
HX_FAST_F32_INLINE ff f_add(ff a, ff b) { return a + b; }
HX_FAST_F32_INLINE ff f_sub(ff a, ff b) { return a - b; }
HX_FAST_F32_INLINE ff f_mul(ff a, ff b) {
#ifdef HX_FAST_F32_HAS_MUL_BARRIER
    // Keep the rounded product even when a consuming addition is visible after inlining.
    return __builtin_assoc_barrier(a * b);
#elif defined(__cplusplus) && defined(__clang__) && defined(HX_CPU_X86)
    // As in mat4x4.hpp, Clang can contract across an inlined pragma but not a register barrier.
    ff product = a * b;
    __asm__("" : "+x"(product));
    return product;
#else
    return a * b;
#endif
}
// Vectorizable unfused product: prevents FMA contraction without inline assembly so loops
// over call-free scalar functions can auto-vectorize to unfused SIMD.
HX_FAST_F32_INLINE ff f_mul_vec(ff a, ff b) {
#ifdef HX_FAST_F32_HAS_MUL_BARRIER
    return __builtin_assoc_barrier(a * b);
#elif defined(__cplusplus) && defined(HX_FAST_F32_HAS_CANONICALIZE)
    return __builtin_canonicalizef(a * b);
#else
    return f_mul(a, b);
#endif
}
HX_FAST_F32_INLINE ff f_sqr_vec(ff a) { return a * a; }
HX_FAST_F32_INLINE ff f_div(ff a, ff b) { return a / b; }
HX_FAST_F32_INLINE ff f_madd(ff a, ff b, ff c) { return f_add(f_mul(a, b), c); }
HX_FAST_F32_INLINE ff f_madd_vec(ff a, ff b, ff c) { return f_add(f_mul_vec(a, b), c); }
HX_FAST_F32_INLINE ff f_sqrt(ff x) {
#ifdef HX_FAST_F32_HAS_ELEM_SQRT
    // Emits hardware sqrt without libm errno checks and remains vectorizable.
    return __builtin_elementwise_sqrt(x);
#elif defined(HX_FAST_F32_SCALAR_SSE2)
    return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)));
#else
    return sqrtf(x);
#endif
}
HX_FAST_F32_INLINE ff f_min(ff a, ff b) { return a < b ? a : b; }
HX_FAST_F32_INLINE ff f_max(ff a, ff b) { return a > b ? a : b; }
HX_FAST_F32_INLINE fm f_le(ff a, ff b) { return a <= b; }
HX_FAST_F32_INLINE fm f_lt(ff a, ff b) { return a < b; }
HX_FAST_F32_INLINE fm m_and(fm a, fm b) { return a && b; }
HX_FAST_F32_INLINE fm u_eq(fu a, fu b) { return a == b; }
HX_FAST_F32_INLINE fu u_and(fu a, fu b) { return a & b; }
HX_FAST_F32_INLINE fu u_xor(fu a, fu b) { return a ^ b; }
HX_FAST_F32_INLINE fu u_add(fu a, fu b) { return a + b; }
HX_FAST_F32_INLINE fu u_sub(fu a, fu b) { return a - b; }
HX_FAST_F32_INLINE fu u_shl23(fu value) { return value << 23; }
HX_FAST_F32_INLINE fu u_shr23(fu value) { return value >> 23; }
HX_FAST_F32_INLINE fu u_shl31(fu value) { return value << 31; }

HX_FAST_F32_INLINE ff f_from_integer(fu value) {
    int32_t out;
    memcpy(&out, &value, sizeof out);
    return (ff)out;
}

HX_FAST_F32_INLINE fu f_bits(ff value) {
    fu out;
    memcpy(&out, &value, sizeof out);
    return out;
}

HX_FAST_F32_INLINE ff f_from_bits(fu bits) {
    ff out;
    memcpy(&out, &bits, sizeof out);
    return out;
}

HX_FAST_F32_INLINE ff f_select(fm m, ff yes, ff no) { return m ? yes : no; }

HX_FAST_F32_INLINE ff f_select_sign(ff sign_src, ff if_neg, ff if_pos) {
    return (f_bits(sign_src) >> 31) != 0 ? if_neg : if_pos;
}

HX_FAST_F32_INLINE fm f_is_pos_normal(ff x) { return f_bits(x) - 0x00800000u < 0x7f000000u; }

HX_FAST_F32_INLINE double d_mul(double a, double b) {
#ifdef HX_FAST_F32_HAS_MUL_BARRIER
    return __builtin_assoc_barrier(a * b);
#elif defined(__cplusplus) && defined(__clang__) && defined(HX_CPU_X86)
    double product = a * b;
    __asm__("" : "+x"(product));
    return product;
#else
    return a * b;
#endif
}

HX_FAST_F32_INLINE uint64_t d_bits(double value) {
    uint64_t out;
    memcpy(&out, &value, sizeof out);
    return out;
}

HX_FAST_F32_INLINE double d_from_bits(uint64_t bits) {
    double out;
    memcpy(&out, &bits, sizeof out);
    return out;
}

HX_FAST_F32_INLINE double d_round_nearest(double x) {
#ifdef HX_FAST_F32_SCALAR_SSE41
    return _mm_cvtsd_f64(
        _mm_round_sd(_mm_setzero_pd(), _mm_set_sd(x), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
    return (x + 0x1.8p52) - 0x1.8p52;
#endif
}

HX_FAST_F32_INLINE int32_t d_to_i32_nearest(double x) {
#ifdef HX_FAST_F32_SCALAR_SSE2
    return _mm_cvtsd_si32(_mm_set_sd(x));
#else
    return (int32_t)d_bits(x + 0x1.8p52);
#endif
}

HX_FAST_F32_INLINE float f_round_nearest(float x) {
#ifdef HX_FAST_F32_SCALAR_SSE41
    return _mm_cvtss_f32(
        _mm_round_ss(_mm_setzero_ps(), _mm_set_ss(x), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
    return (x + 0x1.8p23f) - 0x1.8p23f;
#endif
}

HX_FAST_F32_INLINE int32_t f_to_i32_nearest(float x) {
#ifdef HX_FAST_F32_SCALAR_SSE2
    return _mm_cvtss_si32(_mm_set_ss(x));
#else
    return (int32_t)f_bits(x + 0x1.8p23f);
#endif
}

HX_FAST_F32_INLINE double f_log_mantissa_to_double(float x) {
#ifdef HX_FAST_F32_SCALAR_SSE2
    // Keep the mantissa extraction in XMM to avoid a GPR round-trip before the multiply.
    const __m128 vx = _mm_set_ss(x);
    const __m128 vm = _mm_or_ps(_mm_and_ps(vx, _mm_castsi128_ps(_mm_set1_epi32(0x007fffff))),
                                _mm_castsi128_ps(_mm_set1_epi32(0x3f800000)));
    return _mm_cvtsd_f64(_mm_cvtss_sd(_mm_setzero_pd(), vm));
#else
    return (double)f_from_bits((f_bits(x) & 0x007fffffu) | 0x3f800000u);
#endif
}

#undef HX_FAST_F32_INLINE
#undef HX_FAST_F32_HAS_MUL_BARRIER
#undef HX_FAST_F32_HAS_CANONICALIZE
#undef HX_FAST_F32_HAS_ELEM_SQRT
#undef HX_FAST_F32_SCALAR_SSE41
#undef HX_FAST_F32_SCALAR_SSE2
#ifdef __cplusplus
}
#endif
