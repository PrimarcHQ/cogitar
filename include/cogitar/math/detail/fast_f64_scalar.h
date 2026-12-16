#pragma once

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#if (defined(__SSE2__) || defined(_M_X64)) && !defined(HX_SIMD_FORCE_SCALAR)
#include <emmintrin.h>
#define HX_FAST_F64_SCALAR_SSE2
#endif

#ifdef __cplusplus
namespace hx::math::fast::f64_detail {
#define HX_FAST_F64_INLINE inline
#ifdef __has_builtin
#if __has_builtin(__builtin_assoc_barrier)
#define HX_FAST_F64_HAS_MUL_BARRIER
#endif
#if __has_builtin(__builtin_elementwise_sqrt)
#define HX_FAST_F64_HAS_ELEM_SQRT
#endif
#endif
#else
#define HX_FAST_F64_INLINE static inline
#endif

typedef double ff;
typedef uint64_t fu;
typedef int fm;

HX_FAST_F64_INLINE ff f_splat(double x) { return x; }
HX_FAST_F64_INLINE fu u_splat(uint64_t x) { return x; }
HX_FAST_F64_INLINE ff f_add(ff a, ff b) { return a + b; }
HX_FAST_F64_INLINE ff f_sub(ff a, ff b) { return a - b; }
HX_FAST_F64_INLINE ff f_mul(ff a, ff b) {
#ifdef HX_FP_CONTRACT_OFF
    return a * b;
#elif defined(HX_FAST_F64_HAS_MUL_BARRIER)
    return __builtin_assoc_barrier(a * b);
#elif defined(__cplusplus) && defined(__clang__) && defined(HX_CPU_X86)
    ff product = a * b;
    __asm__("" : "+x"(product));
    return product;
#else
    return a * b;
#endif
}
// Unfused product that stays vectorizable; the Clang barrier is explained in fast_f32_scalar.h.
HX_FAST_F64_INLINE ff f_mul_vec(ff a, ff b) {
#ifdef HX_FP_CONTRACT_OFF
    return a * b;
#elif defined(HX_FAST_F64_HAS_MUL_BARRIER)
    return __builtin_assoc_barrier(a * b);
#elif defined(__cplusplus) && defined(__clang__) && defined(HX_CPU_X86)
    ff inf = __builtin_bit_cast(ff, UINT64_C(0x7ff0000000000000));
    __asm__("" : "+x"(inf));
    const ff product = a * b;
    return product < inf ? product : inf;
#else
    return f_mul(a, b);
#endif
}
HX_FAST_F64_INLINE ff f_sqr_vec(ff a) { return a * a; }
HX_FAST_F64_INLINE ff f_div(ff a, ff b) { return a / b; }
HX_FAST_F64_INLINE ff f_madd(ff a, ff b, ff c) { return f_add(f_mul(a, b), c); }
HX_FAST_F64_INLINE ff f_madd_vec(ff a, ff b, ff c) { return f_add(f_mul_vec(a, b), c); }
HX_FAST_F64_INLINE ff f_sqrt(ff x) {
#ifdef HX_FAST_F64_HAS_ELEM_SQRT
    return __builtin_elementwise_sqrt(x);
#elif defined(HX_FAST_F64_SCALAR_SSE2)
    return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)));
#else
    return sqrt(x);
#endif
}
HX_FAST_F64_INLINE ff f_min(ff a, ff b) { return a < b ? a : b; }
HX_FAST_F64_INLINE ff f_max(ff a, ff b) { return a > b ? a : b; }
HX_FAST_F64_INLINE fm f_le(ff a, ff b) { return a <= b; }
HX_FAST_F64_INLINE fm f_lt(ff a, ff b) { return a < b; }
HX_FAST_F64_INLINE fm m_and(fm a, fm b) { return a && b; }
HX_FAST_F64_INLINE fm u_eq(fu a, fu b) { return a == b; }
HX_FAST_F64_INLINE fu u_and(fu a, fu b) { return a & b; }
HX_FAST_F64_INLINE fu u_xor(fu a, fu b) { return a ^ b; }
HX_FAST_F64_INLINE fu u_add(fu a, fu b) { return a + b; }
HX_FAST_F64_INLINE fu u_shl52(fu value) { return value << 52; }
HX_FAST_F64_INLINE fu u_shl63(fu value) { return value << 63; }
HX_FAST_F64_INLINE fu u_shr52(fu value) { return value >> 52; }
HX_FAST_F64_INLINE fu u_shr1(fu value) { return value >> 1; }

HX_FAST_F64_INLINE fu f_bits(ff value) {
    fu out;
    memcpy(&out, &value, sizeof out);
    return out;
}

HX_FAST_F64_INLINE ff f_from_bits(fu bits) {
    ff out;
    memcpy(&out, &bits, sizeof out);
    return out;
}

HX_FAST_F64_INLINE ff f_select(fm m, ff yes, ff no) { return m ? yes : no; }

#undef HX_FAST_F64_INLINE
#undef HX_FAST_F64_HAS_MUL_BARRIER
#undef HX_FAST_F64_HAS_ELEM_SQRT
#undef HX_FAST_F64_SCALAR_SSE2
#ifdef __cplusplus
}
#endif
