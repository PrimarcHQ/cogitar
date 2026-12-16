#pragma once

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#if (defined(__SSE2__) || defined(_M_X64)) && !defined(HX_SIMD_FORCE_SCALAR)
#include <emmintrin.h>
#define HX_FAST_F32_SCALAR_SSE2
#endif

#ifdef __cplusplus
namespace hx::math::fast::f32_detail {
#define HX_FAST_F32_INLINE inline
#ifdef __has_builtin
#if __has_builtin(__builtin_assoc_barrier)
#define HX_FAST_F32_HAS_MUL_BARRIER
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
#ifdef HX_FP_CONTRACT_OFF
    return a * b;
#elif defined(HX_FAST_F32_HAS_MUL_BARRIER)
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
// Unfused product that loops over call-free kernels can still auto-vectorize.
HX_FAST_F32_INLINE ff f_mul_vec(ff a, ff b) {
#ifdef HX_FP_CONTRACT_OFF
    return a * b;
#elif defined(HX_FAST_F32_HAS_MUL_BARRIER)
    return __builtin_assoc_barrier(a * b);
#elif defined(__cplusplus) && defined(__clang__) && defined(HX_CPU_X86)
    // p < inf ? p : inf is p for every non-NaN p, so -ffp-contract=fast finds no fmul feeding the
    // addition, yet it is one minss/minps and vectorizes. A NaN product becomes +inf; the wrappers
    // replace those lanes. The +inf passes through an empty asm so Clang cannot fold the select
    // even where it proves p is not NaN (a clamped input or a validity branch); the asm is
    // loop-invariant, so loops hoist it. The select, not fmin, avoids the NaN fix-ups an opaque
    // fmin operand needs. __builtin_canonicalizef is not used: SLP-packed into <2 x float>, it
    // crashes clang 20 and 22 on x86.
    ff inf = __builtin_bit_cast(ff, 0x7f800000u);
    __asm__("" : "+x"(inf));
    const ff product = a * b;
    return product < inf ? product : inf;
#else
    return f_mul(a, b);
#endif
}
// Product for sites where contraction provably leaves the result unchanged, so no barrier.
HX_FAST_F32_INLINE ff f_mul_unfenced(ff a, ff b) { return a * b; }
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

#undef HX_FAST_F32_INLINE
#undef HX_FAST_F32_HAS_MUL_BARRIER
#undef HX_FAST_F32_HAS_ELEM_SQRT
#undef HX_FAST_F32_SCALAR_SSE2
#ifdef __cplusplus
}
#endif
