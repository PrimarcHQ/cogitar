#pragma once

// Force-included into the vendored kernels built for CPUs with FMA. A fused multiply-add rounds
// once whether hardware or software computes it, so this build returns the same bits as the
// baseline build; it only replaces the library or software fma call with one instruction.

#if !defined(__FMA__) && !defined(__AVX2__)
#error "The hardware FMA copy needs a compiler target with FMA."
#endif

// Declare the C library functions before the macros below can rename them.
#include <math.h>

#if defined(_MSC_VER) && !defined(__clang__)
#include <immintrin.h>

static __forceinline double cogitar_hardware_fma(double x, double y, double z) {
    return _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(x), _mm_set_sd(y), _mm_set_sd(z)));
}

static __forceinline float cogitar_hardware_fmaf(float x, float y, float z) {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(x), _mm_set_ss(y), _mm_set_ss(z)));
}

// Use the instruction itself rather than whatever the CRT's fma does.
#undef fma
#undef fmaf
#define fma cogitar_hardware_fma
#define fmaf cogitar_hardware_fmaf
#else
#undef fma
#undef fmaf
#define fma(x, y, z) __builtin_fma((x), (y), (z))
#define fmaf(x, y, z) __builtin_fmaf((x), (y), (z))
#endif

// When the baseline build links alongside, every external name is renamed so both fit one archive.
#if defined(COGITAR_FMA_COPY_RENAME)
#define cr_sinf cogitar_fma_cr_sinf
#define cr_cosf cogitar_fma_cr_cosf
#define cr_tanf cogitar_fma_cr_tanf
#define cr_expf cogitar_fma_cr_expf
#define cr_logf cogitar_fma_cr_logf
#define cr_sin cogitar_fma_cr_sin
#define cr_cos cogitar_fma_cr_cos
#define cr_tan cogitar_fma_cr_tan
#define cr_asinf cogitar_fma_cr_asinf
#define cr_acosf cogitar_fma_cr_acosf
#define cr_atanf cogitar_fma_cr_atanf
#define cr_atan2f cogitar_fma_cr_atan2f
#define cr_asin cogitar_fma_cr_asin
#define cr_acos cogitar_fma_cr_acos
#define cr_atan cogitar_fma_cr_atan
#define cr_atan2 cogitar_fma_cr_atan2
#define cr_powf cogitar_fma_cr_powf
#define cr_pow cogitar_fma_cr_pow
#define hx_sincosf cogitar_fma_sincosf
#define hx_sin_pair cogitar_fma_sin_pair

#define cogitar_core_math_sinf_tb cogitar_fma_core_math_sinf_tb
#define cogitar_core_math_cosf_tb cogitar_fma_core_math_cosf_tb
#define cogitar_core_math_expf_tb cogitar_fma_core_math_expf_tb
#define cogitar_core_math_logf_tr cogitar_fma_core_math_logf_tr
#define cogitar_core_math_logf_tl cogitar_fma_core_math_logf_tl
#define cogitar_core_math_sin_u1 cogitar_fma_core_math_sin_u1
#define cogitar_core_math_sin_u2 cogitar_fma_core_math_sin_u2
#define cogitar_core_math_tan_ps_fast cogitar_fma_core_math_tan_ps_fast
#define cogitar_core_math_tan_pc_fast cogitar_fma_core_math_tan_pc_fast
#define cogitar_core_math_tan_sc cogitar_fma_core_math_tan_sc
#define cogitar_core_math_asin_cc cogitar_fma_core_math_asin_cc
#define cogitar_core_math_atan_a cogitar_fma_core_math_atan_a
#define cogitar_core_math_atan_c cogitar_fma_core_math_atan_c
#define cogitar_core_math_atan2_f2 cogitar_fma_core_math_atan2_f2
#define cogitar_core_math_pow_inverse cogitar_fma_core_math_pow_inverse
#define cogitar_core_math_pow_log_inv cogitar_fma_core_math_pow_log_inv
#define cogitar_core_math_pow_t1 cogitar_fma_core_math_pow_t1
#define cogitar_core_math_pow_t2 cogitar_fma_core_math_pow_t2
#define cogitar_core_math_pow_p1 cogitar_fma_core_math_pow_p1
#define cogitar_core_math_pow_q1 cogitar_fma_core_math_pow_q1
#define cogitar_core_math_powf_ix cogitar_fma_core_math_powf_ix
#define cogitar_core_math_powf_lix cogitar_fma_core_math_powf_lix
#define cogitar_core_math_powf_tb cogitar_fma_core_math_powf_tb
#endif
