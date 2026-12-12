#pragma once

#include "cogitar/base/config.hpp"

#include <atomic>
#include "vendor/core-math/f32/sincosf.h"
#include "vendor/core-math/f64/sin_pair.h"

extern "C" {
float cr_sinf(float);
float cr_tanf(float);
float cr_expf(float);
float cr_logf(float);
float cr_asinf(float);
float cr_acosf(float);
float cr_atanf(float);
float cr_atan2f(float, float);
float cr_powf(float, float);
double cr_sin(double);
double cr_cos(double);
double cr_tan(double);
double cr_asin(double);
double cr_acos(double);
double cr_atan(double);
double cr_atan2(double, double);
double cr_pow(double, double);
}

namespace hx::math::detail {

// One copy of the vendored scalar kernels. Every copy returns the same bits for every input.
struct ScalarKernels {
    bool hardware_fma;
    float (*sin_f32)(float);
    float (*cos_f32)(float);
    float (*tan_f32)(float);
    float (*exp_f32)(float);
    float (*log_f32)(float);
    float (*asin_f32)(float);
    float (*acos_f32)(float);
    float (*atan_f32)(float);
    float (*atan2_f32)(float, float);
    float (*pow_f32)(float, float);
    CogitarSinCosF32 (*sincos_f32)(float);
    double (*sin_f64)(double);
    double (*cos_f64)(double);
    double (*tan_f64)(double);
    double (*asin_f64)(double);
    double (*acos_f64)(double);
    double (*atan_f64)(double);
    double (*atan2_f64)(double, double);
    double (*pow_f64)(double, double);
    CogitarSinPairF64 (*sin_pair_f64)(double, double);
};

// The copy built at the library's level: from x86-64-v3 it is the FMA build and the only copy.
#if defined(HX_CPU_X86) && HX_X86_LEVEL >= 3
inline constexpr bool baseline_has_hardware_fma = true;
#else
inline constexpr bool baseline_has_hardware_fma = false;
#endif

inline constexpr ScalarKernels baseline_scalar_kernels{
    baseline_has_hardware_fma,
    cr_sinf, cr_cosf, cr_tanf, cr_expf, cr_logf, cr_asinf, cr_acosf, cr_atanf, cr_atan2f, cr_powf,
    hx_sincosf,
    cr_sin, cr_cos, cr_tan, cr_asin, cr_acos, cr_atan, cr_atan2, cr_pow,
    hx_sin_pair,
};

// Null when this build has no such copy or this CPU cannot run it; lets tests compare copies.
[[nodiscard]] const ScalarKernels* scalar_kernels(bool hardware_fma) noexcept;

// The copy the public functions use, chosen once from the kernel tier.
[[nodiscard]] const ScalarKernels& scalar_dispatch() noexcept;

// Starts at stubs that choose the copy on their first call, so a call never checks a guard or
// leaves the caller for a selection function; a few kernels take only 3 ns.
extern constinit std::atomic<const ScalarKernels*> active_scalar_kernels;

}

// A build with one copy calls it directly, so the call stays as cheap as before dispatch existed.
#if defined(COGITAR_HARDWARE_FMA_DISPATCH) && !defined(HX_SIMD_FORCE_SCALAR)
#define HX_SCALAR_KERNEL(name) \
    (::hx::math::detail::active_scalar_kernels.load(std::memory_order_relaxed)->name)
#else
#define HX_SCALAR_KERNEL(name) (::hx::math::detail::baseline_scalar_kernels.name)
#endif
