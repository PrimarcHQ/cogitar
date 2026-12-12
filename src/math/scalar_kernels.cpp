#include "scalar_kernels.hpp"

#include "cogitar/base/cpu.hpp"

#if defined(COGITAR_HARDWARE_FMA_DISPATCH) && !defined(HX_SIMD_FORCE_SCALAR)
#define COGITAR_HAS_FMA_COPY
#endif

#if defined(COGITAR_HAS_FMA_COPY)
extern "C" {
float cogitar_fma_cr_sinf(float);
float cogitar_fma_cr_cosf(float);
float cogitar_fma_cr_tanf(float);
float cogitar_fma_cr_expf(float);
float cogitar_fma_cr_logf(float);
float cogitar_fma_cr_asinf(float);
float cogitar_fma_cr_acosf(float);
float cogitar_fma_cr_atanf(float);
float cogitar_fma_cr_atan2f(float, float);
float cogitar_fma_cr_powf(float, float);
CogitarSinCosF32 cogitar_fma_sincosf(float);
double cogitar_fma_cr_sin(double);
double cogitar_fma_cr_cos(double);
double cogitar_fma_cr_tan(double);
double cogitar_fma_cr_asin(double);
double cogitar_fma_cr_acos(double);
double cogitar_fma_cr_atan(double);
double cogitar_fma_cr_atan2(double, double);
double cogitar_fma_cr_pow(double, double);
CogitarSinPairF64 cogitar_fma_sin_pair(double, double);
}
#endif

namespace hx::math::detail {

cpu::KernelTier effective_kernel_tier() noexcept;

namespace {

#if defined(COGITAR_HAS_FMA_COPY)
constexpr ScalarKernels hardware_fma_kernels{
    true,
    cogitar_fma_cr_sinf,
    cogitar_fma_cr_cosf,
    cogitar_fma_cr_tanf,
    cogitar_fma_cr_expf,
    cogitar_fma_cr_logf,
    cogitar_fma_cr_asinf,
    cogitar_fma_cr_acosf,
    cogitar_fma_cr_atanf,
    cogitar_fma_cr_atan2f,
    cogitar_fma_cr_powf,
    cogitar_fma_sincosf,
    cogitar_fma_cr_sin,
    cogitar_fma_cr_cos,
    cogitar_fma_cr_tan,
    cogitar_fma_cr_asin,
    cogitar_fma_cr_acos,
    cogitar_fma_cr_atan,
    cogitar_fma_cr_atan2,
    cogitar_fma_cr_pow,
    cogitar_fma_sin_pair,
};

// The AVX2 tier already requires the whole x86-64-v3 level the copy is compiled for, FMA included,
// and honours a forced tier, so a tier below it keeps the baseline copy.
bool tier_runs_fma_copy(cpu::KernelTier tier) noexcept {
    return cpu::kernel_tier_rank(tier) >= cpu::kernel_tier_rank(cpu::KernelTier::avx2);
}

template <auto kernel, class Result, class... Args>
Result resolve(Args... args) {
    return (scalar_dispatch().*kernel)(args...);
}

constexpr ScalarKernels resolving_kernels{
    false,
    resolve<&ScalarKernels::sin_f32, float, float>,
    resolve<&ScalarKernels::cos_f32, float, float>,
    resolve<&ScalarKernels::tan_f32, float, float>,
    resolve<&ScalarKernels::exp_f32, float, float>,
    resolve<&ScalarKernels::log_f32, float, float>,
    resolve<&ScalarKernels::asin_f32, float, float>,
    resolve<&ScalarKernels::acos_f32, float, float>,
    resolve<&ScalarKernels::atan_f32, float, float>,
    resolve<&ScalarKernels::atan2_f32, float, float, float>,
    resolve<&ScalarKernels::pow_f32, float, float, float>,
    resolve<&ScalarKernels::sincos_f32, CogitarSinCosF32, float>,
    resolve<&ScalarKernels::sin_f64, double, double>,
    resolve<&ScalarKernels::cos_f64, double, double>,
    resolve<&ScalarKernels::tan_f64, double, double>,
    resolve<&ScalarKernels::asin_f64, double, double>,
    resolve<&ScalarKernels::acos_f64, double, double>,
    resolve<&ScalarKernels::atan_f64, double, double>,
    resolve<&ScalarKernels::atan2_f64, double, double, double>,
    resolve<&ScalarKernels::pow_f64, double, double, double>,
    resolve<&ScalarKernels::sin_pair_f64, CogitarSinPairF64, double, double>,
};
#endif

}

#if defined(COGITAR_HAS_FMA_COPY)
constinit std::atomic<const ScalarKernels*> active_scalar_kernels{&resolving_kernels};
#else
constinit std::atomic<const ScalarKernels*> active_scalar_kernels{&baseline_scalar_kernels};
#endif

const ScalarKernels* scalar_kernels(bool hardware_fma) noexcept {
    if (hardware_fma == baseline_has_hardware_fma) return &baseline_scalar_kernels;
#if defined(COGITAR_HAS_FMA_COPY)
    if (hardware_fma && cpu::kernel_tier_supported_on_host(cpu::KernelTier::avx2)) {
        return &hardware_fma_kernels;
    }
#endif
    return nullptr;
}

const ScalarKernels& scalar_dispatch() noexcept {
#if defined(COGITAR_HAS_FMA_COPY)
    static const ScalarKernels* const selected =
        tier_runs_fma_copy(effective_kernel_tier()) ? &hardware_fma_kernels : &baseline_scalar_kernels;
    // Every table is constant-initialised, so publishing the pointer needs no ordering.
    active_scalar_kernels.store(selected, std::memory_order_relaxed);
    return *selected;
#else
    return baseline_scalar_kernels;
#endif
}

}
