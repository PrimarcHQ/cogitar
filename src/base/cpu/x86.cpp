#include "cogitar/base/assert.hpp"
#include "cogitar/base/cpu.hpp"
#include "cogitar/base/types.hpp"
#include "tsc_leaf.hpp"
#include "x86_cpuid.hpp"

#include <immintrin.h>

#include <optional>

namespace hx::cpu {

u64 ticks() noexcept {
    return __rdtsc();
}

std::optional<u64> stated_ticks_per_s() noexcept {
    constexpr u32 leaf_tsc_crystal = 0x15u;
    const auto r = detail::query(detail::maximum_leaf(0), leaf_tsc_crystal);
    return detail::decode_tsc_leaf({r.eax, r.ebx, r.ecx});
}

void pause() noexcept {
    _mm_pause();
}

FpControl fp_control() noexcept {
    return _mm_getcsr();
}

// Writes to reserved MXCSR bits fault.
constexpr FpControl mxcsr_writable_mask = 0xFFFFu;

ScopedFpControl::ScopedFpControl(FpControl value, FpControl mask) noexcept : saved_(fp_control()) {
    HX_CHECK((mask & ~mxcsr_writable_mask) == 0);
    HX_CHECK((value & ~mask) == 0);
    _mm_setcsr(static_cast<u32>((saved_ & ~mask) | value));
}

ScopedFpControl::~ScopedFpControl() {
    HX_ASSERT((saved_ & ~mxcsr_writable_mask) == 0);
    _mm_setcsr(static_cast<u32>(saved_));
}

ScopedNonSimulationFlush::ScopedNonSimulationFlush() noexcept
    : control_(_MM_FLUSH_ZERO_ON | _MM_DENORMALS_ZERO_ON,
               _MM_FLUSH_ZERO_MASK | _MM_DENORMALS_ZERO_MASK) {}

ScopedFpExceptionMask::ScopedFpExceptionMask() noexcept
    : control_(_MM_MASK_INVALID | _MM_MASK_DIV_ZERO | _MM_MASK_OVERFLOW,
               _MM_MASK_INVALID | _MM_MASK_DIV_ZERO | _MM_MASK_OVERFLOW) {}

}
