#include "simd_rows.hpp"

#include "cogitar/base/cpu.hpp"
#include "cogitar/base/types.hpp"
#include "hx/core/simd/dispatch.hpp"

namespace hx::test::simd_values {
namespace {

void tick_batch(u32* counter, usize count) noexcept {
    *counter += static_cast<u32>(count);
}

}

constinit const simd::KernelRows<BatchTick> batch_tick_rows{{{tick_batch, nullptr}}};

namespace scalar_values {
const Functions* plain() noexcept;
}

#if !defined(HX_SIMD_FORCE_SCALAR)
namespace sse4_2_values {
const Functions* plain() noexcept;
}

namespace avx2_values {
const Functions* plain() noexcept;
const Functions* fused() noexcept;
}

namespace avx512_values {
const Functions* plain() noexcept;
const Functions* fused() noexcept;
}
#endif

simd::KernelRows<ReadFunctions> rows() noexcept {
    return {{{scalar_values::plain, nullptr},
#if !defined(HX_SIMD_FORCE_SCALAR)
             {sse4_2_values::plain, nullptr},
             {avx2_values::plain, avx2_values::fused},
             {avx512_values::plain, avx512_values::fused},
#endif
             {nullptr, nullptr}}};
}

const Functions* force(cpu::KernelTier tier, simd::Fma fma) noexcept {
    const auto read = simd::detail::row(rows(), tier, fma);
    if (read == nullptr) return nullptr;
    // Check the advertised ISA before entering an optional kernel.
    if (tier > cpu::best_kernel_tier(cpu::features())) return nullptr;
    return read();
}

}
