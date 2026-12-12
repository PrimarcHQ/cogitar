#include "fast_f32_kernels.h"

#include "cogitar/base/assert.hpp"
#include "cogitar/base/cpu.hpp"
#include "cogitar/math/fast_transcendental.hpp"

#include <cstdint>

namespace hx::math::detail {
cpu::KernelTier effective_kernel_tier() noexcept;
}

namespace hx::math::fast {
namespace f32_fallback {

#define HX_FAST_FALLBACK(prefix, name) \
    f32 name(f32 x) noexcept { return prefix##name(x); }
#define HX_FAST_PAIR_FALLBACK(prefix, name) \
    f32 name(f32 x, f32 y) noexcept { return prefix##name(x, y); }
HX_FAST_UNARY(HX_FAST_FALLBACK, cogitar_fast_scalar_)
HX_FAST_BINARY(HX_FAST_PAIR_FALLBACK, cogitar_fast_scalar_)
#undef HX_FAST_FALLBACK
#undef HX_FAST_PAIR_FALLBACK

}

namespace detail {
namespace {

struct Kernels {
    cpu::KernelTier tier;
#define HX_FAST_FIELD(prefix, name) CogitarBatchF32* name;
#define HX_FAST_PAIR_FIELD(prefix, name) CogitarBatch2F32* name;
    HX_FAST_UNARY(HX_FAST_FIELD, cogitar_fast_scalar_)
    HX_FAST_BINARY(HX_FAST_PAIR_FIELD, cogitar_fast_scalar_)
#undef HX_FAST_FIELD
#undef HX_FAST_PAIR_FIELD
};

template <float (*scalar)(float)>
void scalar_span(const float* in, float* out, usize count) {
    for (usize i = 0; i < count; ++i) out[i] = scalar(in[i]);
}

template <float (*scalar)(float, float)>
void scalar_pair(const float* a, const float* b, float* out, usize count) {
    for (usize i = 0; i < count; ++i) out[i] = scalar(a[i], b[i]);
}

#define HX_FAST_BIND_SCALAR(prefix, name) scalar_span<prefix##name>,
#define HX_FAST_BIND_PAIR(prefix, name) scalar_pair<prefix##name>,
constexpr Kernels scalar_kernels{cpu::KernelTier::scalar,
    HX_FAST_UNARY(HX_FAST_BIND_SCALAR, cogitar_fast_scalar_)
    HX_FAST_BINARY(HX_FAST_BIND_PAIR, cogitar_fast_scalar_)};
#undef HX_FAST_BIND_SCALAR
#undef HX_FAST_BIND_PAIR

#define HX_FAST_BIND(prefix, name) prefix##name,
#define HX_FAST_TABLE(tier, prefix) \
    Kernels{cpu::KernelTier::tier, HX_FAST_UNARY(HX_FAST_BIND, prefix) \
                                  HX_FAST_BINARY(HX_FAST_BIND, prefix)}
#if !defined(HX_SIMD_FORCE_SCALAR) && defined(HX_CPU_X86)
constexpr Kernels sse_kernels = HX_FAST_TABLE(sse4_2, cogitar_fast_v2_);
constexpr Kernels avx2_kernels = HX_FAST_TABLE(avx2, cogitar_fast_v3_);
constexpr Kernels avx512_kernels = HX_FAST_TABLE(avx512, cogitar_fast_v4_);
#elif !defined(HX_SIMD_FORCE_SCALAR)
constexpr Kernels neon_kernels = HX_FAST_TABLE(neon, cogitar_fast_neon_);
#endif
#undef HX_FAST_TABLE
#undef HX_FAST_BIND

const Kernels* compiled_kernels(cpu::KernelTier tier) noexcept {
    using enum cpu::KernelTier;
    switch (tier) {
    case scalar: return &scalar_kernels;
#if !defined(HX_SIMD_FORCE_SCALAR) && defined(HX_CPU_X86)
    case sse4_2: return &sse_kernels;
    case avx2: return &avx2_kernels;
    case avx512: return &avx512_kernels;
#elif !defined(HX_SIMD_FORCE_SCALAR)
    case neon: return &neon_kernels;
#endif
    default: return nullptr;
    }
}

const Kernels& selected_kernels() noexcept {
    static const Kernels* const selected = [] {
        const Kernels* table = compiled_kernels(hx::math::detail::effective_kernel_tier());
        return table ? table : &scalar_kernels;
    }();
    return *selected;
}

void check_spans(std::span<const f32> in, std::span<f32> out) noexcept {
    HX_ASSERT(in.size() == out.size());
    const auto source = reinterpret_cast<std::uintptr_t>(in.data());
    const auto target = reinterpret_cast<std::uintptr_t>(out.data());
    const auto distance = source < target ? target - source : source - target;
    HX_ASSERT(source == target || in.size_bytes() <= distance);
}

}
}

#define HX_FAST_API(prefix, name) \
    void name(std::span<const f32> in, std::span<f32> out) noexcept { \
        detail::check_spans(in, out); \
        detail::selected_kernels().name(in.data(), out.data(), in.size()); \
    }
#define HX_FAST_PAIR_API(prefix, name) \
    void name(std::span<const f32> a, std::span<const f32> b, std::span<f32> out) noexcept { \
        detail::check_spans(a, out); \
        detail::check_spans(b, out); \
        detail::selected_kernels().name(a.data(), b.data(), out.data(), out.size()); \
    }
HX_FAST_UNARY(HX_FAST_API, cogitar_fast_scalar_)
HX_FAST_BINARY(HX_FAST_PAIR_API, cogitar_fast_scalar_)
#undef HX_FAST_API
#undef HX_FAST_PAIR_API

}
