#pragma once

#include "cogitar/base/config.hpp"
#include "cogitar/base/cpu.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/vec.hpp"

#if defined(HX_CPU_ARM)
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif

#include <array>
#include <bit>

// Compare native arithmetic without changing the scalar reference.
namespace hx::test::fp {

using math::Vec4;
using Lanes = std::array<f32, 4>;

#if defined(HX_CPU_ARM)
using Packed = float32x4_t;

inline Vec4 lanes(Packed v) noexcept {
    Lanes out{};
    vst1q_f32(out.data(), v);
    return std::bit_cast<Vec4>(out);
}

inline Packed pack(Vec4 v) noexcept {
    return vld1q_f32(std::bit_cast<Lanes>(v).data());
}

inline std::array<Vec4, 7> packed(Vec4 a, Vec4 b, Vec4 c) noexcept {
    const Packed x = pack(a);
    const Packed y = pack(b);
    const Packed product = vmulq_f32(x, y);
    return {lanes(vaddq_f32(x, y)),
            lanes(vsubq_f32(x, y)),
            lanes(product),
            lanes(vdivq_f32(x, y)),
            lanes(vbslq_f32(vcltq_f32(y, x), y, x)),
            lanes(vbslq_f32(vcltq_f32(x, y), y, x)),
            lanes(vaddq_f32(product, pack(c)))};
}

inline Vec4 packed_fused(Vec4 a, Vec4 b, Vec4 c) noexcept {
    return lanes(vfmaq_f32(pack(c), pack(a), pack(b)));
}

inline bool has_packed_fma() noexcept {
    return true;
}
#else
using Packed = __m128;

inline Vec4 lanes(Packed v) noexcept {
    Lanes out{};
    _mm_storeu_ps(out.data(), v);
    return std::bit_cast<Vec4>(out);
}

inline Packed pack(Vec4 v) noexcept {
    return _mm_loadu_ps(std::bit_cast<Lanes>(v).data());
}

inline std::array<Vec4, 7> packed(Vec4 a, Vec4 b, Vec4 c) noexcept {
    const Packed x = pack(a);
    const Packed y = pack(b);
    const Packed product = _mm_mul_ps(x, y);
    return {lanes(_mm_add_ps(x, y)),
            lanes(_mm_sub_ps(x, y)),
            lanes(product),
            lanes(_mm_div_ps(x, y)),
            lanes(_mm_min_ps(y, x)),
            lanes(_mm_max_ps(y, x)),
            lanes(_mm_add_ps(product, pack(c)))};
}

#if defined(HX_COMPILER_MSVC)
Vec4 packed_fused(Vec4 a, Vec4 b, Vec4 c) noexcept;
#else
HX_TARGET("avx,fma") inline Vec4 packed_fused(Vec4 a, Vec4 b, Vec4 c) noexcept {
    return lanes(_mm_fmadd_ps(pack(a), pack(b), pack(c)));
}
#endif

inline bool has_packed_fma() noexcept {
    const cpu::FeatureSet available = cpu::features();
#if defined(HX_COMPILER_MSVC)
    return cpu::best_kernel_tier(available) >= cpu::KernelTier::avx2;
#else
    return available.has(cpu::Feature::avx) && available.has(cpu::Feature::fma);
#endif
}
#endif

}
