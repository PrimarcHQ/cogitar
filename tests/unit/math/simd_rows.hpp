#pragma once

#include "cogitar/base/cpu.hpp"
#include "cogitar/base/types.hpp"
#include "hx/core/simd/dispatch.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/quat.hpp"
#include "cogitar/math/simd_half.hpp"
#include "cogitar/math/simd_vectors.hpp"
#include "cogitar/math/vec.hpp"

namespace hx::test::simd_values {

template <class T, class L = T, class R = T>
using Binary = void (*)(T*, const L*, const R*, usize) noexcept;

template <class T, class S>
using Unary = void (*)(T*, const S*, usize) noexcept;

struct Functions {
    Binary<math::Mat4x4> mat = nullptr;
    Binary<math::Vec4, math::Mat4x4> vec = nullptr;
    Binary<math::Quat> quat = nullptr;
    Binary<math::Vec4> min = nullptr;
    Binary<math::Vec4> max = nullptr;
    Binary<simd::UVec4> add_u32 = nullptr;
    Unary<simd::Half8, simd::Float8> narrow = nullptr;
    Unary<simd::Float8, simd::Half8> widen = nullptr;
    math::Vec4 (*fma)(math::Vec4, math::Vec4, math::Vec4) noexcept = nullptr;
};

using ReadFunctions = const Functions* (*)() noexcept;

[[nodiscard]] simd::KernelRows<ReadFunctions> rows() noexcept;
[[nodiscard]] const Functions* force(cpu::KernelTier tier, simd::Fma fma) noexcept;

using BatchTick = void (*)(u32*, usize) noexcept;
extern constinit const simd::KernelRows<BatchTick> batch_tick_rows;

}
