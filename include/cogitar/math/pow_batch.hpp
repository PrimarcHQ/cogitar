#pragma once

#include "cogitar/base/types.hpp"
#include "cogitar/math/vec.hpp"

#include <span>

namespace hx::math {

// Each element equals the scalar pow of the same arguments, bit for bit, on every machine. Lanes
// run in the widest SIMD tier the CPU has, as the other array functions do; a lane that meets a
// special value or leaves the exponent range takes the scalar function. out may be x or y exactly
// (in place), but must not partly overlap either. HX_CHECK: the three spans have one length, and
// out either is x or y or overlaps neither.
void pow(std::span<const f64> x, std::span<const f64> y, std::span<f64> out) noexcept;
void pow(std::span<const f32> x, std::span<const f32> y, std::span<f32> out) noexcept;
[[nodiscard]] Vec4 pow(Vec4 x, Vec4 y) noexcept;

}
