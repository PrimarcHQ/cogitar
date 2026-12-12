#pragma once

#include "cogitar/base/types.hpp"
#include "cogitar/math/vec.hpp"

#include <array>

namespace hx::test::fp {

using math::Vec4;
using Results = std::array<Vec4, 7>;

[[nodiscard]] Results scalar(Vec4 a, Vec4 b, Vec4 c) noexcept;
[[nodiscard]] Vec4 scalar_fused(Vec4 a, Vec4 b, Vec4 c) noexcept;
[[nodiscard]] f32 contraction_witness(f32 a, f32 b, f32 c) noexcept;

}
