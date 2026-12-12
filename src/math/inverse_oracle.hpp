#pragma once

#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/mat4x4d.hpp"

namespace hx::math::detail {

// The scalar lanes of inverse stay in the tree as the oracle for its SIMD paths.
[[nodiscard]] Mat4x4 inverse_scalar(const Mat4x4& m) noexcept;
[[nodiscard]] Mat4x4d inverse_scalar(const Mat4x4d& m) noexcept;

}
