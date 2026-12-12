#pragma once

#include "cogitar/base/types.hpp"
#include "cogitar/math/mat4x4.hpp"

#include <array>

namespace hx::test {

inline constexpr usize matrix_block_size = 64;
using MatrixBlock = std::array<math::Mat4x4, matrix_block_size>;
using MatrixBlockKernel = void (*)(MatrixBlock&, const MatrixBlock&, const MatrixBlock&) noexcept;

void matrix_block_scalar(MatrixBlock&, const MatrixBlock&, const MatrixBlock&) noexcept;
void matrix_block_simulation(MatrixBlock&, const MatrixBlock&, const MatrixBlock&) noexcept;
void matrix_block_fast(MatrixBlock&, const MatrixBlock&, const MatrixBlock&) noexcept;

}
