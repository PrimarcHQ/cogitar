#include "perf_matrix_dispatch_rows.hpp"

#include "cogitar/math/dispatch.hpp"

namespace hx::test {

void matrix_block_scalar(MatrixBlock& out, const MatrixBlock& a, const MatrixBlock& b) noexcept {
    for (usize i = 0; i < matrix_block_size; ++i) {
        out[i] = a[i] * b[i];
    }
}

void matrix_block_simulation(MatrixBlock& out, const MatrixBlock& a,
                             const MatrixBlock& b) noexcept {
    for (usize i = 0; i < matrix_block_size; ++i) {
        out[i] = math::multiply_dispatched(a[i], b[i], math::Determinism::simulation);
    }
}

void matrix_block_fast(MatrixBlock& out, const MatrixBlock& a, const MatrixBlock& b) noexcept {
    for (usize i = 0; i < matrix_block_size; ++i) {
        out[i] = math::multiply_dispatched(a[i], b[i], math::Determinism::fast);
    }
}

}
