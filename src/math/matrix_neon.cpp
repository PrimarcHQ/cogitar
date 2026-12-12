#include "cogitar/math/mat4x4.hpp"

#include "cogitar/base/compiler.h"

#include <arm_neon.h>

namespace hx::math::detail {

Mat4x4 matrix_neon_fused(const Mat4x4& a, const Mat4x4& b) noexcept {
    const auto c0 = vld1q_f32(&a.columns[0].x);
    const auto c1 = vld1q_f32(&a.columns[1].x);
    const auto c2 = vld1q_f32(&a.columns[2].x);
    const auto c3 = vld1q_f32(&a.columns[3].x);
    Mat4x4 result{};
    for (usize col = 0; col < 4; ++col) {
        const auto bc = vld1q_f32(&b.columns[col].x);
        auto acc = vmulq_laneq_f32(c0, bc, 0);
        acc = vfmaq_laneq_f32(acc, c1, bc, 1);
        acc = vfmaq_laneq_f32(acc, c2, bc, 2);
        acc = vfmaq_laneq_f32(acc, c3, bc, 3);
        vst1q_f32(&result.columns[col].x, acc);
    }
    return result;
}

}
