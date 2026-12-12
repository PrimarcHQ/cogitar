#pragma once

#include "cogitar/base/types.hpp"
#include "cogitar/math/quat.hpp"
#include "cogitar/math/vec.hpp"

namespace hx::math {

struct Mat3x4 {
    // The fixed layout is shared by SIMD and graphics code.
    Vec3 columns[4];
};

static_assert(sizeof(Mat3x4) == 48);

inline constexpr Mat3x4 mat3x4_identity{{{.x = 1, .y = 0, .z = 0},
                                         {.x = 0, .y = 1, .z = 0},
                                         {.x = 0, .y = 0, .z = 1},
                                         {.x = 0, .y = 0, .z = 0}}};

// mat3x4_from_rotation slop on accepted unit quaternions (witness: axis {0.999991, 0, 0},
// angle pi gives column length 3.6e-5 and |det - 1| 7.2e-5).
inline constexpr f32 mat3x4_from_rotation_column_slop = 8.0e-5f;

[[nodiscard]] Mat3x4 mat3x4_from_trs(Vec3 translation_m, Quat unit_rotation, Vec3 scale) noexcept;
[[nodiscard]] Mat3x4 mat3x4_from_rotation(Quat unit_rotation) noexcept;
[[nodiscard]] Quat quat_from_mat3x4(const Mat3x4& rotation_affine) noexcept;

[[nodiscard]] constexpr Vec3 transform_vector(const Mat3x4& m, Vec3 v) noexcept {
    return m.columns[0] * v.x + m.columns[1] * v.y + m.columns[2] * v.z;
}

[[nodiscard]] constexpr Vec3 transform_point(const Mat3x4& m, Vec3 p) noexcept {
    return transform_vector(m, p) + m.columns[3];
}

[[nodiscard]] constexpr Mat3x4 operator*(const Mat3x4& a, const Mat3x4& b) noexcept {
    return Mat3x4{{transform_vector(a, b.columns[0]), transform_vector(a, b.columns[1]),
                   transform_vector(a, b.columns[2]), transform_point(a, b.columns[3])}};
}

[[nodiscard]] constexpr f32 determinant(const Mat3x4& m) noexcept {
    return dot(m.columns[0], cross(m.columns[1], m.columns[2]));
}

// Cofactors times one reciprocal of the determinant. The error grows with the condition number and
// has no fixed bound: over the tests' 10^5 TRS samples (scale 0.5 to 2) the worst of the twelve
// returned elements measured 6.59 * 2^-24 of the largest exact one. Traps unless determinant(m) is
// finite and non-zero, and unless the result is finite, so an input whose 1/det overflows traps
// even when its inverse is representable.
[[nodiscard]] Mat3x4 inverse(const Mat3x4& m) noexcept;

}
