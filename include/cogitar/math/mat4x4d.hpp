#pragma once

#include "cogitar/base/assert.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/vecd.hpp"

namespace hx::math {

struct Mat4x4d {
    Vec4d columns[4];
};

static_assert(sizeof(Mat4x4d) == 128);

inline constexpr Mat4x4d mat4x4d_identity{
    {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}};

[[nodiscard]] constexpr Vec4d operator*(const Mat4x4d& m, const Vec4d& v) noexcept {
    return m.columns[0] * v.x + m.columns[1] * v.y + m.columns[2] * v.z + m.columns[3] * v.w;
}

[[nodiscard]] constexpr Mat4x4d operator*(const Mat4x4d& a, const Mat4x4d& b) noexcept {
    return {{a * b.columns[0], a * b.columns[1], a * b.columns[2], a * b.columns[3]}};
}

[[nodiscard]] constexpr f64 element(const Mat4x4d& m, u32 row, u32 column) noexcept {
    HX_CHECK(row < 4);
    HX_CHECK(column < 4);
    const Vec4d& v = m.columns[column];
    switch (row) {
    case 0: return v.x;
    case 1: return v.y;
    case 2: return v.z;
    default: return v.w;
    }
}

[[nodiscard]] constexpr Mat4x4d transpose(const Mat4x4d& m) noexcept {
    const auto& c = m.columns;
    return {{{c[0].x, c[1].x, c[2].x, c[3].x},
             {c[0].y, c[1].y, c[2].y, c[3].y},
             {c[0].z, c[1].z, c[2].z, c[3].z},
             {c[0].w, c[1].w, c[2].w, c[3].w}}};
}

// Positions use homogeneous w=1; perspective division is the caller's responsibility.
[[nodiscard]] constexpr Vec3d transform_point(const Mat4x4d& m, const Vec3d& point_m) noexcept {
    return truncate(m * extend(point_m, 1.0));
}

[[nodiscard]] f64 determinant(const Mat4x4d& m) noexcept;
// Same cofactor and reciprocal order as f32. Asserts on a zero/nonfinite determinant or
// nonfinite result; the error is condition-dependent and has no universal ULP bound.
[[nodiscard]] Mat4x4d inverse(const Mat4x4d& m) noexcept;

[[nodiscard]] constexpr Mat4x4d to_f64(const Mat4x4& m) noexcept {
    return {{to_f64(m.columns[0]), to_f64(m.columns[1]), to_f64(m.columns[2]), to_f64(m.columns[3])}};
}

[[nodiscard]] constexpr Mat4x4 to_f32(const Mat4x4d& m) noexcept {
    return {{to_f32(m.columns[0]), to_f32(m.columns[1]), to_f32(m.columns[2]), to_f32(m.columns[3])}};
}

}
