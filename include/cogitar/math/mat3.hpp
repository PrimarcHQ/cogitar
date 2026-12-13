#pragma once

#include "cogitar/math/transform.hpp"

#include <optional>

namespace hx::math {

struct Mat3 {
    Vec3 columns[3];
};

struct Mat3d {
    Vec3d columns[3];
};

using Mat3f = Mat3;

struct Eigen3 {
    Vec3 values;
    Mat3 vectors;
};

struct Eigen3d {
    Vec3d values;
    Mat3d vectors;
};

// Upper triangle only. Columns form a right-handed basis in descending eigenvalue order.
[[nodiscard]] Eigen3 eigen_symmetric(const Mat3f& m) noexcept;
[[nodiscard]] Eigen3d eigen_symmetric(const Mat3d& m) noexcept;

static_assert(sizeof(Mat3) == 36 && sizeof(Mat3d) == 72);

inline constexpr Mat3 mat3_identity{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
inline constexpr Mat3d mat3d_identity{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};

[[nodiscard]] constexpr Mat3 linear(const Mat3x4& m) noexcept {
    return {{m.columns[0], m.columns[1], m.columns[2]}};
}

[[nodiscard]] constexpr Mat3d linear(const Mat3x4d& m) noexcept {
    return {{m.columns[0], m.columns[1], m.columns[2]}};
}

[[nodiscard]] constexpr Mat3x4 mat3x4_from(const Mat3& m, Vec3 translation_m) noexcept {
    return {{m.columns[0], m.columns[1], m.columns[2], translation_m}};
}

[[nodiscard]] constexpr Mat3x4d mat3x4_from(const Mat3d& m, Vec3d translation_m) noexcept {
    return {{m.columns[0], m.columns[1], m.columns[2], translation_m}};
}

[[nodiscard]] constexpr Vec3 operator*(const Mat3& m, Vec3 v) noexcept {
    return transform_vector(mat3x4_from(m, {}), v);
}

[[nodiscard]] constexpr Vec3d operator*(const Mat3d& m, Vec3d v) noexcept {
    return transform_vector(mat3x4_from(m, {}), v);
}

[[nodiscard]] constexpr Mat3 operator*(const Mat3& a, const Mat3& b) noexcept {
    return {{a * b.columns[0], a * b.columns[1], a * b.columns[2]}};
}

[[nodiscard]] constexpr Mat3d operator*(const Mat3d& a, const Mat3d& b) noexcept {
    return {{a * b.columns[0], a * b.columns[1], a * b.columns[2]}};
}

[[nodiscard]] constexpr Mat3 transpose(const Mat3& m) noexcept {
    const auto& [a, b, c] = m.columns;
    return {{{a.x, b.x, c.x}, {a.y, b.y, c.y}, {a.z, b.z, c.z}}};
}

[[nodiscard]] constexpr Mat3d transpose(const Mat3d& m) noexcept {
    const auto& [a, b, c] = m.columns;
    return {{{a.x, b.x, c.x}, {a.y, b.y, c.y}, {a.z, b.z, c.z}}};
}

[[nodiscard]] constexpr f32 determinant(const Mat3& m) noexcept {
    return determinant(mat3x4_from(m, {}));
}

[[nodiscard]] constexpr f64 determinant(const Mat3d& m) noexcept {
    // Mat3x4d has no determinant overload to delegate to.
    return dot(m.columns[0], cross(m.columns[1], m.columns[2]));
}

[[nodiscard]] Mat3 inverse(const Mat3& m) noexcept;
[[nodiscard]] Mat3d inverse(const Mat3d& m) noexcept;
[[nodiscard]] std::optional<Mat3> try_inverse(const Mat3& m) noexcept;
[[nodiscard]] std::optional<Mat3d> try_inverse(const Mat3d& m) noexcept;

[[nodiscard]] inline Mat3 inverse_transpose(const Mat3& m) noexcept {
    return transpose(inverse(m));
}

[[nodiscard]] inline Mat3d inverse_transpose(const Mat3d& m) noexcept {
    return transpose(inverse(m));
}

[[nodiscard]] inline Mat3 mat3_from_rotation(Quat unit_rotation) noexcept {
    return linear(mat3x4_from_rotation(unit_rotation));
}

[[nodiscard]] inline Mat3d mat3_from_rotation(Quatd unit_rotation) noexcept {
    return linear(to_mat3x4(Transformd{.rotation = unit_rotation}));
}

[[nodiscard]] inline Quat quat_from_mat3(const Mat3& rotation) noexcept {
    return quat_from_mat3x4(mat3x4_from(rotation, {}));
}

[[nodiscard]] inline Quatd quat_from_mat3(const Mat3d& rotation) noexcept {
    const auto& [a, b, c] = rotation.columns;
    HX_ASSERT(std::fabs(length(a) - 1) <= unit_quatd_tolerance);
    HX_ASSERT(std::fabs(length(b) - 1) <= unit_quatd_tolerance);
    HX_ASSERT(std::fabs(length(c) - 1) <= unit_quatd_tolerance);
    HX_ASSERT(std::fabs(dot(a, b)) <= unit_quatd_tolerance);
    HX_ASSERT(std::fabs(dot(b, c)) <= unit_quatd_tolerance);
    HX_ASSERT(std::fabs(dot(c, a)) <= unit_quatd_tolerance);
    HX_ASSERT(std::fabs(determinant(rotation) - 1) <= unit_quatd_tolerance);
    return detail::trs_basis_quat(rotation.columns);
}

}
