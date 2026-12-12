#pragma once

#include "cogitar/base/types.hpp"
#include "cogitar/math/mat3x4.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/vec.hpp"

#include <span>

namespace hx::math {

struct ConstVec3Soa {
    std::span<const f32> x, y, z;
};

struct Vec3Soa {
    std::span<f32> x, y, z;
};

// Simulation order only: three products summed left to right, then translation for points.
// Bitwise replay assumes the IEEE environment and finite operands and intermediate results.
// Mat4x4 uses the top three rows only; there is no perspective divide.
// All spans must have equal lengths. An output may alias its matching input exactly; it must
// otherwise be disjoint from all inputs and other outputs. Violations trap.
void transform_points(const Mat3x4&, const ConstVec3Soa& in, const Vec3Soa& out) noexcept;
void transform_points(const Mat4x4&, const ConstVec3Soa& in, const Vec3Soa& out) noexcept;
void transform_vectors(const Mat3x4&, const ConstVec3Soa& in, const Vec3Soa& out) noexcept;
void transform_vectors(const Mat4x4&, const ConstVec3Soa& in, const Vec3Soa& out) noexcept;

void transform_points(const Mat3x4&, std::span<const Vec3> in, std::span<Vec3> out) noexcept;
void transform_points(const Mat4x4&, std::span<const Vec3> in, std::span<Vec3> out) noexcept;
void transform_vectors(const Mat3x4&, std::span<const Vec3> in, std::span<Vec3> out) noexcept;
void transform_vectors(const Mat4x4&, std::span<const Vec3> in, std::span<Vec3> out) noexcept;

// Computes parent[i] * local[i] independently with the same replay contract. Out may be either
// input exactly, but may not partly overlap either. All spans must have equal lengths; violations
// trap.
void compose_transforms(std::span<const Mat3x4> parent, std::span<const Mat3x4> local,
                        std::span<Mat3x4> out) noexcept;
void compose_transforms(std::span<const Mat4x4> parent, std::span<const Mat4x4> local,
                        std::span<Mat4x4> out) noexcept;

}
