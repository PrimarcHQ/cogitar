#pragma once

#include "cogitar/base/types.hpp"
#include "cogitar/math/mat3x4.hpp"
#include "cogitar/math/quat.hpp"
#include "cogitar/math/vec.hpp"

#include <span>

namespace hx::math {

struct SkinInfluences {
    u16 joints[4];
    f32 weights[4];
};

struct SkinDirections {
    Vec3 normal;
    Vec3 tangent;
};

// Blend each matrix coefficient left to right in slot order (no FMA), then apply the matrix.
// Bitwise replay assumes the IEEE environment and finite operands and intermediate results.
// Weights must be in [0, 1] and are used as supplied, even if their sum is not 1. Pad unused
// slots with zero weights and valid indices. Every index is checked, including unused slots.
// One influence record per position. Positions may be transformed in place; all other
// overlap with the output (including partial position overlap) traps.
void skin_positions(std::span<const Mat3x4> palette, std::span<const SkinInfluences> influences,
                    std::span<const Vec3> positions_m, std::span<Vec3> out_m) noexcept;

// Normals and tangents use the blended linear part, not the inverse transpose. This is
// the usual approximation for rigid joint palettes; non-uniform scale is not supported.
// Results are not normalized or orthogonalized; tangent handedness stays with the caller.
// One direction pair per position. Exact in-place operation is allowed independently for
// each stream; partial and cross-stream output overlap trap.
void skin_vertices(std::span<const Mat3x4> palette, std::span<const SkinInfluences> influences,
                   std::span<const Vec3> positions_m, std::span<Vec3> out_m,
                   std::span<const SkinDirections> directions,
                   std::span<SkinDirections> out_directions) noexcept;

struct DualQuat {
    Quat real;
    Quat dual_m;
};

// A rigid joint has a finite unit rotation and finite translation. The matrix overload
// requires a proper orthonormal linear part: scale, shear and reflections are unsupported.
[[nodiscard]] DualQuat dual_quat_from_rigid(Quat unit_rotation, Vec3 translation_m) noexcept;
[[nodiscard]] DualQuat dual_quat_from_rigid(const Mat3x4& rigid) noexcept;

// Uses the same span, alias, joint and weight rules as LBS. The palette must contain rigid
// pairs as made by dual_quat_from_rigid (negating both halves is also valid).
// The first positive-weight joint is the hemisphere pivot. Flip both halves when the real
// dot is negative. At exactly zero dot, match the signs of the first nonzero components
// in x/y/z/w order. Blend each component in slot order, without rescaling the input weights.
// Scale both sums by 1 / sqrt(dot(real, real)), using exact sqrt/division, not estimates.
// A subnormal or zero squared norm retries the blend in f64 so tiny weights are not lost.
// A zero blend in that precision (including all-zero weights) leaves the vertex unchanged.
// The dual component parallel to the real part cannot contribute to translation, so it
// need not be projected out. Normals and tangents use only rotation, with no renormalization.
// All tiers follow the scalar order without FMA; replay assumes the IEEE environment and
// finite inputs and intermediates.
void skin_positions_dqs(std::span<const DualQuat> palette,
                        std::span<const SkinInfluences> influences,
                        std::span<const Vec3> positions_m, std::span<Vec3> out_m) noexcept;

void skin_vertices_dqs(std::span<const DualQuat> palette,
                       std::span<const SkinInfluences> influences,
                       std::span<const Vec3> positions_m, std::span<Vec3> out_m,
                       std::span<const SkinDirections> directions,
                       std::span<SkinDirections> out_directions) noexcept;

}
