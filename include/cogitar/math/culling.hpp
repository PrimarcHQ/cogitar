#pragma once

#include "cogitar/base/types.hpp"
#include "cogitar/math/geometry.hpp"

#include <span>

namespace hx::math {

// Frustum tests over many bounds at once. Every element gets exactly the answer the scalar
// classify(frustum, bound) gives, on every SIMD tier, so a culled list never depends on the CPU.
// All spans of a bound must have one length, and the output must have the size noted below;
// both are checked. Inputs must be finite, with radii and extents non-negative and every min at or
// below its max. The centre and extent form checks the corners it rebuilds and traps on a
// non-finite or inverted one, as the scalar classify does for an Aabb. The other forms do not
// check their values.

// One array per component, so a SIMD tier loads whole vectors.
struct SphereSoa {
    std::span<const f32> centre_x_m, centre_y_m, centre_z_m, radius_m;
};

struct AabbMinMaxSoa {
    std::span<const f32> min_x_m, min_y_m, min_z_m, max_x_m, max_y_m, max_z_m;
};

// Equal to classify(frustum, Aabb{centre - extent, centre + extent}) with the two corners
// rounded to f32, as Aabb stores them. A centre and extent that sum past the f32 range make an
// infinite corner, which traps.
struct AabbCentreExtentSoa {
    std::span<const f32> centre_x_m, centre_y_m, centre_z_m, extent_x_m, extent_y_m, extent_z_m;
};

// out.size() must equal the bound count.
void classify(const Frustum& frustum, const SphereSoa& spheres,
              std::span<FrustumRelation> out) noexcept;
void classify(const Frustum& frustum, const AabbMinMaxSoa& boxes,
              std::span<FrustumRelation> out) noexcept;
void classify(const Frustum& frustum, const AabbCentreExtentSoa& boxes,
              std::span<FrustumRelation> out) noexcept;
// The interleaved forms gather into SoA blocks first, so they cost more than the SoA forms.
void classify(const Frustum& frustum, std::span<const Sphere> spheres,
              std::span<FrustumRelation> out) noexcept;
void classify(const Frustum& frustum, std::span<const Aabb> boxes,
              std::span<FrustumRelation> out) noexcept;

// Bit i % 64 of word i / 64 is set when bound i is not outside the frustum (inside or
// intersecting). mask.size() must be (count + 63) / 64; the unused high bits are written as zero.
void visible_mask(const Frustum& frustum, const SphereSoa& spheres,
                  std::span<u64> mask) noexcept;
void visible_mask(const Frustum& frustum, const AabbMinMaxSoa& boxes,
                  std::span<u64> mask) noexcept;
void visible_mask(const Frustum& frustum, const AabbCentreExtentSoa& boxes,
                  std::span<u64> mask) noexcept;
void visible_mask(const Frustum& frustum, std::span<const Sphere> spheres,
                  std::span<u64> mask) noexcept;
void visible_mask(const Frustum& frustum, std::span<const Aabb> boxes,
                  std::span<u64> mask) noexcept;

// Writes the indices of the bounds that are not outside, in increasing order, and returns how
// many. indices.size() must be at least the bound count, which must fit in u32.
[[nodiscard]] usize visible_indices(const Frustum& frustum, const SphereSoa& spheres,
                                    std::span<u32> indices) noexcept;
[[nodiscard]] usize visible_indices(const Frustum& frustum, const AabbMinMaxSoa& boxes,
                                    std::span<u32> indices) noexcept;
[[nodiscard]] usize visible_indices(const Frustum& frustum, const AabbCentreExtentSoa& boxes,
                                    std::span<u32> indices) noexcept;
[[nodiscard]] usize visible_indices(const Frustum& frustum, std::span<const Sphere> spheres,
                                    std::span<u32> indices) noexcept;
[[nodiscard]] usize visible_indices(const Frustum& frustum, std::span<const Aabb> boxes,
                                    std::span<u32> indices) noexcept;

}
