#pragma once

#include "cogitar/math/vecd.hpp"

#include <span>
#include <vector>

namespace hx::math {

struct Planed {
    Vec3d normal;
    f64 distance_m;
};

struct Aabbd {
    Vec3d min_m, max_m;
};

// Closed convex solid. Face vertices in metres run counter-clockwise from outside,
// without repeating the first vertex. Shared endpoints must match exactly.
// An empty face list represents no volume.
struct ConvexPolyhedrond {
    std::vector<std::vector<Vec3d>> faces;
};

// Flat and inverted boxes give an empty hull.
[[nodiscard]] ConvexPolyhedrond box_hull(const Aabbd& bounds);

// Keep dot(normal, point_m) + distance_m <= 0. The normal need not be unit.
// A tangent cut keeps either the whole hull or no volume. Inputs must be finite.
[[nodiscard]] ConvexPolyhedrond clip_convex(ConvexPolyhedrond hull, const Planed& plane);

// One cell per site in input order. Sites outside the closed bounds and later
// exact duplicates are ignored and get empty cells. With no eligible sites the
// bounds remain unassigned. All coordinates are finite and in metres.
[[nodiscard]] std::vector<ConvexPolyhedrond> voronoi_cells(std::span<const Vec3d> points_m,
                                                          const ConvexPolyhedrond& bounds);
[[nodiscard]] std::vector<ConvexPolyhedrond> voronoi_cells(std::span<const Vec3d> points_m,
                                                          const Aabbd& bounds);

}
