#pragma once

#include "cogitar/base/types.hpp"
#include "cogitar/math/geometry.hpp"
#include "cogitar/math/vec.hpp"

#include <expected>
#include <limits>
#include <span>
#include <vector>

namespace hx::math {

enum class ConvexHullError : u8 {
    too_few_points,
    non_finite_point,
    coincident_points,
    collinear_points,
    coplanar_points,
    // A plane offset or the tolerance does not fit in f32.
    out_of_range,
    // The builder could not close a 3D hull; this does not imply degenerate input.
    numerical_failure,
};

struct ConvexHullOptions {
    // When the hull would need more vertices, the points furthest out are kept and the rest
    // may lie outside it. Must be at least 4.
    u32 vertex_count_max = std::numeric_limits<u32>::max();
    // Raised to the scale-aware floor 3 * f32 epsilon * (max |x| + max |y| + max |z|),
    // which covers f32 input and output rounding. Must be finite and non-negative.
    f32 tolerance_m = 0.0f;
};

// Half-edges of one face are contiguous and run counter-clockwise seen from outside.
struct ConvexHullHalfEdge {
    u32 vertex_index;
    u32 twin_index;
    u32 next_index;
    u32 face_index;
};

struct ConvexHullFace {
    u32 first_half_edge_index;
    u32 half_edge_count;
    // Outward unit normal; every hull vertex is on or behind the plane.
    Plane plane;
};

struct ConvexHull {
    std::vector<Vec3> vertices_m;
    // Index into the input span for each hull vertex.
    std::vector<u32> point_indices;
    std::vector<ConvexHullFace> faces;
    std::vector<ConvexHullHalfEdge> half_edges;
    // The tolerance used: when the vertex limit was not reached, every input point lies at
    // most this far in front of every face plane.
    f32 tolerance_m;
    bool is_vertex_count_limited;
};

// Coplanar faces merge into convex polygons. At most 2^31 points are accepted.
[[nodiscard]] std::expected<ConvexHull, ConvexHullError> build_convex_hull(
    std::span<const Vec3> points_m, const ConvexHullOptions& options = {});

}
