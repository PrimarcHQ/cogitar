#pragma once

#include "cogitar/base/types.hpp"
#include "cogitar/math/geometry.hpp"
#include "cogitar/math/vec.hpp"

#include <cstddef>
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
[[nodiscard]] std::expected<ConvexHull, ConvexHullError>
build_convex_hull(std::span<const Vec3> points_m, const ConvexHullOptions& options = {});

enum class ConvexHullIntoError : u8 {
    too_few_points,
    non_finite_point,
    coincident_points,
    collinear_points,
    coplanar_points,
    // A plane offset or the tolerance does not fit in f32.
    out_of_range,
    // The builder could not close a 3D hull; this does not imply degenerate input.
    numerical_failure,
    scratch_exhausted,
    output_too_small,
};

// Caller-memory pattern: <operation>_sizes, build_<operation>_into and an IntoError
// ending in scratch_exhausted and output_too_small. All sizes are zero below four points.
struct ConvexHullSizes {
    usize vertex_count_max;
    usize face_count_max;
    usize half_edge_count_max;
    usize scratch_bytes_base;
    usize scratch_bytes_per_vertex;
    usize scratch_bytes;
    usize scratch_alignment;
};

// Output estimates use Euler's formula for a closed sphere. Scratch covers both the
// old and new faces during growth, but degenerate topology can exhaust a pool.
[[nodiscard]] ConvexHullSizes convex_hull_sizes(usize point_count,
                                                const ConvexHullOptions& options = {}) noexcept;

struct ConvexHullSpans {
    std::span<Vec3> vertices_m;
    std::span<u32> point_indices; // Leave empty to omit the input map.
    std::span<ConvexHullFace> faces;
    std::span<ConvexHullHalfEdge> half_edges;
};

struct ConvexHullCounts {
    u32 vertex_count, face_count, half_edge_count;
    f32 tolerance_m;
    bool is_vertex_count_limited;
};

// No heap allocation. Use disjoint spans; output need only fit the final hull and
// is unspecified on error. Scratch need not be initialized. Its start must satisfy
// scratch_alignment (at most alignof(std::max_align_t)); no alignment slack is included.
// For a smaller budget use scratch_bytes_base + scratch_bytes_per_vertex * estimate.
// Below four slots the build cannot start. For identical inputs and byte counts,
// exhaustion is independent of address and CPU tier. On scratch_exhausted retry with
// scratch_bytes; beyond that size no pool grows, so further retries cannot help.
[[nodiscard]] std::expected<ConvexHullCounts, ConvexHullIntoError>
build_convex_hull_into(std::span<const Vec3> points_m, const ConvexHullSpans& output,
                       std::span<std::byte> scratch, const ConvexHullOptions& options = {});

}
