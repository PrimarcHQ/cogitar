#pragma once

#include "cogitar/base/types.hpp"
#include "cogitar/math/vec.hpp"
#include "cogitar/math/vecd.hpp"

#include <span>
#include <vector>

namespace hx::math {

// 2D triangulation for terrain, navigation meshes, UI, decals and level tools. Coordinates are in
// metres, +Y up, so every output triangle runs counter-clockwise. Bad input never asserts or
// crashes: it returns a status and leaves the output arrays empty.
enum class TriangulationStatus : u8 {
    ok,
    too_few_points,
    // A NaN, an infinity, or a magnitude above max_triangulation_coordinate_m.
    non_finite_coordinate,
    duplicate_points,
    // Every point lies on one line, so no triangle exists.
    collinear_points,
    // A constraint index is out of range, or both ends are the same point.
    invalid_constraint,
    // Two constraints cross at a point that is not a shared input point.
    constraints_cross,
    // A ring has fewer than 3 vertices, or the ring sizes do not add up to the vertex count.
    invalid_ring,
    // The polygon has no area, or the outline is too tangled to clip.
    degenerate_polygon,
    internal_failure,
};

// The exact predicates stay exact while every product of two coordinates stays a normal number, so
// larger values are rejected up front and tiny non-zero values are the caller's concern.
inline constexpr f64 max_triangulation_coordinate_m = 1e100;

inline constexpr u32 no_halfedge = 0xffffffffu;

// Exact-sign predicates (Shewchuk's adaptive method, here a filter plus expansion arithmetic).
// orient2d is positive when a, b, c turn counter-clockwise, negative when clockwise, zero when
// collinear. incircle is positive when d is strictly inside the circle through a, b, c, which must
// be counter-clockwise. Only the sign of the result is meaningful.
[[nodiscard]] f64 orient2d(Vec2d a, Vec2d b, Vec2d c) noexcept;
[[nodiscard]] f64 incircle(Vec2d a, Vec2d b, Vec2d c, Vec2d d) noexcept;

struct Edge2 {
    u32 a, b;
};

// triangles holds three point indices per triangle. Halfedge h is the edge from triangles[h] to
// triangles[next(h)], where next stays in the same triangle (h - h % 3 + (h + 1) % 3);
// halfedges[h] is the opposite halfedge in the neighbouring triangle, or no_halfedge on the hull.
// hull lists the boundary points counter-clockwise, including points that sit on a hull edge, so a
// valid result has 2n - 2 - hull.size() triangles.
struct Triangulation {
    TriangulationStatus status = TriangulationStatus::ok;
    std::vector<u32> triangles;
    std::vector<u32> halfedges;
    std::vector<u32> hull;
};

// Delaunay triangulation, or the constrained Delaunay triangulation when constraints are given:
// each constraint segment, a pair of point indices, appears as a chain of edges. A constraint that
// passes exactly through other points is split at them. Repeated and overlapping constraints are
// fine; constraints that cross give constraints_cross. Cocircular points leave the choice of
// diagonal open. Predicates are exact, so near-degenerate sets give a valid triangulation.
[[nodiscard]] Triangulation delaunay_triangulate(std::span<const Vec2d> points_m,
                                                 std::span<const Edge2> constraints = {});
[[nodiscard]] Triangulation delaunay_triangulate(std::span<const Vec2> points_m,
                                                 std::span<const Edge2> constraints = {});

struct PolygonTriangulation {
    TriangulationStatus status = TriangulationStatus::ok;
    // Three indices per triangle into the input vertices, counter-clockwise.
    std::vector<u32> triangles;
};

// Ear clipping of a polygon with holes. ring_sizes splits the vertices into consecutive rings: the
// first is the outline and every later ring is a hole. Winding of each ring does not matter.
// Rings may touch themselves or each other at points; crossing edges give an unspecified but
// crash-free result. Cost is quadratic in the vertex count in the worst case.
[[nodiscard]] PolygonTriangulation triangulate_polygon(std::span<const Vec2d> vertices_m,
                                                       std::span<const u32> ring_sizes);
[[nodiscard]] PolygonTriangulation triangulate_polygon(std::span<const Vec2> vertices_m,
                                                       std::span<const u32> ring_sizes);

}
