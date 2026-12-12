// Adapted from Jolt Physics ConvexHullBuilder (commit 6c9f691), MIT; see THIRD_PARTY_NOTICES.md.
#include "cogitar/math/convex_hull.hpp"

#include "cogitar/base/assert.hpp"
#include "cogitar/math/vecd.hpp"
#include "convex_hull_builder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>
#include <span>
#include <vector>

namespace hx::math::hull_detail {
namespace {

constexpr f64 f32_max = static_cast<f64>(std::numeric_limits<f32>::max());

// Callers check the range first: converting a larger double to float is undefined.
f32 round_up_to_f32(f64 value) noexcept {
    HX_ASSERT(std::abs(value) <= f32_max);
    const f32 rounded = static_cast<f32>(value);
    if (static_cast<f64>(rounded) >= value) return rounded;
    return std::nextafter(rounded, std::numeric_limits<f32>::infinity());
}

// Merges tilt planes and repairs drop vertices, so no bookkeeping during the build can promise
// enclosure. Each output plane is instead pushed over the support of every point that is not a
// hull vertex; bounds over runs of points skip the runs that cannot reach the plane.
class PointTree {
public:
    explicit PointTree(std::vector<Vec3d> points_m) : sorted_m_(std::move(points_m)) {
        HX_ASSERT(!sorted_m_.empty());
        HX_CHECK(sorted_m_.size() < none);
        // Small leaves may force growth, but indices survive it and reserving for five-point
        // leaves would waste space on balanced clouds.
        nodes_.reserve(2 * (sorted_m_.size() / leaf_count_max) + 1);
        nodes_.push_back({{}, {}, 0, static_cast<u32>(sorted_m_.size()), none});
        std::array<u32, depth_max> pending{};
        u32 size = 1;
        while (size > 0) {
            const u32 node = pending[--size];
            const u32 first = nodes_[node].first;
            const u32 count = nodes_[node].count;
            const auto begin = sorted_m_.begin() + first;
            Vec3d low_m = *begin;
            Vec3d high_m = low_m;
            for (auto p = begin; p != begin + count; ++p) {
                low_m = {std::min(low_m.x, p->x), std::min(low_m.y, p->y), std::min(low_m.z, p->z)};
                high_m = {std::max(high_m.x, p->x), std::max(high_m.y, p->y), std::max(high_m.z, p->z)};
            }
            nodes_[node].low_m = low_m;
            nodes_[node].high_m = high_m;
            if (count <= leaf_count_max) continue;
            const Vec3d extent_m = high_m - low_m;
            u32 left_count;
            if (extent_m.x >= extent_m.y && extent_m.x >= extent_m.z) {
                left_count = split(begin, count, &Vec3d::x, (low_m.x + high_m.x) * 0.5);
            } else if (extent_m.y >= extent_m.z) {
                left_count = split(begin, count, &Vec3d::y, (low_m.y + high_m.y) * 0.5);
            } else {
                left_count = split(begin, count, &Vec3d::z, (low_m.z + high_m.z) * 0.5);
            }
            HX_ASSERT(left_count > 0);
            HX_ASSERT(left_count < count);
            nodes_[node].left = static_cast<u32>(nodes_.size());
            nodes_.push_back({{}, {}, first, left_count, none});
            nodes_.push_back({{}, {}, first + left_count, count - left_count, none});
            HX_ASSERT(size + 2 <= depth_max);
            pending[size++] = nodes_[node].left;
            pending[size++] = nodes_[node].left + 1;
        }
    }

    // The largest dot(direction, p) over all points, or floor_m if that is larger.
    f64 support_m(const Vec3d& direction, f64 floor_m) const {
        f64 best_m = floor_m;
        std::array<u32, depth_max> stack{};
        u32 size = 1;
        while (size > 0) {
            const Node& node = nodes_[stack[--size]];
            if (bound_m(node, direction) <= best_m) continue;
            if (node.left == none) {
                for (u32 index = node.first; index < node.first + node.count; ++index) {
                    best_m = std::max(best_m, dot(direction, sorted_m_[index]));
                }
                continue;
            }
            HX_ASSERT(size + 2 <= depth_max);
            stack[size++] = node.left;
            stack[size++] = node.left + 1;
        }
        return best_m;
    }

private:
    // Small leaves limit exact dot products when a face touches only a corner of a bound.
    static constexpr u32 leaf_count_max = 16;
    // Each split removes at least a quarter from either child's range, so 2^31 points
    // need at most 66 splits to reach a leaf. The walk keeps a sibling per level.
    static constexpr u32 depth_max = 72;

    static u32 split(std::vector<Vec3d>::iterator begin, u32 count, f64 Vec3d::*axis,
                     f64 midpoint_m) {
        // A midpoint avoids selection on well-spread points. A median limits the depth
        // when duplicates or isolated points make the midpoint split too uneven.
        const auto end = begin + count;
        const auto middle = std::partition(
            begin, end, [=](const Vec3d& p) { return p.*axis < midpoint_m; });
        const u32 left_count = static_cast<u32>(middle - begin);
        const u32 child_count_min = (count + 3) / 4;
        if (left_count >= child_count_min && count - left_count >= child_count_min) {
            return left_count;
        }
        const u32 half = count / 2;
        std::nth_element(begin, begin + half, end,
                         [=](const Vec3d& a, const Vec3d& b) { return a.*axis < b.*axis; });
        return half;
    }

    struct Node {
        Vec3d low_m;
        Vec3d high_m;
        u32 first;
        u32 count;
        u32 left;
    };

    static f64 bound_m(const Node& node, const Vec3d& d) noexcept {
        return std::max(d.x * node.low_m.x, d.x * node.high_m.x) +
               std::max(d.y * node.low_m.y, d.y * node.high_m.y) +
               std::max(d.z * node.low_m.z, d.z * node.high_m.z);
    }

    std::vector<Node> nodes_;
    std::vector<Vec3d> sorted_m_;
};

}

bool Builder::write(std::span<const Vec3> points_m, ConvexHull& hull) {
    HX_ASSERT(points_m.size() == points_m_.size());
    // The conflict links are no longer needed and become the point-to-vertex map.
    std::ranges::fill(conflict_next_, none);
    std::vector<u32> edge_output(edges_.size(), none);
    for (u32 face = 0; face < faces_.size(); ++face) {
        if (faces_[face].is_removed) continue;
        const u32 face_index = static_cast<u32>(hull.faces.size());
        const u32 first_output = static_cast<u32>(hull.half_edges.size());
        u32 edge = faces_[face].first_edge;
        do {
            const u32 point = edges_[edge].start;
            if (conflict_next_[point] == none) {
                conflict_next_[point] = static_cast<u32>(hull.vertices_m.size());
                hull.vertices_m.push_back(points_m[point]);
                hull.point_indices.push_back(point);
            }
            edge_output[edge] = static_cast<u32>(hull.half_edges.size());
            hull.half_edges.push_back({conflict_next_[point], edge, 0, face_index});
            edge = edges_[edge].next;
        } while (edge != faces_[face].first_edge);
        const u32 count = static_cast<u32>(hull.half_edges.size()) - first_output;
        HX_ASSERT(count >= 3);
        for (u32 index = 0; index < count; ++index) {
            hull.half_edges[first_output + index].next_index =
                first_output + (index + 1 == count ? 0 : index + 1);
        }
        const Vec3 normal = to_f32(faces_[face].unit_normal);
        HX_ASSERT(std::abs(length_squared(normal) - 1.0f) < 1.0e-6f);
        hull.faces.push_back({first_output, count, Plane{normal, 0.0f}});
    }
    for (ConvexHullHalfEdge& half_edge : hull.half_edges) {
        const u32 twin = edges_[half_edge.twin_index].twin;
        HX_ASSERT(twin != none);
        half_edge.twin_index = edge_output[twin];
        HX_ASSERT(half_edge.twin_index != none);
    }
    return write_planes(hull);
}

bool Builder::write_planes(ConvexHull& hull) const {
    const usize vertex_count = hull.vertices_m.size();
    std::vector<u32> outgoing(vertex_count, none);
    for (u32 edge = 0; edge < hull.half_edges.size(); ++edge) {
        u32& first = outgoing[hull.half_edges[edge].vertex_index];
        if (first == none) first = edge;
    }
    // A vertex-limited hull leaves points outside by design, so its planes cover only vertices.
    std::optional<PointTree> tree;
    if (!is_vertex_count_limited_) {
        std::vector<Vec3d> others_m;
        for (u32 point = 0; point < points_m_.size(); ++point) {
            if (conflict_next_[point] == none) others_m.push_back(points_m_[point]);
        }
        if (!others_m.empty()) tree.emplace(std::move(others_m));
    }
    const auto vertex_m = [&](u32 vertex) { return points_m_[hull.point_indices[vertex]]; };
    for (ConvexHullFace& face : hull.faces) {
        const Vec3d normal = to_f64(face.plane.normal);
        u32 best = hull.half_edges[face.first_half_edge_index].vertex_index;
        for (u32 k = 1; k < face.half_edge_count; ++k) {
            const u32 vertex = hull.half_edges[face.first_half_edge_index + k].vertex_index;
            if (dot(normal, vertex_m(vertex)) > dot(normal, vertex_m(best))) best = vertex;
        }
        // On a convex polytope a vertex no neighbour beats is the furthest vertex of all, and
        // a face's own corners start next to it.
        f64 offset_m = dot(normal, vertex_m(best));
        for (usize step = 0;; ++step) {
            HX_ASSERT(step <= vertex_count);
            u32 improved = none;
            const u32 first = outgoing[best];
            u32 edge = first;
            for (usize turn = 0;; ++turn) {
                HX_ASSERT(turn < hull.half_edges.size());
                const ConvexHullHalfEdge& out = hull.half_edges[edge];
                const u32 neighbour = hull.half_edges[out.next_index].vertex_index;
                const f64 height_m = dot(normal, vertex_m(neighbour));
                if (height_m > offset_m) {
                    offset_m = height_m;
                    improved = neighbour;
                }
                edge = hull.half_edges[out.twin_index].next_index;
                if (edge == first) break;
            }
            if (improved == none) break;
            best = improved;
        }
        if (tree) offset_m = tree->support_m(normal, offset_m);
        if (!(std::abs(offset_m) <= f32_max)) return false;
        face.plane.distance_m = round_up_to_f32(-offset_m);
        HX_ASSERT(std::isfinite(face.plane.distance_m));
    }
    return true;
}
}

namespace hx::math {
namespace {

constexpr usize point_count_max = usize{1} << 31u;
constexpr f64 f32_epsilon = static_cast<f64>(std::numeric_limits<f32>::epsilon());
// Gregorius, "Implementing Quickhull" (GDC 2014): rounding of f32 coordinates and planes.
constexpr f64 precision_scale = 3.0 * f32_epsilon;

f64 precision_for(std::span<const Vec3d> points_m) noexcept {
    Vec3d extent_m{0.0, 0.0, 0.0};
    for (const Vec3d& p : points_m) {
        extent_m = {std::max(extent_m.x, std::abs(p.x)), std::max(extent_m.y, std::abs(p.y)),
                    std::max(extent_m.z, std::abs(p.z))};
    }
    return precision_scale * (extent_m.x + extent_m.y + extent_m.z);
}

template <class Measure>
u32 furthest_point(std::span<const Vec3d> points_m, Measure measure) {
    u32 best = 0;
    f64 best_value = -1.0;
    for (u32 index = 0; index < points_m.size(); ++index) {
        const f64 value = measure(points_m[index]);
        if (value > best_value) {
            best_value = value;
            best = index;
        }
    }
    return best;
}

std::expected<std::array<u32, 4>, ConvexHullError> find_simplex(std::span<const Vec3d> points_m,
                                                                 f64 tolerance_m) {
    const u32 a = furthest_point(points_m, [](const Vec3d& p) { return length_squared(p); });
    const Vec3d pa = points_m[a];
    const u32 b = furthest_point(points_m, [&](const Vec3d& p) { return length_squared(p - pa); });
    const Vec3d pb = points_m[b];
    const f64 base_m = length(pb - pa);
    if (base_m <= tolerance_m) return std::unexpected(ConvexHullError::coincident_points);
    const u32 c = furthest_point(
        points_m, [&](const Vec3d& p) { return length_squared(cross(pa - p, pb - p)); });
    const Vec3d pc = points_m[c];
    const Vec3d normal = cross(pb - pa, pc - pa);
    if (length(normal) / base_m <= tolerance_m) {
        return std::unexpected(ConvexHullError::collinear_points);
    }
    const Vec3d unit_normal = normalize(normal);
    const Vec3d centre_m = (pa + pb + pc) / 3.0;
    const u32 d = furthest_point(
        points_m, [&](const Vec3d& p) { return std::abs(dot(p - centre_m, unit_normal)); });
    const f64 height_m = dot(points_m[d] - centre_m, unit_normal);
    if (std::abs(height_m) <= tolerance_m) return std::unexpected(ConvexHullError::coplanar_points);
    HX_ASSERT(a != b);
    HX_ASSERT(c != a && c != b);
    HX_ASSERT(d != a && d != b && d != c);
    // The builder winds faces counter-clockwise from outside, so d must lie in front of a, b, c.
    if (height_m < 0.0) return std::array<u32, 4>{a, c, b, d};
    return std::array<u32, 4>{a, b, c, d};
}

}

std::expected<ConvexHull, ConvexHullError> build_convex_hull(std::span<const Vec3> points_m,
                                                             const ConvexHullOptions& options) {
    HX_CHECK(options.vertex_count_max >= 4);
    HX_CHECK(std::isfinite(options.tolerance_m));
    HX_CHECK(options.tolerance_m >= 0.0f);
    HX_CHECK(points_m.size() <= point_count_max);
    if (points_m.size() < 4) return std::unexpected(ConvexHullError::too_few_points);
    std::vector<Vec3d> wide_m;
    wide_m.reserve(points_m.size());
    for (const Vec3 p : points_m) {
        if (!is_finite(p)) return std::unexpected(ConvexHullError::non_finite_point);
        wide_m.push_back(to_f64(p));
    }
    const f64 precision_m = precision_for(wide_m);
    if (!(precision_m > 0.0)) return std::unexpected(ConvexHullError::coincident_points);
    const f64 tolerance_m = std::max(static_cast<f64>(options.tolerance_m), precision_m);
    const auto simplex = find_simplex(wide_m, tolerance_m);
    if (!simplex) return std::unexpected(simplex.error());
    std::optional<hull_detail::Builder> builder;
    builder.emplace(wide_m, tolerance_m, precision_m, tolerance_m);
    if (!builder->build(*simplex, options.vertex_count_max)) {
        if (tolerance_m == precision_m) return std::unexpected(ConvexHullError::numerical_failure);
        // On thin inputs, coarse merges can flatten a hull that passed the 3D simplex test.
        // Keep the point tolerance and vertex cap; only tighten how flat merged faces must be.
        builder.emplace(wide_m, tolerance_m, precision_m, precision_m);
        if (!builder->build(*simplex, options.vertex_count_max)) {
            return std::unexpected(ConvexHullError::numerical_failure);
        }
    }
    if (!(tolerance_m <= hull_detail::f32_max)) return std::unexpected(ConvexHullError::out_of_range);
    ConvexHull hull{};
    hull.tolerance_m = hull_detail::round_up_to_f32(tolerance_m);
    hull.is_vertex_count_limited = builder->is_vertex_count_limited();
    if (!builder->write(points_m, hull)) return std::unexpected(ConvexHullError::out_of_range);
    HX_ASSERT(hull.vertices_m.size() >= 4);
    HX_ASSERT(hull.vertices_m.size() + hull.faces.size() == hull.half_edges.size() / 2 + 2);
    return hull;
}

}
