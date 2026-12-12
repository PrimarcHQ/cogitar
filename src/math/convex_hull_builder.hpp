#pragma once

// Adapted from Jolt Physics ConvexHullBuilder (commit 6c9f691), MIT; see THIRD_PARTY_NOTICES.md.
#include "cogitar/base/assert.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/convex_hull.hpp"
#include "cogitar/math/vec.hpp"
#include "cogitar/math/vecd.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace hx::math::hull_detail {

constexpr u32 none = std::numeric_limits<u32>::max();

struct Edge {
    u32 face;
    u32 next;
    u32 twin;
    u32 start;
};

struct Face {
    // Length is twice the area, so larger faces dominate merged planes.
    Vec3d normal;
    Vec3d unit_normal;
    Vec3d centroid_m;
    f64 furthest_distance_m;
    u32 first_edge;
    u32 conflict_head;
    u32 conflict_tail;
    u32 furthest_point;
    u32 stamp;
    u32 mark;
    bool is_removed;
    bool is_conflict_stale;
    bool is_push_pending;
};

struct HorizonEdge {
    u32 twin;
    u32 start;
    u32 end;
};

struct HorizonStep {
    u32 first_edge;
    u32 next_edge;
};

struct HeapEntry {
    f64 distance_m;
    u32 face;
    u32 stamp;
};

inline bool heap_less(const HeapEntry& a, const HeapEntry& b) noexcept {
    if (a.distance_m != b.distance_m) return a.distance_m < b.distance_m;
    return a.face > b.face;
}

enum class Step : u8 { added, finished };

class Builder {
public:
    // At most half the tolerance goes to merging faces: a merge can tilt a plane over a
    // point already discarded using the other half of the tolerance.
    Builder(std::span<const Vec3d> points_m, f64 tolerance_m, f64 precision_m,
            f64 merge_tolerance_m)
        : points_m_(points_m), tolerance_m_(0.5 * tolerance_m),
          merge_thickness_m_(0.5 * merge_tolerance_m), precision_m_(precision_m),
          conflict_next_(points_m.size(), none), point_mark_(points_m.size(), 0),
          is_listed_(points_m.size(), false), was_added_(points_m.size(), false) {
        HX_ASSERT(tolerance_m >= precision_m);
        HX_ASSERT(merge_tolerance_m >= precision_m && merge_tolerance_m <= tolerance_m);
        HX_ASSERT(precision_m > 0.0);
        HX_ASSERT(std::isfinite(tolerance_m));
    }

    bool build(const std::array<u32, 4>& simplex, u32 vertex_count_max);

    bool is_vertex_count_limited() const noexcept { return is_vertex_count_limited_; }

    // False when a plane offset does not fit in f32.
    [[nodiscard]] bool write(std::span<const Vec3> points_m, ConvexHull& hull);

private:
    [[nodiscard]] bool write_planes(ConvexHull& hull) const;
    f64 distance_m(u32 face, const Vec3d& p) const noexcept {
        return dot(faces_[face].unit_normal, p - faces_[face].centroid_m);
    }

    bool is_facing(u32 face, const Vec3d& p) const noexcept {
        HX_ASSERT(!faces_[face].is_removed);
        return dot(faces_[face].normal, p - faces_[face].centroid_m) > 0.0;
    }

    u32 previous_edge(u32 edge) const noexcept {
        u32 previous = edge;
        for (usize step = 0; edges_[previous].next != edge; ++step) {
            HX_ASSERT(step < edges_.size());
            previous = edges_[previous].next;
        }
        return previous;
    }

    u32 create_edge(u32 face, u32 start) {
        const Edge edge{face, none, none, start};
        if (!free_edges_.empty()) {
            const u32 index = free_edges_.back();
            free_edges_.pop_back();
            edges_[index] = edge;
            return index;
        }
        HX_CHECK(edges_.size() < none);
        edges_.push_back(edge);
        return static_cast<u32>(edges_.size() - 1);
    }

    u32 create_triangle(u32 a, u32 b, u32 c);
    void compute_plane(u32 face);
    void mark_touched(u32 face);
    void link(u32 a, u32 b) noexcept;
    void unlink(u32 face) noexcept;
    void push_heap(u32 face);
    void flush_pushes();
    u32 pop_heap();
    bool assign_point(u32 point, std::span<const u32> faces);
    void append_conflict(u32 face, u32 point, f64 distance_m);
    void refresh_conflicts(u32 face);
    u32 used_vertex_count();
    Step next_point(u32& face, u32& point);
    bool add_point(u32 face, u32 point);
    bool find_horizon(u32 face, const Vec3d& eye_m);
    void merge_faces(u32 edge);
    void merge_degenerate_face(u32 face);
    void merge_coplanar_or_concave_faces(u32 face);
    bool is_merged_flat(u32 face, u32 other_face) const noexcept;
    u32 deepest_reflex_corner(u32 face) const noexcept;
    void merge_reflex_corners(u32 face);
    void mark_affected(u32 face);
    void remove_invalid_edges(u32 face);
    bool remove_two_edge_face(u32 face);
    void remove_face(u32 face);
    void finish_iteration(u32 eye);
    void validate() const;

    std::span<const Vec3d> points_m_;
    f64 tolerance_m_;
    f64 merge_thickness_m_;
    f64 precision_m_;
    std::vector<Edge> edges_;
    std::vector<u32> free_edges_;
    std::vector<Face> faces_;
    std::vector<u32> free_faces_;
    std::vector<u32> conflict_next_;
    std::vector<u32> point_mark_;
    std::vector<bool> is_listed_;
    std::vector<bool> was_added_;
    std::vector<HeapEntry> heap_;
    std::vector<u32> pending_pushes_;
    std::vector<u32> recheck_;
    std::vector<HorizonEdge> horizon_;
    std::vector<u32> new_faces_;
    std::vector<u32> removed_faces_;
    std::vector<u32> touched_faces_;
    std::vector<u32> affected_faces_;
    std::vector<u32> candidates_;
    std::vector<HorizonStep> walk_;
    u32 stamp_ = 0;
    u32 mark_ = 0;
    bool is_vertex_count_limited_ = false;
};

}
