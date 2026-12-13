// Adapted from Jolt Physics ConvexHullBuilder (commit 6c9f691), MIT; see THIRD_PARTY_NOTICES.md.
#include "convex_hull_builder.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace hx::math::hull_detail {
namespace {

// How far a corner lies inside the chord joining its neighbours; positive means reflex.
f64 reflex_depth_m(const Vec3d& unit_normal, const Vec3d& before, const Vec3d& corner,
                   const Vec3d& after) noexcept {
    const Vec3d inward = cross(unit_normal, after - before);
    const f64 inward_length = length(inward);
    if (!(inward_length > 0.0)) return 0.0;
    return dot(inward, corner - before) / inward_length;
}

}

template <bool Fixed>
void Builder<Fixed>::merge_faces(u32 edge) {
    const u32 face = edges_[edge].face;
    const u32 next = edges_[edge].next;
    const u32 previous = previous_edge(edge);
    const u32 other_edge = edges_[edge].twin;
    const u32 other_face = edges_[other_edge].face;
    HX_ASSERT(face != other_face);
    HX_ASSERT(!faces_[other_face].is_removed);
    u32 moved = edges_[other_edge].next;
    edges_[previous].next = moved;
    for (usize step = 0;; ++step) {
        HX_ASSERT(step < edges_.size());
        edges_[moved].face = face;
        if (edges_[moved].next == other_edge) {
            edges_[moved].next = next;
            break;
        }
        moved = edges_[moved].next;
    }
    // Keeps a caller walking this face's loop able to terminate.
    if (faces_[face].first_edge == edge) faces_[face].first_edge = edges_[previous].next;
    free_edges_.push_back(edge);
    free_edges_.push_back(other_edge);
    Face& other = faces_[other_face];
    other.first_edge = none;
    other.is_removed = true;
    removed_faces_.push_back(other_face);
    Face& survivor = faces_[face];
    if (other.conflict_head != none) {
        if (survivor.conflict_head == none) {
            survivor.conflict_head = other.conflict_head;
        } else {
            conflict_next_[survivor.conflict_tail] = other.conflict_head;
        }
        survivor.conflict_tail = other.conflict_tail;
        if (survivor.furthest_point == none ||
            other.furthest_distance_m > survivor.furthest_distance_m) {
            survivor.furthest_point = other.furthest_point;
            survivor.furthest_distance_m = other.furthest_distance_m;
        }
        other.conflict_head = none;
        other.conflict_tail = none;
    }
    compute_plane(face);
}

template <bool Fixed>
void Builder<Fixed>::merge_degenerate_face(u32 face) {
    u32 longest = none;
    f64 longest_squared_m2 = 0.0;
    u32 edge = faces_[face].first_edge;
    Vec3d p1 = points_m_[edges_[edge].start];
    do {
        const u32 next = edges_[edge].next;
        const Vec3d p2 = points_m_[edges_[next].start];
        const f64 length_squared_m2 = length_squared(p2 - p1);
        if (length_squared_m2 >= longest_squared_m2) {
            longest_squared_m2 = length_squared_m2;
            longest = edge;
        }
        p1 = p2;
        edge = next;
    } while (edge != faces_[face].first_edge);
    HX_ASSERT(longest != none);
    // Twice the area over the longest edge is the smallest height; a sliver this thin has no
    // reliable normal, so it joins the face across its longest edge.
    if (length(faces_[face].normal) >= precision_m_ * std::sqrt(longest_squared_m2)) return;
    merge_faces(longest);
    remove_invalid_edges(face);
    merge_reflex_corners(face);
}

template <bool Fixed>
void Builder<Fixed>::merge_coplanar_or_concave_faces(u32 face) {
    bool is_merged = false;
    u32 edge = faces_[face].first_edge;
    do {
        const u32 next = edges_[edge].next;
        const u32 other_face = edges_[edges_[edge].twin].face;
        const Face& self = faces_[face];
        const Face& other = faces_[other_face];
        const Vec3d delta_m = other.centroid_m - self.centroid_m;
        // A concave edge is a rounding artefact; merging across it restores convexity.
        const bool is_concave =
            dot(self.unit_normal, delta_m) > 0.0 || dot(other.unit_normal, delta_m) < 0.0;
        // A concave edge is repaired whatever its angle: a rounding-inverted sliver faces away
        // from its neighbour. Flat-looking back-to-back faces are a sharp ridge, not a plane.
        const bool is_coplanar =
            dot(self.normal, other.normal) > 0.0 && is_merged_flat(face, other_face);
        if (is_concave || is_coplanar) {
            merge_faces(edge);
            is_merged = true;
        }
        edge = next;
    } while (edge != faces_[face].first_edge);
    if (!is_merged) return;
    remove_invalid_edges(face);
    merge_reflex_corners(face);
    // The merged face has new neighbours that may now be coplanar with it.
    if (!faces_[face].is_removed) mark_affected(face);
}

// Every vertex is tested, not the centroids: on a long thin face a small centroid offset hides a
// large tilt at its ends. Testing the merged plane rather than each face's own keeps repeated
// merges from drifting.
template <bool Fixed>
bool Builder<Fixed>::is_merged_flat(u32 face, u32 other_face) const noexcept {
    const Vec3d normal = faces_[face].normal + faces_[other_face].normal;
    const f64 normal_length = length(normal);
    if (!(normal_length > 0.0)) return false;
    const Vec3d unit_normal = normal / normal_length;
    f64 low_m = std::numeric_limits<f64>::max();
    f64 high_m = -std::numeric_limits<f64>::max();
    for (const u32 loop : {face, other_face}) {
        const u32 first = faces_[loop].first_edge;
        u32 edge = first;
        do {
            const f64 height_m = dot(unit_normal, points_m_[edges_[edge].start]);
            low_m = std::min(low_m, height_m);
            high_m = std::max(high_m, height_m);
            if (high_m - low_m > merge_thickness_m_) return false;
            edge = edges_[edge].next;
        } while (edge != first);
    }
    return true;
}

template <bool Fixed>
u32 Builder<Fixed>::deepest_reflex_corner(u32 face) const noexcept {
    const Vec3d& unit_normal = faces_[face].unit_normal;
    const u32 first = faces_[face].first_edge;
    u32 deepest = none;
    f64 deepest_m = merge_thickness_m_;
    u32 previous = previous_edge(first);
    u32 edge = first;
    do {
        const u32 next = edges_[edge].next;
        const f64 depth_m =
            reflex_depth_m(unit_normal, points_m_[edges_[previous].start],
                           points_m_[edges_[edge].start], points_m_[edges_[next].start]);
        if (depth_m > deepest_m) {
            deepest_m = depth_m;
            deepest = edge;
        }
        previous = edge;
        edge = next;
    } while (edge != first);
    return deepest;
}

// Any merge can leave a corner pointing into the face: thin faces can be flat together yet
// meet at a dent, and concave edges and slivers join whatever their shape. The
// neighbour across the corner's edge closer in angle joins until no corner is reflex.
template <bool Fixed>
void Builder<Fixed>::merge_reflex_corners(u32 face) {
    for (usize step = 0; !faces_[face].is_removed; ++step) {
        HX_ASSERT(step < faces_.size());
        const u32 outgoing = deepest_reflex_corner(face);
        if (outgoing == none) return;
        const u32 incoming = previous_edge(outgoing);
        const Vec3d& unit_normal = faces_[face].unit_normal;
        const f64 incoming_alignment =
            dot(unit_normal, faces_[edges_[edges_[incoming].twin].face].unit_normal);
        const f64 outgoing_alignment =
            dot(unit_normal, faces_[edges_[edges_[outgoing].twin].face].unit_normal);
        // Folding a neighbour that faces away in collapses a thin hull to nothing.
        if (std::max(incoming_alignment, outgoing_alignment) <= 0.0) return;
        merge_faces(incoming_alignment >= outgoing_alignment ? incoming : outgoing);
        remove_invalid_edges(face);
    }
}

template <bool Fixed>
void Builder<Fixed>::mark_affected(u32 face) {
    if (std::ranges::find(affected_faces_, face) == affected_faces_.end()) {
        affected_faces_.push_back(face);
    }
}

template <bool Fixed>
void Builder<Fixed>::remove_invalid_edges(u32 face) {
    bool is_plane_stale = false;
    bool is_removed;
    do {
        is_removed = false;
        u32 edge = faces_[face].first_edge;
        u32 neighbour = edges_[edges_[edge].twin].face;
        do {
            const u32 next = edges_[edge].next;
            const u32 next_neighbour = edges_[edges_[next].twin].face;
            if (neighbour == face) {
                // A twin inside the same face leaves only when it is the next edge.
                if (edges_[edge].twin == next) {
                    const u32 previous = previous_edge(edge);
                    edges_[previous].next = edges_[next].next;
                    if (faces_[face].first_edge == edge || faces_[face].first_edge == next) {
                        faces_[face].first_edge = previous;
                    }
                    free_edges_.push_back(edge);
                    free_edges_.push_back(next);
                    if (remove_two_edge_face(face)) return;
                    is_plane_stale = true;
                    is_removed = true;
                    break;
                }
            } else if (neighbour == next_neighbour) {
                // Two edges shared with one neighbour would make one of the faces non-convex.
                const u32 neighbour_edge = edges_[next].twin;
                const u32 next_neighbour_edge = edges_[neighbour_edge].next;
                if (faces_[neighbour].first_edge == next_neighbour_edge) {
                    faces_[neighbour].first_edge = neighbour_edge;
                }
                edges_[neighbour_edge].next = edges_[next_neighbour_edge].next;
                edges_[neighbour_edge].twin = edge;
                free_edges_.push_back(next_neighbour_edge);
                if (faces_[face].first_edge == next) faces_[face].first_edge = edge;
                edges_[edge].next = edges_[next].next;
                edges_[edge].twin = neighbour_edge;
                free_edges_.push_back(next);
                if (!remove_two_edge_face(neighbour)) {
                    compute_plane(neighbour);
                    mark_affected(neighbour);
                }
                if (remove_two_edge_face(face)) return;
                is_plane_stale = true;
                is_removed = true;
                break;
            }
            edge = next;
            neighbour = next_neighbour;
        } while (edge != faces_[face].first_edge);
    } while (is_removed);
    if (is_plane_stale) compute_plane(face);
}

template <bool Fixed>
bool Builder<Fixed>::remove_two_edge_face(u32 face) {
    const u32 edge = faces_[face].first_edge;
    const u32 next = edges_[edge].next;
    HX_ASSERT(edge != next);
    if (edges_[next].next != edge) return false;
    const u32 neighbour_edge = edges_[edge].twin;
    const u32 next_neighbour_edge = edges_[next].twin;
    mark_affected(edges_[neighbour_edge].face);
    mark_affected(edges_[next_neighbour_edge].face);
    edges_[neighbour_edge].twin = next_neighbour_edge;
    edges_[next_neighbour_edge].twin = neighbour_edge;
    edges_[edge].twin = none;
    edges_[next].twin = none;
    faces_[face].is_removed = true;
    removed_faces_.push_back(face);
    return true;
}

template void Builder<false>::merge_degenerate_face(u32);
template void Builder<true>::merge_degenerate_face(u32);
template void Builder<false>::merge_coplanar_or_concave_faces(u32);
template void Builder<true>::merge_coplanar_or_concave_faces(u32);
}
