// Adapted from Jolt Physics ConvexHullBuilder (commit 6c9f691), MIT; see THIRD_PARTY_NOTICES.md.
// Face reuse invalidates heap entries and conflict lists together, so their updates stay together.
#include "convex_hull_builder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace hx::math::hull_detail {

template <bool Fixed>
u32 Builder<Fixed>::create_triangle(u32 a, u32 b, u32 c) {
    HX_ASSERT(a != b);
    HX_ASSERT(a != c);
    HX_ASSERT(b != c);
    const Face face{{}, {}, {}, 0.0, none, none, none, none, 0, 0, false, false, false};
    u32 index;
    if (!free_faces_.empty()) {
        index = free_faces_.back();
        free_faces_.pop_back();
        faces_[index] = face;
    } else {
        HX_CHECK(faces_.size() < none);
        faces_.push_back(face);
        index = static_cast<u32>(faces_.size() - 1);
    }
    const u32 e0 = create_edge(index, a);
    const u32 e1 = create_edge(index, b);
    const u32 e2 = create_edge(index, c);
    edges_[e0].next = e1;
    edges_[e1].next = e2;
    edges_[e2].next = e0;
    faces_[index].first_edge = e0;
    compute_plane(index);
    return index;
}

template <bool Fixed>
void Builder<Fixed>::compute_plane(u32 face_index) {
    Face& face = faces_[face_index];
    HX_ASSERT(!face.is_removed);
    u32 edge = face.first_edge;
    const Vec3d y0 = points_m_[edges_[edge].start];
    edge = edges_[edge].next;
    Vec3d y1 = points_m_[edges_[edge].start];
    Vec3d centroid_m = y0 + y1;
    Vec3d normal{0.0, 0.0, 0.0};
    f64 vertex_count = 2.0;
    for (edge = edges_[edge].next; edge != face.first_edge; edge = edges_[edge].next) {
        const Vec3d y2 = points_m_[edges_[edge].start];
        const Vec3d e0 = y1 - y0;
        const Vec3d e1 = y2 - y1;
        const Vec3d e2 = y0 - y2;
        // The two shortest edges give the most accurate normal of a thin triangle
        // (Catto, "Troublesome Triangle", 2014).
        normal = normal + (length_squared(e1) < length_squared(e2) ? cross(e0, e1) : cross(e2, e0));
        centroid_m = centroid_m + y2;
        vertex_count += 1.0;
        y1 = y2;
    }
    HX_ASSERT(vertex_count >= 3.0);
    face.normal = normal;
    face.centroid_m = centroid_m / vertex_count;
    const f64 normal_length = length(normal);
    face.unit_normal = normal_length > 0.0 ? normal / normal_length : Vec3d{0.0, 0.0, 0.0};
    if (face.conflict_head != none) face.is_conflict_stale = true;
    mark_touched(face_index);
}

template <bool Fixed>
void Builder<Fixed>::mark_touched(u32 face) {
    if (faces_[face].mark == mark_) return;
    faces_[face].mark = mark_;
    touched_faces_.push_back(face);
}

template <bool Fixed>
void Builder<Fixed>::link(u32 a, u32 b) noexcept {
    HX_ASSERT(edges_[a].twin == none);
    HX_ASSERT(edges_[b].twin == none);
    HX_ASSERT(edges_[a].face != edges_[b].face);
    HX_ASSERT(edges_[a].start == edges_[edges_[b].next].start);
    HX_ASSERT(edges_[b].start == edges_[edges_[a].next].start);
    edges_[a].twin = b;
    edges_[b].twin = a;
}

template <bool Fixed>
void Builder<Fixed>::unlink(u32 face) noexcept {
    u32 edge = faces_[face].first_edge;
    do {
        const u32 twin = edges_[edge].twin;
        if (twin != none) {
            HX_ASSERT(edges_[twin].twin == edge);
            edges_[twin].twin = none;
            edges_[edge].twin = none;
        }
        edge = edges_[edge].next;
    } while (edge != faces_[face].first_edge);
}

template <bool Fixed>
void Builder<Fixed>::push_heap(u32 face) {
    HX_ASSERT(faces_[face].conflict_head != none);
    if constexpr (Fixed) {
        if (stamp_ == none) {
            work_.exhausted = true;
            return;
        }
        if (heap_.size() == heap_.capacity()) {
            // Stale pops have no side effects. Distance and face totally order live entries.
            const auto tail = std::remove_if(heap_.begin(), heap_.end(), [&](HeapEntry entry) {
                const Face& owner = faces_[entry.face];
                return owner.is_removed || owner.stamp != entry.stamp;
            });
            while (heap_.end() != tail)
                heap_.pop_back();
            std::make_heap(heap_.begin(), heap_.end(), heap_less);
        }
    }
    HX_CHECK(stamp_ < none);
    faces_[face].stamp = ++stamp_;
    heap_.push_back({faces_[face].furthest_distance_m, face, stamp_});
    if constexpr (Fixed)
        if (work_.exhausted) return;
    std::push_heap(heap_.begin(), heap_.end(), heap_less);
}

template <bool Fixed>
void Builder<Fixed>::flush_pushes() {
    for (const u32 face : pending_pushes_) {
        Face& pending = faces_[face];
        pending.is_push_pending = false;
        if (pending.is_removed || pending.is_conflict_stale) continue;
        if (pending.conflict_head != none) push_heap(face);
    }
    pending_pushes_.clear();
}

template <bool Fixed>
u32 Builder<Fixed>::pop_heap() {
    while (!heap_.empty()) {
        std::pop_heap(heap_.begin(), heap_.end(), heap_less);
        const HeapEntry entry = heap_.back();
        heap_.pop_back();
        const Face& face = faces_[entry.face];
        if (face.is_removed || face.stamp != entry.stamp) continue;
        HX_ASSERT(!face.is_conflict_stale);
        HX_ASSERT(face.conflict_head != none);
        return entry.face;
    }
    return none;
}

template <bool Fixed>
void Builder<Fixed>::append_conflict(u32 face_index, u32 point, f64 distance_m) {
    Face& face = faces_[face_index];
    HX_ASSERT(distance_m > tolerance_m_);
    HX_ASSERT(!is_listed_[point]);
    is_listed_[point] = true;
    conflict_next_[point] = none;
    if (face.conflict_head == none) {
        face.conflict_head = point;
    } else {
        conflict_next_[face.conflict_tail] = point;
    }
    face.conflict_tail = point;
    if (face.furthest_point == none || distance_m > face.furthest_distance_m) {
        face.furthest_point = point;
        face.furthest_distance_m = distance_m;
    }
}

template <bool Fixed>
bool Builder<Fixed>::assign_point(u32 point, std::span<const u32> faces) {
    const Vec3d& p = points_m_[point];
    u32 best_face = none;
    f64 best_distance_m = 0.0;
    for (const u32 face : faces) {
        HX_ASSERT(!faces_[face].is_removed);
        const f64 distance = distance_m(face, p);
        if (distance > best_distance_m) {
            best_distance_m = distance;
            best_face = face;
        }
    }
    if (best_face == none) return false;
    // Within tolerance of every plane is inside by definition; adding such a point would only
    // build slivers whose normals rounding can flip. A point added once and then removed by a
    // repair would be removed again. The output planes are pushed over both kinds.
    if (best_distance_m <= tolerance_m_ || was_added_[point]) return false;
    append_conflict(best_face, point, best_distance_m);
    // One heap entry per changed face per iteration, not one per improved furthest point.
    if (!faces_[best_face].is_push_pending) {
        faces_[best_face].is_push_pending = true;
        pending_pushes_.push_back(best_face);
    }
    return true;
}

template <bool Fixed>
void Builder<Fixed>::refresh_conflicts(u32 face_index) {
    Face& face = faces_[face_index];
    HX_ASSERT(face.is_conflict_stale);
    HX_ASSERT(!face.is_removed);
    u32 point = face.conflict_head;
    face.conflict_head = none;
    face.conflict_tail = none;
    face.furthest_point = none;
    face.furthest_distance_m = 0.0;
    face.stamp = 0;
    face.is_conflict_stale = false;
    while (point != none) {
        const u32 next = conflict_next_[point];
        is_listed_[point] = false;
        const f64 distance = distance_m(face_index, points_m_[point]);
        if (distance > tolerance_m_) {
            append_conflict(face_index, point, distance);
        } else {
            // A merge tilted the plane; the end pass retests the point against every face.
            recheck_.push_back(point);
        }
        point = next;
    }
    if (faces_[face_index].conflict_head != none) push_heap(face_index);
}

template <bool Fixed>
u32 Builder<Fixed>::used_vertex_count() {
    if constexpr (Fixed)
        if (mark_ == none) {
            work_.exhausted = true;
            return 0;
        }
    HX_CHECK(mark_ < none);
    const u32 mark = ++mark_;
    u32 count = 0;
    for (const Face& face : faces_) {
        if (face.is_removed) continue;
        u32 edge = face.first_edge;
        do {
            if (point_mark_[edges_[edge].start] != mark) {
                point_mark_[edges_[edge].start] = mark;
                ++count;
            }
            edge = edges_[edge].next;
        } while (edge != face.first_edge);
    }
    return count;
}

template <bool Fixed>
Step Builder<Fixed>::next_point(u32& face, u32& point) {
    face = pop_heap();
    if (face != none) {
        point = faces_[face].furthest_point;
        HX_ASSERT(distance_m(face, points_m_[point]) > tolerance_m_);
        return Step::added;
    }
    if (recheck_.empty()) return Step::finished;
    candidates_.clear();
    for (u32 index = 0; index < faces_.size(); ++index) {
        if (!faces_[index].is_removed) candidates_.push_back(index);
    }
    bool is_assigned = false;
    for (const u32 pending : recheck_)
        is_assigned |= assign_point(pending, candidates_);
    recheck_.clear();
    flush_pushes();
    if constexpr (Fixed)
        if (work_.exhausted) return Step::finished;
    if (!is_assigned) return Step::finished;
    face = pop_heap();
    HX_ASSERT(face != none);
    point = faces_[face].furthest_point;
    return Step::added;
}

template <bool Fixed>
bool Builder<Fixed>::find_horizon(u32 face, const Vec3d& eye_m) {
    HX_ASSERT(horizon_.empty());
    HX_ASSERT(is_facing(face, eye_m));
    faces_[face].is_removed = true;
    removed_faces_.push_back(face);
    walk_.clear();
    walk_.push_back({faces_[face].first_edge, faces_[face].first_edge});
    bool is_root_started = false;
    while (!walk_.empty()) {
        HX_ASSERT(walk_.size() <= faces_.size());
        const auto [first, current] = walk_.back();
        const bool is_root = walk_.size() == 1;
        if (current == first && (!is_root || is_root_started)) {
            unlink(edges_[current].face);
            walk_.pop_back();
            continue;
        }
        if (is_root) is_root_started = true;
        walk_.back().next_edge = edges_[current].next;
        const u32 twin = edges_[current].twin;
        if (twin == none) continue;
        const u32 neighbour = edges_[twin].face;
        if (faces_[neighbour].is_removed) continue;
        if (is_facing(neighbour, eye_m)) {
            faces_[neighbour].is_removed = true;
            removed_faces_.push_back(neighbour);
            walk_.push_back({twin, edges_[twin].next});
        } else {
            horizon_.push_back({twin, edges_[current].start, edges_[twin].start});
        }
    }
    if (horizon_.size() < 3) return false;
    for (usize index = 0; index < horizon_.size(); ++index) {
        if (horizon_[index].end != horizon_[(index + 1) % horizon_.size()].start) return false;
    }
    return true;
}

template <bool Fixed>
bool Builder<Fixed>::add_point(u32 face, u32 point) {
    const Vec3d eye_m = points_m_[point];
    horizon_.clear();
    if (!find_horizon(face, eye_m)) return false;
    if constexpr (Fixed) {
        // Reserve the entire fan before linking any triangle by index.
        if (work_.exhausted ||
            horizon_.size() > faces_.capacity() - faces_.size() + free_faces_.size() ||
            3 * horizon_.size() > edges_.capacity() - edges_.size() + free_edges_.size()) {
            work_.exhausted = true;
            return false;
        }
    }
    new_faces_.clear();
    for (const HorizonEdge& edge : horizon_) {
        HX_ASSERT(edge.start != edge.end);
        new_faces_.push_back(create_triangle(edge.start, edge.end, point));
    }
    if constexpr (Fixed)
        if (work_.exhausted) return false;
    const usize count = new_faces_.size();
    for (usize index = 0; index < count; ++index) {
        const u32 first = faces_[new_faces_[index]].first_edge;
        const u32 following = faces_[new_faces_[(index + 1) % count]].first_edge;
        link(first, horizon_[index].twin);
        link(edges_[first].next, edges_[edges_[following].next].next);
    }
    affected_faces_.clear();
    for (u32 added : new_faces_)
        affected_faces_.push_back(added);
    for (usize step = 0; !affected_faces_.empty(); ++step) {
        HX_ASSERT(step < 16 * faces_.size());
        const u32 affected = affected_faces_.back();
        affected_faces_.pop_back();
        if (faces_[affected].is_removed) continue;
        merge_degenerate_face(affected);
        if (!faces_[affected].is_removed) merge_coplanar_or_concave_faces(affected);
    }
    return true;
}

template <bool Fixed>
void Builder<Fixed>::remove_face(u32 face) {
    Face& removed = faces_[face];
    HX_ASSERT(removed.is_removed);
    HX_ASSERT(removed.conflict_head == none);
    if (removed.first_edge != none) {
        u32 edge = removed.first_edge;
        do {
            HX_ASSERT(edges_[edge].twin == none);
            free_edges_.push_back(edge);
            edge = edges_[edge].next;
        } while (edge != removed.first_edge);
        removed.first_edge = none;
    }
    free_faces_.push_back(face);
}

template <bool Fixed>
void Builder<Fixed>::finish_iteration(u32 eye) {
    candidates_.clear();
    for (const u32 face : touched_faces_) {
        if (!faces_[face].is_removed) candidates_.push_back(face);
    }
    for (const u32 face : removed_faces_) {
        u32 point = faces_[face].conflict_head;
        faces_[face].conflict_head = none;
        faces_[face].conflict_tail = none;
        while (point != none) {
            const u32 next = conflict_next_[point];
            is_listed_[point] = false;
            if (point != eye) assign_point(point, candidates_);
            point = next;
        }
    }
    for (const u32 face : candidates_) {
        if (faces_[face].is_conflict_stale) refresh_conflicts(face);
    }
    flush_pushes();
    for (const u32 face : removed_faces_)
        remove_face(face);
    removed_faces_.clear();
    touched_faces_.clear();
}

template <bool Fixed>
bool Builder<Fixed>::build(const std::array<u32, 4>& simplex, u32 vertex_count_max) {
    if constexpr (Fixed)
        if (work_.exhausted) return false;
    HX_ASSERT(vertex_count_max >= 4);
    const auto [a, b, c, d] = simplex;
    for (const u32 corner : simplex)
        was_added_[corner] = true;
    HX_CHECK(mark_ < none);
    ++mark_;
    const u32 t1 = create_triangle(a, b, d);
    const u32 t2 = create_triangle(b, c, d);
    const u32 t3 = create_triangle(c, a, d);
    const u32 t4 = create_triangle(a, c, b);
    const auto edge = [this](u32 face, u32 step) {
        u32 index = faces_[face].first_edge;
        for (u32 i = 0; i < step; ++i)
            index = edges_[index].next;
        return index;
    };
    link(edge(t1, 0), edge(t4, 2));
    link(edge(t1, 1), edge(t2, 2));
    link(edge(t1, 2), edge(t3, 1));
    link(edge(t2, 0), edge(t4, 1));
    link(edge(t2, 1), edge(t3, 2));
    link(edge(t3, 0), edge(t4, 0));
    touched_faces_.clear();
    const std::array<u32, 4> initial{t1, t2, t3, t4};
    for (u32 point = 0; point < points_m_.size(); ++point) {
        if (point != a && point != b && point != c && point != d) assign_point(point, initial);
    }
    flush_pushes();
    u32 vertex_count_estimate = 4;
    // Each iteration adds a point, which never rejoins the conflict lists, so iterations are
    // bounded by the point count.
    const usize iteration_max = 4 * points_m_.size() + 64;
    for (usize iteration = 0;; ++iteration) {
        if (iteration >= iteration_max) return false;
        if constexpr (Fixed)
            if (mark_ == none || work_.exhausted) {
                work_.exhausted = true;
                return false;
            }
        HX_CHECK(mark_ < none);
        ++mark_;
        u32 face = none;
        u32 point = none;
        const Step step = next_point(face, point);
        if (step == Step::finished) break;
        HX_ASSERT(face != none);
        HX_ASSERT(point != none);
        if (vertex_count_estimate >= vertex_count_max) {
            vertex_count_estimate = used_vertex_count();
            if constexpr (Fixed)
                if (work_.exhausted) return false;
            if (vertex_count_estimate >= vertex_count_max) {
                is_vertex_count_limited_ = true;
                break;
            }
        }
        ++vertex_count_estimate;
        was_added_[point] = true;
        if (!add_point(face, point)) return false;
        finish_iteration(point);
        validate();
    }
    u32 face_count = 0;
    for (const Face& face : faces_)
        face_count += face.is_removed ? 0u : 1u;
    return face_count >= 4;
}

template <bool Fixed>
void Builder<Fixed>::validate() const {
#if HX_ASSERT_LEVEL >= 2
    for (u32 face = 0; face < faces_.size(); ++face) {
        if (faces_[face].is_removed) continue;
        u32 edge = faces_[face].first_edge;
        u32 count = 0;
        do {
            const u32 twin = edges_[edge].twin;
            HX_ASSERT_SLOW(edges_[edge].face == face);
            HX_ASSERT_SLOW(twin != none);
            HX_ASSERT_SLOW(edges_[twin].twin == edge);
            HX_ASSERT_SLOW(edges_[twin].face != face);
            HX_ASSERT_SLOW(edges_[edges_[twin].next].start == edges_[edge].start);
            ++count;
            edge = edges_[edge].next;
        } while (edge != faces_[face].first_edge);
        HX_ASSERT_SLOW(count >= 3);
    }
#endif
}

template class Builder<false>;
template class Builder<true>;
}
