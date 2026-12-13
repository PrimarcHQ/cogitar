#pragma once

// Adapted from Jolt Physics ConvexHullBuilder (commit 6c9f691), MIT; see THIRD_PARTY_NOTICES.md.
#include "cogitar/base/assert.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/convex_hull.hpp"
#include "cogitar/math/vec.hpp"
#include "cogitar/math/vecd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>
#include <new>
#include <span>
#include <type_traits>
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

// Fixed record widths make a byte budget select the same pools on every target.
static_assert(sizeof(Face) == 112 && sizeof(Edge) == 16 && sizeof(HeapEntry) == 16);
static_assert(sizeof(HorizonEdge) == 12 && sizeof(HorizonStep) == 8 && sizeof(bool) == 1);
constexpr usize alignment = 8;
static_assert(alignment <= alignof(std::max_align_t));

constexpr usize padded(usize bytes) {
    return (bytes + 7) & ~usize{7};
}

struct PoolFill {
    const char* name;
    usize peak;
    usize capacity;
};

using PoolReport = std::array<PoolFill, 24>;

struct Workspace {
    std::span<std::byte> bytes;
    usize vertices;
    PoolReport* report;
    usize next_pool = 0;
    bool exhausted = false;

    usize faces() const {
        return std::min<usize>(4 * vertices - 10, none);
    }

    usize edges() const {
        return std::min<usize>(12 * vertices - 30, none);
    }

    template <class T>
    std::span<T> take(usize count) {
        static_assert(alignof(T) <= alignment && std::is_trivial_v<T>);
        const usize size = padded(count * sizeof(T));
        if (size > bytes.size()) {
            exhausted = true;
            return {};
        }
        T* data = ::new (static_cast<void*>(bytes.data())) T[count];
        bytes = bytes.subspan(size);
        return {data, count};
    }
};

// Work lists can defer failure to the next phase boundary. Indexed allocations
// must check exhaustion before using a new slot.
template <class T>
class Pool {
  public:
    void bind(Workspace& work, usize count, const char* name) {
        data_ = work.take<T>(count);
        exhausted_ = &work.exhausted;
        if (work.report) {
            HX_CHECK(work.next_pool < work.report->size());
            fill_ = &(*work.report)[work.next_pool++];
            fill_->name = name;
            fill_->capacity = count;
        }
    }

    void output(std::span<T> data, bool& exhausted) {
        data_ = data;
        exhausted_ = &exhausted;
    }

    void push_back(const T& value) {
        if (size_ == data_.size()) {
            *exhausted_ = true;
            return;
        }
        data_[size_++] = value;
        if (fill_) fill_->peak = std::max(fill_->peak, size_);
    }

    void assign(usize n, T value) {
        if (n > data_.size()) {
            *exhausted_ = true;
            return;
        }
        std::fill_n(data_.begin(), n, value);
        size_ = n;
        if (fill_) fill_->peak = std::max(fill_->peak, n);
    }

    void clear() {
        size_ = 0;
    }

    bool empty() const {
        return size_ == 0;
    }

    usize size() const {
        return size_;
    }

    usize capacity() const {
        return data_.size();
    }

    T* begin() const {
        return data_.data();
    }

    T* end() const {
        return begin() + size_;
    }

    T& operator[](usize i) const {
        HX_ASSERT(i < size_);
        return data_[i];
    }

    T& back() const {
        return (*this)[size_ - 1];
    }

    void pop_back() {
        HX_ASSERT(size_ > 0);
        --size_;
    }

  private:
    std::span<T> data_;
    usize size_ = 0;
    bool* exhausted_ = nullptr;
    PoolFill* fill_ = nullptr;
};

template <bool Fixed, class T>
using Array = std::conditional_t<Fixed, Pool<T>, std::vector<T>>;

struct FixedHull {
    Pool<Vec3> vertices_m;
    Pool<u32> point_indices;
    Pool<ConvexHullFace> faces;
    Pool<ConvexHullHalfEdge> half_edges;
    f32 tolerance_m;
    bool is_vertex_count_limited;
};

std::expected<ConvexHullCounts, ConvexHullIntoError>
build_into(std::span<const Vec3> points_m, const ConvexHullSpans& output,
           std::span<std::byte> scratch, const ConvexHullOptions& options, PoolReport* report);

enum class Step : u8 { added, finished };

template <bool Fixed>
class Builder {
  public:
    using Hull = std::conditional_t<Fixed, FixedHull, ConvexHull>;
    bool fits(const ConvexHullSpans& output);

    // At most half the tolerance goes to merging faces: a merge can tilt a plane over a
    // point already discarded using the other half of the tolerance.
    Builder(std::span<const Vec3d> points_m, f64 tolerance_m, f64 precision_m,
            f64 merge_tolerance_m, Workspace& work)
        : work_(work), points_m_(points_m), tolerance_m_(0.5 * tolerance_m),
          merge_thickness_m_(0.5 * merge_tolerance_m), precision_m_(precision_m) {
        if constexpr (Fixed) {
            const usize n = points_m.size(), f = work.faces(), e = work.edges();
            edges_.bind(work, e, "edges");
            free_edges_.bind(work, e, "free_edges");
            faces_.bind(work, f, "faces");
            free_faces_.bind(work, f, "free_faces");
            conflict_next_.bind(work, n, "conflict_next");
            point_mark_.bind(work, n, "point_mark");
            is_listed_.bind(work, n, "is_listed");
            was_added_.bind(work, n, "was_added");
            heap_.bind(work, std::min<usize>(2 * f, none), "heap");
            pending_pushes_.bind(work, f, "pending_pushes");
            recheck_.bind(work, n, "recheck");
            horizon_.bind(work, e, "horizon");
            new_faces_.bind(work, f, "new_faces");
            removed_faces_.bind(work, f, "removed_faces");
            touched_faces_.bind(work, f, "touched_faces");
            affected_faces_.bind(work, f, "affected_faces");
            candidates_.bind(work, f, "candidates");
            walk_.bind(work, f, "walk");
            if (work.exhausted) return;
        }
        conflict_next_.assign(points_m.size(), none);
        point_mark_.assign(points_m.size(), 0);
        is_listed_.assign(points_m.size(), false);
        was_added_.assign(points_m.size(), false);
        HX_ASSERT(tolerance_m >= precision_m);
        HX_ASSERT(merge_tolerance_m >= precision_m && merge_tolerance_m <= tolerance_m);
        HX_ASSERT(precision_m > 0.0);
        HX_ASSERT(std::isfinite(tolerance_m));
    }

    bool build(const std::array<u32, 4>& simplex, u32 vertex_count_max);

    bool is_vertex_count_limited() const noexcept {
        return is_vertex_count_limited_;
    }

    // False when a plane offset does not fit in f32.
    [[nodiscard]] bool write(std::span<const Vec3> points_m, Hull& hull);

  private:
    [[nodiscard]] bool write_planes(Hull& hull) const;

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

    Workspace& work_;
    std::span<const Vec3d> points_m_;
    f64 tolerance_m_;
    f64 merge_thickness_m_;
    f64 precision_m_;
    Array<Fixed, Edge> edges_;
    Array<Fixed, u32> free_edges_;
    Array<Fixed, Face> faces_;
    Array<Fixed, u32> free_faces_;
    Array<Fixed, u32> conflict_next_;
    Array<Fixed, u32> point_mark_;
    Array<Fixed, bool> is_listed_;
    Array<Fixed, bool> was_added_;
    Array<Fixed, HeapEntry> heap_;
    Array<Fixed, u32> pending_pushes_;
    Array<Fixed, u32> recheck_;
    Array<Fixed, HorizonEdge> horizon_;
    Array<Fixed, u32> new_faces_;
    Array<Fixed, u32> removed_faces_;
    Array<Fixed, u32> touched_faces_;
    Array<Fixed, u32> affected_faces_;
    Array<Fixed, u32> candidates_;
    Array<Fixed, HorizonStep> walk_;
    u32 stamp_ = 0;
    u32 mark_ = 0;
    bool is_vertex_count_limited_ = false;
};

}
