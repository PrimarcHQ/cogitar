// Exact predicates follow Jonathan Shewchuk's "Adaptive Precision Floating-Point Arithmetic and
// Fast Robust Geometric Predicates" (public domain): the error bounds and the nonoverlapping
// expansion sums and products. The Delaunay sweep adapts delaunator-cpp c1521f6 (MIT), and the ear
// clipper adapts earcut.hpp 2fbafad (ISC), without its z-order index; see THIRD_PARTY_NOTICES.md.

#include "cogitar/base/assert.hpp"
#include "cogitar/math/triangulation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace hx::math {
namespace {

using Expansion = std::vector<f64>;

constexpr f64 half_epsilon = 0x1p-53;
constexpr f64 orient_error_bound = (3.0 + 16.0 * half_epsilon) * half_epsilon;
constexpr f64 incircle_error_bound = (10.0 + 96.0 * half_epsilon) * half_epsilon;

void two_sum(f64 a, f64 b, f64& sum, f64& tail) noexcept {
    sum = a + b;
    const f64 b_virtual = sum - a;
    const f64 a_virtual = sum - b_virtual;
    tail = (a - a_virtual) + (b - b_virtual);
}

// The fused multiply-add rounds once, so it recovers the product's rounding error exactly.
void two_product(f64 a, f64 b, f64& product, f64& tail) noexcept {
    product = a * b;
    tail = std::fma(a, b, -product);
}

void append_nonzero(Expansion& e, f64 v) {
    if (v != 0.0) e.push_back(v);
}

Expansion grow(const Expansion& e, f64 b) {
    Expansion out;
    out.reserve(e.size() + 1);
    f64 carry = b;
    for (const f64 component : e) {
        f64 sum, tail;
        two_sum(carry, component, sum, tail);
        append_nonzero(out, tail);
        carry = sum;
    }
    append_nonzero(out, carry);
    return out;
}

Expansion add(const Expansion& a, const Expansion& b) {
    Expansion out = a;
    for (const f64 component : b) out = grow(out, component);
    return out;
}

Expansion negate(Expansion e) {
    for (f64& component : e) component = -component;
    return e;
}

Expansion scale(const Expansion& e, f64 b) {
    Expansion out;
    out.reserve(2 * e.size());
    f64 carry = 0.0;
    for (const f64 component : e) {
        f64 product, tail;
        two_product(component, b, product, tail);
        f64 sum, sum_tail;
        two_sum(carry, tail, sum, sum_tail);
        append_nonzero(out, sum_tail);
        two_sum(product, sum, carry, sum_tail);
        append_nonzero(out, sum_tail);
    }
    append_nonzero(out, carry);
    return out;
}

Expansion multiply(const Expansion& a, const Expansion& b) {
    Expansion out;
    for (const f64 component : b) out = add(out, scale(a, component));
    return out;
}

Expansion difference(f64 a, f64 b) {
    f64 sum, tail;
    two_sum(a, -b, sum, tail);
    Expansion out;
    append_nonzero(out, tail);
    append_nonzero(out, sum);
    return out;
}

// Components grow in magnitude and do not overlap, so the last one carries the sign.
f64 estimate(const Expansion& e) noexcept { return e.empty() ? 0.0 : e.back(); }

f64 orient2d_exact(Vec2d a, Vec2d b, Vec2d c) {
    const Expansion adx = difference(a.x, c.x), ady = difference(a.y, c.y);
    const Expansion bdx = difference(b.x, c.x), bdy = difference(b.y, c.y);
    return estimate(add(multiply(adx, bdy), negate(multiply(ady, bdx))));
}

// The result is invariant under a uniform power-of-two scale, so large inputs are brought down to
// keep the degree-four products finite. Without it the products overflow to infinity and the sum
// turns into NaN, which carries no sign.
f64 incircle_exact(Vec2d a, Vec2d b, Vec2d c, Vec2d d) {
    constexpr int exponent_limit = 64;
    int largest = 0;
    for (const f64 v : {a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y}) {
        if (v != 0.0) largest = std::max(largest, std::ilogb(v));
    }
    if (largest > exponent_limit) {
        const int shift = exponent_limit - largest;
        const auto down = [&](Vec2d q) { return Vec2d{std::ldexp(q.x, shift), std::ldexp(q.y, shift)}; };
        a = down(a);
        b = down(b);
        c = down(c);
        d = down(d);
    }
    const Expansion adx = difference(a.x, d.x), ady = difference(a.y, d.y);
    const Expansion bdx = difference(b.x, d.x), bdy = difference(b.y, d.y);
    const Expansion cdx = difference(c.x, d.x), cdy = difference(c.y, d.y);
    const auto cross = [](const Expansion& px, const Expansion& py, const Expansion& qx,
                          const Expansion& qy) {
        return add(multiply(px, qy), negate(multiply(py, qx)));
    };
    const auto lift = [](const Expansion& x, const Expansion& y) {
        return add(multiply(x, x), multiply(y, y));
    };
    const Expansion det = add(add(multiply(lift(adx, ady), cross(bdx, bdy, cdx, cdy)),
                                  multiply(lift(bdx, bdy), cross(cdx, cdy, adx, ady))),
                              multiply(lift(cdx, cdy), cross(adx, ady, bdx, bdy)));
    return estimate(det);
}


struct Node {
    f64 x, y;
    u32 index;
    bool removed = false;
    Node* prev = nullptr;
    Node* next = nullptr;
};

class EarClipper {
public:
    std::vector<u32> triangles;

    // Returns false when the input had no area to clip.
    bool run(std::span<const Vec2d> vertices, std::span<const u32> ring_sizes) {
        usize first = 0;
        Node* outer = nullptr;
        std::vector<Node*> hole_queue;
        for (usize r = 0; r < ring_sizes.size(); ++r) {
            Node* list = link_ring(vertices, first, ring_sizes[r], r == 0);
            first += ring_sizes[r];
            if (r == 0) {
                outer = list;
            } else if (list != nullptr && list != list->next) {
                hole_queue.push_back(leftmost(list));
            }
        }
        if (outer == nullptr || outer->prev == outer->next) return false;
        if (!hole_queue.empty()) outer = eliminate_holes(hole_queue, outer);
        clip(outer);
        return !triangles.empty();
    }

private:
    std::deque<Node> nodes_;
    bool filtered_out_ = false;

    Node* make(u32 index, f64 x, f64 y) {
        nodes_.push_back(Node{x, y, index});
        return &nodes_.back();
    }

    // Negative for a left turn, so a convex corner of the counter-clockwise outline is negative.
    // Exact, so collinear runs are removed and never mistaken for slivers.
    static f64 area(const Node* p, const Node* q, const Node* r) {
        return -orient2d({p->x, p->y}, {q->x, q->y}, {r->x, r->y});
    }
    static bool equals(const Node* a, const Node* b) { return a->x == b->x && a->y == b->y; }

    // Decided by the exact turn at the lowest-leftmost vertex, which is always a convex corner, so
    // a sliver whose rounded area sum vanishes still gets its true winding. A ring that is
    // collinear at every such vertex has no area and either answer will do.
    static bool counter_clockwise(std::span<const Vec2d> ring) {
        const usize n = ring.size();
        usize low = 0;
        for (usize i = 1; i < n; ++i) {
            if (ring[i].x < ring[low].x || (ring[i].x == ring[low].x && ring[i].y < ring[low].y)) low = i;
        }
        const auto same = [&](usize i, usize j) { return ring[i].x == ring[j].x && ring[i].y == ring[j].y; };
        for (usize i = 0; i < n; ++i) {
            if (!same(i, low)) continue;
            usize before = (i + n - 1) % n, after = (i + 1) % n;
            for (usize step = 0; step < n && same(before, i); ++step) before = (before + n - 1) % n;
            for (usize step = 0; step < n && same(after, i); ++step) after = (after + 1) % n;
            const f64 turn = orient2d(ring[before], ring[i], ring[after]);
            if (turn != 0.0) return turn > 0.0;
        }
        return true;
    }

    Node* link_ring(std::span<const Vec2d> vertices, usize first, u32 size, bool outline) {
        const bool ccw = counter_clockwise(vertices.subspan(first, size));
        Node* last = nullptr;
        const auto push = [&](u32 i) {
            const Vec2d& v = vertices[first + i];
            Node* p = make(static_cast<u32>(first + i), v.x, v.y);
            if (last == nullptr) {
                p->prev = p->next = p;
            } else {
                p->next = last->next;
                p->prev = last;
                last->next->prev = p;
                last->next = p;
            }
            last = p;
        };
        // The outline runs counter-clockwise and holes clockwise, which the bridge search needs.
        if (outline == ccw) {
            for (u32 i = 0; i < size; ++i) push(i);
        } else {
            for (u32 i = size; i-- > 0;) push(i);
        }
        if (last != nullptr && equals(last, last->next)) {
            remove(last);
            last = last->next;
        }
        return last;
    }

    static void remove(Node* p) {
        HX_ASSERT(p->prev->next == p && p->next->prev == p);
        p->removed = true;
        p->next->prev = p->prev;
        p->prev->next = p->next;
    }

    static Node* leftmost(Node* start) {
        Node* best = start;
        for (Node* p = start->next; p != start; p = p->next) {
            if (p->x < best->x || (p->x == best->x && p->y < best->y)) best = p;
        }
        return best;
    }

    // Removes collinear and coincident points. With an explicit end only the window around a cut
    // is healed, which keeps bridge insertion linear in the window rather than the ring.
    Node* filter(Node* start, Node* end = nullptr) {
        if (start == nullptr) return start;
        const bool full = end == nullptr;
        if (full) end = start;
        Node* p = start;
        bool again;
        do {
            again = false;
            if (p != p->next && (equals(p, p->next) || area(p->prev, p, p->next) == 0)) {
                if (full || p == end) end = p->prev;
                filtered_out_ = true;
                remove(p);
                p = p->prev;
                again = true;
            } else if (full || p != end) {
                p = p->next;
                again = !full;
            }
        } while (again || p != end);
        return end;
    }

    // Ring neighbours are usually spatial neighbours too. Store a hierarchy of contiguous
    // runs, not a second sorted list: there is no quantisation and no extra ordering of ties.
    struct Run {
        f64 min_x, max_x, min_y, max_y;
        usize first, end, skip;
    };
    std::vector<Node*> candidates_;
    std::vector<Run> runs_;

    void index_run(usize first, usize end) {
        // Halving the range costs at most one pending parent per bit of the count.
        std::array<usize, std::numeric_limits<usize>::digits> parents;
        usize depth = 0;
        for (;;) {
            while (end - first > 8) {
                HX_ASSERT(depth < parents.size());
                parents[depth++] = runs_.size();
                runs_.push_back({0, 0, 0, 0, first, end, 0});
                end = first + (end - first) / 2;
            }
            const Node* p = candidates_[first];
            Run run{p->x, p->x, p->y, p->y, first, end, runs_.size() + 1};
            for (usize i = first + 1; i < end; ++i) {
                p = candidates_[i];
                run.min_x = std::min(run.min_x, p->x);
                run.max_x = std::max(run.max_x, p->x);
                run.min_y = std::min(run.min_y, p->y);
                run.max_y = std::max(run.max_y, p->y);
            }
            runs_.push_back(run);
            while (depth != 0) {
                const usize slot = parents[depth - 1];
                Run& parent = runs_[slot];
                if (end < parent.end) {
                    first = end;
                    end = parent.end;
                    break;
                }
                const Run& left = runs_[slot + 1];
                const Run& right = runs_[left.skip];
                parent.min_x = std::min(left.min_x, right.min_x);
                parent.max_x = std::max(left.max_x, right.max_x);
                parent.min_y = std::min(left.min_y, right.min_y);
                parent.max_y = std::max(left.max_y, right.max_y);
                // Only leaves test blockers; an internal range would rescan both children.
                parent.end = parent.first;
                parent.skip = runs_.size();
                --depth;
            }
            if (depth == 0) return;
        }
    }

    void clip(Node* ear) {
        // Cuts only remove vertices, so stale bounds remain conservative. A split makes new
        // bridge nodes but ends this walk; each child clip rebuilds for its own ring.
        runs_.clear();
        candidates_.clear();
        if (nodes_.size() >= 64) {
            candidates_.reserve(nodes_.size());
            candidates_.push_back(ear);
            for (Node* p = ear->next; p != ear; p = p->next) candidates_.push_back(p);
            // A split leaves at least four candidates per leaf.
            runs_.reserve(candidates_.size() / 2 + 1);
            index_run(0, candidates_.size());
        }
        Node* stop = ear;
        bool cured = false;
        while (ear->prev != ear->next) {
            Node* prev = ear->prev;
            Node* next = ear->next;
            if (area(prev, ear, next) < 0 && is_ear(ear)) {
                triangles.push_back(prev->index);
                triangles.push_back(ear->index);
                triangles.push_back(next->index);
                remove(ear);
                ear = stop = next;
                continue;
            }
            ear = next;
            if (ear == stop) {
                // Each filter pass can expose new ears, so repeat while it removes anything.
                filtered_out_ = false;
                ear = filter(ear);
                if (filtered_out_) {
                    stop = ear;
                    continue;
                }
                if (!cured) {
                    ear = cure_local_intersections(ear);
                    stop = ear;
                    cured = true;
                    continue;
                }
                split(ear);
                break;
            }
        }
    }

    static bool in_triangle(const Node* a, const Node* b, const Node* c, const Node* p) {
        return (c->x - p->x) * (a->y - p->y) >= (a->x - p->x) * (c->y - p->y) &&
               (a->x - p->x) * (b->y - p->y) >= (b->x - p->x) * (a->y - p->y) &&
               (b->x - p->x) * (c->y - p->y) >= (c->x - p->x) * (b->y - p->y);
    }

    bool is_ear(const Node* ear) const {
        const Node* a = ear->prev;
        const Node* c = ear->next;
        const f64 min_x = std::min({a->x, ear->x, c->x}), max_x = std::max({a->x, ear->x, c->x});
        const f64 min_y = std::min({a->y, ear->y, c->y}), max_y = std::max({a->y, ear->y, c->y});
        const auto blocks = [&](const Node* p) {
            return p->x >= min_x && p->x <= max_x && p->y >= min_y && p->y <= max_y &&
                   !equals(a, p) && in_triangle(a, ear, c, p) && area(p->prev, p, p->next) >= 0;
        };
        if (runs_.empty()) {
            for (const Node* p = c->next; p != a; p = p->next) {
                if (blocks(p)) return false;
            }
            return true;
        }
        for (usize i = 0; i < runs_.size();) {
            const Run& run = runs_[i];
            if (run.max_x < min_x || run.min_x > max_x || run.max_y < min_y || run.min_y > max_y) {
                i = run.skip;
                continue;
            }
            for (usize j = run.first; j < run.end; ++j) {
                const Node* p = candidates_[j];
                if (!p->removed && p != ear && p != c && p != a && blocks(p)) return false;
            }
            ++i;
        }
        return true;
    }

    Node* cure_local_intersections(Node* start) {
        Node* p = start;
        bool cured = false;
        do {
            Node* a = p->prev;
            Node* b = p->next->next;
            // Collinear touches are not crossings, hence no boundary.
            if (intersects(a, p, p->next, b, false) && locally_inside(a, b) &&
                locally_inside(b, a)) {
                triangles.push_back(a->index);
                triangles.push_back(p->index);
                triangles.push_back(b->index);
                remove(p);
                remove(p->next);
                p = start = b;
                cured = true;
            }
            p = p->next;
        } while (p != start);
        return cured ? filter(p) : p;
    }

    void split(Node* start) {
        Node* a = start;
        do {
            for (Node* b = a->next->next; b != a->prev; b = b->next) {
                if (a->index != b->index && is_valid_diagonal(a, b)) {
                    Node* c = split_polygon(a, b);
                    a = filter(a, a->next);
                    c = filter(c, c->next);
                    clip(a);
                    clip(c);
                    return;
                }
            }
            a = a->next;
        } while (a != start);
    }

    Node* eliminate_holes(std::vector<Node*>& queue, Node* outer) {
        // Equal leftmost points tie-break on slope so the bridge lands on the shared point.
        std::ranges::sort(queue, [](const Node* a, const Node* b) {
            if (a->x != b->x) return a->x < b->x;
            if (a->y != b->y) return a->y < b->y;
            const f64 adx = a->next->x - a->x, ady = a->next->y - a->y;
            const f64 bdx = b->next->x - b->x, bdy = b->next->y - b->y;
            const bool a_flat = adx == 0 && ady == 0, b_flat = bdx == 0 && bdy == 0;
            if (a_flat != b_flat) return a_flat;
            return ady * bdx < bdy * adx;
        });
        for (Node* hole : queue) {
            Node* bridge = find_hole_bridge(hole, outer);
            if (bridge == nullptr) continue;
            Node* reverse = split_polygon(bridge, hole);
            filter(reverse, reverse->next);
            outer = filter(bridge, bridge->next);
        }
        return filter(outer);
    }

    // David Eberly's method: cast a ray left from the hole's leftmost point, then pick the
    // visible vertex of least angle among those inside the triangle it sweeps.
    Node* find_hole_bridge(Node* hole, Node* outer) {
        const f64 hx = hole->x, hy = hole->y;
        f64 qx = -std::numeric_limits<f64>::max();
        Node* m = nullptr;
        if (equals(hole, outer)) return outer;
        Node* p = outer;
        do {
            if (equals(hole, p->next)) return p->next;
            if (hy <= p->y && hy >= p->next->y && p->next->y != p->y) {
                const f64 x = p->x + (hy - p->y) * (p->next->x - p->x) / (p->next->y - p->y);
                if (x <= hx && x > qx) {
                    qx = x;
                    m = p->x < p->next->x ? p : p->next;
                    if (x == hx) return m;
                }
            }
            p = p->next;
        } while (p != outer);
        if (m == nullptr) return nullptr;

        const f64 mx = m->x, my = m->y;
        f64 tan_min = std::numeric_limits<f64>::max();
        p = outer;
        const Node ray_start{hy < my ? hx : qx, hy, 0};
        const Node ray_end{hy < my ? qx : hx, hy, 0};
        const Node apex{mx, my, 0};
        do {
            if (hx >= p->x && p->x >= mx && hx != p->x && in_triangle(&ray_start, &apex, &ray_end, p)) {
                const f64 tangent = std::abs(hy - p->y) / (hx - p->x);
                // A hole touching a horizontal outline edge bridges along it, which
                // locally_inside rejects as collinear.
                if ((locally_inside(p, hole) || (p->y == hy && p->next->y == hy && p->next->x > hx)) &&
                    (tangent < tan_min ||
                     (tangent == tan_min &&
                      (p->x > m->x || (p->x == m->x && sector_contains_sector(m, p)))))) {
                    m = p;
                    tan_min = tangent;
                }
            }
            p = p->next;
        } while (p != outer);
        return m;
    }

    static bool sector_contains_sector(const Node* m, const Node* p) {
        return area(m->prev, m, p->prev) < 0 && area(p->next, m, m->next) < 0;
    }

    bool is_valid_diagonal(const Node* a, const Node* b) {
        const bool zero_length =
            equals(a, b) && area(a->prev, a, a->next) > 0 && area(b->prev, b, b->next) > 0;
        return a->next->index != b->index &&
               (zero_length || (locally_inside(a, b) && locally_inside(b, a) &&
                                (area(a->prev, a, b->prev) != 0.0 || area(a, b->prev, b) != 0.0))) &&
               !intersects_polygon(a, b) && (zero_length || middle_inside(a, b));
    }

    static bool on_segment(const Node* p, const Node* q, const Node* r) {
        return q->x <= std::max(p->x, r->x) && q->x >= std::min(p->x, r->x) &&
               q->y <= std::max(p->y, r->y) && q->y >= std::min(p->y, r->y);
    }

    static bool intersects(const Node* p1, const Node* q1, const Node* p2, const Node* q2,
                           bool include_boundary = true) {
        const f64 o1 = area(p1, q1, p2), o2 = area(p1, q1, q2);
        const f64 o3 = area(p2, q2, p1), o4 = area(p2, q2, q1);
        if (((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) && ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0))) {
            return true;
        }
        if (!include_boundary) return false;
        return (o1 == 0 && on_segment(p1, p2, q1)) || (o2 == 0 && on_segment(p1, q2, q1)) ||
               (o3 == 0 && on_segment(p2, p1, q2)) || (o4 == 0 && on_segment(p2, q1, q2));
    }

    static bool intersects_polygon(const Node* a, const Node* b) {
        const Node* p = a;
        do {
            if (p->index != a->index && p->next->index != a->index && p->index != b->index &&
                p->next->index != b->index && intersects(p, p->next, a, b)) {
                return true;
            }
            p = p->next;
        } while (p != a);
        return false;
    }

    static bool locally_inside(const Node* a, const Node* b) {
        return area(a->prev, a, a->next) < 0 ? area(a, b, a->next) >= 0 && area(a, a->prev, b) >= 0
                                             : area(a, b, a->prev) < 0 || area(a, a->next, b) < 0;
    }

    static bool middle_inside(const Node* a, const Node* b) {
        const Node* p = a;
        bool inside = false;
        const f64 px = (a->x + b->x) / 2, py = (a->y + b->y) / 2;
        do {
            const Node* n = p->next;
            if (((p->y > py) != (n->y > py)) && (px < (n->x - p->x) * (py - p->y) / (n->y - p->y) + p->x)) {
                inside = !inside;
            }
            p = n;
        } while (p != a);
        return inside;
    }

    // Splits one ring in two when a and b share a ring, and merges two rings into one otherwise.
    Node* split_polygon(Node* a, Node* b) {
        Node* a2 = make(a->index, a->x, a->y);
        Node* b2 = make(b->index, b->x, b->y);
        Node* an = a->next;
        Node* bp = b->prev;
        HX_ASSERT(an->prev == a && bp->next == b);
        a->next = b;
        b->prev = a;
        a2->next = an;
        an->prev = a2;
        b2->next = a2;
        a2->prev = b2;
        bp->next = b2;
        b2->prev = bp;
        return b2;
    }
};

bool finite_in_range(Vec2d p) noexcept {
    return std::abs(p.x) <= max_triangulation_coordinate_m &&
           std::abs(p.y) <= max_triangulation_coordinate_m;
}

std::vector<Vec2d> widen(std::span<const Vec2> points) {
    std::vector<Vec2d> out;
    out.reserve(points.size());
    for (const Vec2 p : points) out.push_back({static_cast<f64>(p.x), static_cast<f64>(p.y)});
    return out;
}


constexpr u32 none = no_halfedge;

u32 next_in_triangle(u32 h) noexcept { return h - h % 3 + (h + 1) % 3; }
u32 prev_in_triangle(u32 h) noexcept { return h - h % 3 + (h + 2) % 3; }

f64 squared_distance_m2(Vec2d a, Vec2d b) noexcept {
    const f64 dx = a.x - b.x, dy = a.y - b.y;
    return dx * dx + dy * dy;
}

f64 circumradius_squared_m2(Vec2d a, Vec2d b, Vec2d c) noexcept {
    const f64 dx = b.x - a.x, dy = b.y - a.y, ex = c.x - a.x, ey = c.y - a.y;
    const f64 bl = dx * dx + dy * dy, cl = ex * ex + ey * ey, d = dx * ey - dy * ex;
    if (bl > 0.0 && cl > 0.0 && d != 0.0) {
        const f64 x = (ey * bl - dy * cl) * 0.5 / d, y = (dx * cl - ex * bl) * 0.5 / d;
        return x * x + y * y;
    }
    return std::numeric_limits<f64>::infinity();
}

Vec2d circumcentre(Vec2d a, Vec2d b, Vec2d c) noexcept {
    const f64 dx = b.x - a.x, dy = b.y - a.y, ex = c.x - a.x, ey = c.y - a.y;
    const f64 bl = dx * dx + dy * dy, cl = ex * ex + ey * ey, d = dx * ey - dy * ex;
    return {a.x + (ey * bl - dy * cl) * 0.5 / d, a.y + (dx * cl - ex * bl) * 0.5 / d};
}

// Monotonic in the true angle without trigonometry.
f64 pseudo_angle(f64 dx, f64 dy) noexcept {
    const f64 scale = std::abs(dx) + std::abs(dy);
    if (scale == 0.0) return 0.0;
    const f64 p = dx / scale;
    return (dy > 0.0 ? 3.0 - p : 1.0 + p) / 4.0;
}

class Mesh {
public:
    // A non-empty order replaces the radial insertion order, which tests use to push every point
    // through the located-insertion path. It must list each point once and hold no duplicates.
    explicit Mesh(std::span<const Vec2d> points, std::span<const u32> order = {})
        : p_(points), order_(order) {}

    TriangulationStatus build();
    // Rebuilds nothing on failure; callers discard the mesh when this is not ok.
    TriangulationStatus constrain(std::span<const Edge2> constraints);

    std::vector<u32> tri, he, hull;

private:
    std::span<const Vec2d> p_;
    std::span<const u32> order_;
    std::vector<u32> hull_prev_, hull_next_, hull_tri_, hash_, stack_, vert_he_;
    std::vector<u8> locked_;
    Vec2d centre_{};
    u32 hash_size_ = 0, hull_start_ = 0;

    bool visible(u32 from, u32 a, u32 b) const noexcept {
        return orient2d(p_[from], p_[a], p_[b]) < 0.0;
    }
    u32 hash_key(Vec2d q) const noexcept {
        const f64 angle = pseudo_angle(q.x - centre_.x, q.y - centre_.y);
        return static_cast<u32>(std::floor(angle * hash_size_)) % hash_size_;
    }
    void join(u32 a, u32 b) noexcept {
        he[a] = b;
        if (b != none) he[b] = a;
    }
    u32 add_triangle(u32 i0, u32 i1, u32 i2, u32 a, u32 b, u32 c);
    bool illegal(u32 a) const noexcept;
    void flip(u32 a);
    u32 legalize(u32 a);
    bool insert_located(u32 i);
    void split_triangle(u32 t, u32 i);
    void split_edge(u32 h, u32 i);
    void refresh_hull_tri();

    template <class F>
    bool around(u32 vertex, F&& visit) const;
    u32 find_halfedge(u32 from, u32 to) const;
    TriangulationStatus insert_constraint(u32 a, u32 b, u32& reached);
    TriangulationStatus remove_crossings(u32 a, u32 b, std::vector<Edge2>& queue);
    void restore_delaunay();
};

u32 Mesh::add_triangle(u32 i0, u32 i1, u32 i2, u32 a, u32 b, u32 c) {
    const u32 t = static_cast<u32>(tri.size());
    tri.insert(tri.end(), {i0, i1, i2});
    he.insert(he.end(), {none, none, none});
    join(t, a);
    join(t + 1, b);
    join(t + 2, c);
    return t;
}

// With the quad's far corner p1 strictly inside the circle of triangle (p0, pr, pl), flipping is
// the only way to make the edge locally Delaunay. Locked (constrained) edges never flip.
bool Mesh::illegal(u32 a) const noexcept {
    const u32 b = he[a];
    if (b == none || (!locked_.empty() && locked_[a] != 0)) return false;
    const u32 p0 = tri[prev_in_triangle(a)], pr = tri[a], pl = tri[next_in_triangle(a)];
    const u32 p1 = tri[prev_in_triangle(b)];
    return incircle(p_[p0], p_[pr], p_[pl], p_[p1]) > 0.0;
}

void Mesh::flip(u32 a) {
    const u32 b = he[a];
    const u32 ar = prev_in_triangle(a), al = next_in_triangle(a);
    const u32 bl = prev_in_triangle(b), br = next_in_triangle(b);
    const u32 p0 = tri[ar], pr = tri[a], pl = tri[al], p1 = tri[bl];
    tri[a] = p1;
    tri[b] = p0;
    const u32 hbl = he[bl];
    if (hbl == none && !hull_tri_.empty()) hull_tri_[p1] = a;
    join(a, hbl);
    join(b, he[ar]);
    join(ar, bl);
    if (!locked_.empty()) {
        const u8 outer_a = locked_[bl], outer_b = locked_[ar];
        locked_[a] = outer_a;
        locked_[b] = outer_b;
        locked_[ar] = locked_[bl] = 0;
    }
    if (!vert_he_.empty()) {
        vert_he_[p0] = b;
        vert_he_[p1] = a;
        vert_he_[pl] = al;
        vert_he_[pr] = br;
    }
}

// Flips edges that fail the empty-circle test around a newly added point. Returns the halfedge the
// sweep records as the new point's hull edge, as the reference sweep does.
u32 Mesh::legalize(u32 a) {
    u32 depth = 0, ar = 0;
    stack_.clear();
    while (true) {
        ar = prev_in_triangle(a);
        if (!illegal(a)) {
            if (depth == 0) break;
            a = stack_[--depth];
            continue;
        }
        const u32 b = he[a];
        const u32 br = next_in_triangle(b);
        flip(a);
        if (depth < stack_.size()) {
            stack_[depth] = br;
        } else {
            stack_.push_back(br);
        }
        ++depth;
    }
    return ar;
}

void Mesh::refresh_hull_tri() {
    for (u32 h = 0; h < he.size(); ++h) {
        if (he[h] == none) hull_tri_[tri[h]] = h;
    }
}

void Mesh::split_triangle(u32 t, u32 i) {
    const u32 base = 3 * t;
    const u32 a = tri[base], b = tri[base + 1], c = tri[base + 2];
    const u32 o1 = he[base + 1], o2 = he[base + 2];
    const u32 t1 = static_cast<u32>(tri.size()), t2 = t1 + 3;
    tri[base + 2] = i;
    tri.insert(tri.end(), {b, c, i, c, a, i});
    he.insert(he.end(), {none, none, none, none, none, none});
    join(base + 1, t1 + 2);
    join(base + 2, t2 + 1);
    join(t1 + 1, t2 + 2);
    join(t1, o1);
    join(t2, o2);
    legalize(base);
    legalize(t1);
    legalize(t2);
}

// Splits halfedge h, and the triangle across it, at a point lying exactly on the edge.
void Mesh::split_edge(u32 h, u32 i) {
    const u32 t = h / 3, base = 3 * t, k = h - base;
    const u32 a = tri[h], b = tri[base + (k + 1) % 3], c = tri[base + (k + 2) % 3];
    const u32 across = he[h], obc = he[base + (k + 1) % 3], oca = he[base + (k + 2) % 3];
    const u32 t2 = static_cast<u32>(tri.size());
    std::array<u32, 3> t1_vertices{a, i, c};
    for (u32 s = 0; s < 3; ++s) tri[base + s] = t1_vertices[s];
    tri.insert(tri.end(), {i, b, c});
    he.insert(he.end(), {none, none, none});
    join(base + 1, t2 + 2);
    join(base + 2, oca);
    join(t2 + 1, obc);
    if (across == none) {
        he[base] = none;
        he[t2] = none;
        hull_next_[a] = i;
        hull_prev_[i] = a;
        hull_next_[i] = b;
        hull_prev_[b] = i;
        hash_[hash_key(p_[i])] = i;
    } else {
        const u32 u = across / 3, ubase = 3 * u, m = across - ubase;
        const u32 d = tri[ubase + (m + 2) % 3];
        const u32 oad = he[ubase + (m + 1) % 3], odb = he[ubase + (m + 2) % 3];
        const u32 u2 = static_cast<u32>(tri.size());
        const std::array<u32, 3> u1_vertices{b, i, d};
        for (u32 s = 0; s < 3; ++s) tri[ubase + s] = u1_vertices[s];
        tri.insert(tri.end(), {i, a, d});
        he.insert(he.end(), {none, none, none});
        join(ubase + 1, u2 + 2);
        join(ubase + 2, odb);
        join(u2 + 1, oad);
        join(base, u2);
        join(t2, ubase);
        legalize(ubase + 2);
        legalize(u2 + 1);
    }
    legalize(base + 2);
    legalize(t2 + 1);
}

// Fallback for a point the sweep order failed to put outside the hull, which only happens when
// rounding reorders points at almost equal distance.
bool Mesh::insert_located(u32 i) {
    const Vec2d q = p_[i];
    u32 t = static_cast<u32>(tri.size() / 3) - 1;
    const usize step_limit = 3 * tri.size() + 16;
    for (usize step = 0; step < step_limit; ++step) {
        const u32 base = 3 * t;
        u32 exit = none;
        std::array<f64, 3> o{};
        for (u32 s = 0; s < 3; ++s) {
            o[s] = orient2d(p_[tri[base + s]], p_[tri[base + (s + 1) % 3]], q);
            if (o[s] < 0.0 && exit == none) exit = base + s;
        }
        if (exit != none) {
            if (he[exit] == none) return false;
            t = he[exit] / 3;
            continue;
        }
        const int zeros = (o[0] == 0.0) + (o[1] == 0.0) + (o[2] == 0.0);
        if (zeros > 1) return false;
        if (zeros == 0) {
            split_triangle(t, i);
        } else {
            split_edge(base + static_cast<u32>(o[0] == 0.0 ? 0 : o[1] == 0.0 ? 1 : 2), i);
        }
        refresh_hull_tri();
        return true;
    }
    return false;
}

TriangulationStatus Mesh::build() {
    const u32 n = static_cast<u32>(p_.size());
    Vec2d lo = p_[0], hi = p_[0];
    for (const Vec2d q : p_) {
        lo = {std::min(lo.x, q.x), std::min(lo.y, q.y)};
        hi = {std::max(hi.x, q.x), std::max(hi.y, q.y)};
    }
    const Vec2d middle{(lo.x + hi.x) / 2, (lo.y + hi.y) / 2};

    u32 i0 = 0, i1 = none, i2 = none;
    f64 best_m2 = std::numeric_limits<f64>::infinity();
    for (u32 i = 0; i < n; ++i) {
        const f64 d_m2 = squared_distance_m2(middle, p_[i]);
        if (d_m2 < best_m2) {
            i0 = i;
            best_m2 = d_m2;
        }
    }
    best_m2 = std::numeric_limits<f64>::infinity();
    for (u32 i = 0; i < n; ++i) {
        const f64 d_m2 = squared_distance_m2(p_[i0], p_[i]);
        if (i != i0 && d_m2 > 0.0 && d_m2 < best_m2) {
            i1 = i;
            best_m2 = d_m2;
        }
    }
    if (i1 == none) return TriangulationStatus::duplicate_points;

    // The seed triangle is the smallest circle through the two closest points. Exact orientation
    // rejects collinear candidates that the circumradius arithmetic cannot tell apart.
    best_m2 = std::numeric_limits<f64>::infinity();
    for (u32 i = 0; i < n; ++i) {
        if (i == i0 || i == i1) continue;
        const f64 r_m2 = circumradius_squared_m2(p_[i0], p_[i1], p_[i]);
        if ((i2 == none || r_m2 < best_m2) && orient2d(p_[i0], p_[i1], p_[i]) != 0.0) {
            i2 = i;
            best_m2 = r_m2;
        }
    }
    if (i2 == none) return TriangulationStatus::collinear_points;
    if (orient2d(p_[i0], p_[i1], p_[i2]) < 0.0) std::swap(i1, i2);

    centre_ = circumcentre(p_[i0], p_[i1], p_[i2]);
    if (!std::isfinite(centre_.x) || !std::isfinite(centre_.y)) {
        centre_ = {(p_[i0].x + p_[i1].x + p_[i2].x) / 3, (p_[i0].y + p_[i1].y + p_[i2].y) / 3};
    }

    std::vector<u32> ids(order_.begin(), order_.end());
    if (ids.empty()) {
        std::vector<f64> dist_m2(n);
        ids.resize(n);
        for (u32 i = 0; i < n; ++i) {
            dist_m2[i] = squared_distance_m2(centre_, p_[i]);
            ids[i] = i;
        }
        // Ties break on coordinates so that equal points end up adjacent.
        std::ranges::sort(ids, [&](u32 a, u32 b) {
            if (dist_m2[a] != dist_m2[b]) return dist_m2[a] < dist_m2[b];
            if (p_[a].x != p_[b].x) return p_[a].x < p_[b].x;
            return p_[a].y < p_[b].y;
        });
        for (u32 k = 1; k < n; ++k) {
            if (p_[ids[k]] == p_[ids[k - 1]]) return TriangulationStatus::duplicate_points;
        }
    }

    hash_size_ = static_cast<u32>(std::ceil(std::sqrt(static_cast<f64>(n))));
    hash_.assign(hash_size_, none);
    hull_prev_.assign(n, 0);
    hull_next_.assign(n, 0);
    hull_tri_.assign(n, 0);
    hull_start_ = i0;
    hull_next_[i0] = hull_prev_[i2] = i1;
    hull_next_[i1] = hull_prev_[i0] = i2;
    hull_next_[i2] = hull_prev_[i1] = i0;
    hull_tri_[i0] = 0;
    hull_tri_[i1] = 1;
    hull_tri_[i2] = 2;
    hash_[hash_key(p_[i0])] = i0;
    hash_[hash_key(p_[i1])] = i1;
    hash_[hash_key(p_[i2])] = i2;
    tri.reserve(static_cast<usize>(2 * n) * 3);
    he.reserve(static_cast<usize>(2 * n) * 3);
    add_triangle(i0, i1, i2, none, none, none);

    for (const u32 i : ids) {
        if (i == i0 || i == i1 || i == i2) continue;
        const Vec2d q = p_[i];

        u32 start = none;
        const u32 key = hash_key(q);
        for (u32 j = 0; j < hash_size_; ++j) {
            start = hash_[(key + j) % hash_size_];
            if (start != none && start != hull_next_[start]) break;
        }
        if (start == none || start == hull_next_[start]) start = hull_start_;
        start = hull_prev_[start];
        u32 e = start, nxt;
        while (nxt = hull_next_[e], !visible(i, e, nxt)) {
            e = nxt;
            if (e == start) {
                e = none;
                break;
            }
        }
        if (e == none) {
            if (!insert_located(i)) return TriangulationStatus::internal_failure;
            continue;
        }

        u32 t = add_triangle(e, i, hull_next_[e], none, none, hull_tri_[e]);
        hull_tri_[i] = legalize(t + 2);
        hull_tri_[e] = t;

        u32 forward = hull_next_[e];
        while (nxt = hull_next_[forward], visible(i, forward, nxt)) {
            t = add_triangle(forward, i, nxt, hull_tri_[i], none, hull_tri_[forward]);
            hull_tri_[i] = legalize(t + 2);
            hull_next_[forward] = forward;
            forward = nxt;
        }
        if (e == start) {
            while (nxt = hull_prev_[e], visible(i, nxt, e)) {
                t = add_triangle(nxt, i, e, none, hull_tri_[e], hull_tri_[nxt]);
                legalize(t + 2);
                hull_tri_[nxt] = t;
                hull_next_[e] = e;
                e = nxt;
            }
        }
        hull_prev_[i] = e;
        hull_start_ = e;
        hull_prev_[forward] = i;
        hull_next_[e] = i;
        hull_next_[i] = forward;
        hash_[hash_key(q)] = i;
        hash_[hash_key(p_[e])] = e;
    }

    u32 v = hull_start_;
    do {
        hull.push_back(v);
        v = hull_next_[v];
    } while (v != hull_start_);
    return TriangulationStatus::ok;
}


// Visits every halfedge leaving a vertex. visit returns true to stop; so does the result.
template <class F>
bool Mesh::around(u32 vertex, F&& visit) const {
    const u32 first = vert_he_[vertex];
    u32 h = first;
    do {
        if (visit(h)) return true;
        h = he[prev_in_triangle(h)];
    } while (h != none && h != first);
    if (h == first) return false;
    // The ring was cut by the hull, so the other side remains.
    for (u32 twin = he[first]; twin != none; twin = he[h]) {
        h = next_in_triangle(twin);
        if (visit(h)) return true;
    }
    return false;
}

u32 Mesh::find_halfedge(u32 from, u32 to) const {
    u32 found = none;
    around(from, [&](u32 h) {
        if (tri[next_in_triangle(h)] == to) found = h;
        return found != none;
    });
    return found;
}

// Flips the triangles that segment a-b crosses until the segment itself is an edge, in Sloan's
// way: a crossed edge flips when its quad is strictly convex, otherwise it waits.
TriangulationStatus Mesh::remove_crossings(u32 a, u32 b, std::vector<Edge2>& queue) {
    const auto side = [&](u32 v) { return orient2d(p_[a], p_[b], p_[v]); };
    usize budget = 64 * (queue.size() + 16);
    for (usize head = 0; head < queue.size(); ++head) {
        if (--budget == 0) return TriangulationStatus::internal_failure;
        const Edge2 edge = queue[head];
        u32 h = find_halfedge(edge.a, edge.b);
        if (h == none) h = find_halfedge(edge.b, edge.a);
        if (h == none) return TriangulationStatus::internal_failure;
        const u32 twin = he[h];
        const u32 u = tri[h], v = tri[next_in_triangle(h)];
        const u32 p = tri[prev_in_triangle(h)], q = tri[prev_in_triangle(twin)];
        const f64 side_u = orient2d(p_[p], p_[q], p_[u]), side_v = orient2d(p_[p], p_[q], p_[v]);
        const bool convex = (side_u > 0.0 && side_v < 0.0) || (side_u < 0.0 && side_v > 0.0);
        if (!convex) {
            queue.push_back(edge);
            continue;
        }
        flip(h);
        if ((side(p) > 0.0 && side(q) < 0.0) || (side(p) < 0.0 && side(q) > 0.0)) {
            queue.push_back({p, q});
        }
    }
    return TriangulationStatus::ok;
}

// Makes the chain of edges from a toward b exist, up to the first input point lying on the segment.
TriangulationStatus Mesh::insert_constraint(u32 a, u32 b, u32& reached) {
    const Vec2d pa = p_[a], pb = p_[b];
    u32 first_edge = none, landing = none, landing_edge = none;
    // A landing is b itself or a point exactly on the segment. It may be reachable only through
    // an incoming hull edge, so both far corners of every triangle around a are tried.
    const auto land = [&](u32 w, u32 edge) {
        if (w != b && (orient2d(pa, pb, p_[w]) != 0.0 ||
                       (p_[w].x - pa.x) * (pb.x - pa.x) + (p_[w].y - pa.y) * (pb.y - pa.y) <= 0.0)) {
            return false;
        }
        landing = w;
        landing_edge = edge;
        return true;
    };
    around(a, [&](u32 h) {
        const u32 u = tri[next_in_triangle(h)], v = tri[prev_in_triangle(h)];
        if (land(u, h) || land(v, prev_in_triangle(h))) return true;
        if (orient2d(pa, p_[u], pb) > 0.0 && orient2d(pa, p_[v], pb) < 0.0) {
            first_edge = next_in_triangle(h);
            return true;
        }
        return false;
    });
    if (landing != none) {
        locked_[landing_edge] = 1;
        if (he[landing_edge] != none) locked_[he[landing_edge]] = 1;
        reached = landing;
        return TriangulationStatus::ok;
    }
    if (first_edge == none) return TriangulationStatus::internal_failure;

    // Walk the strip of triangles the segment passes through, always from the right-hand vertex u
    // to the left-hand vertex v.
    std::vector<Edge2> queue;
    u32 e = first_edge;
    u32 end = none;
    while (end == none) {
        if (locked_[e] != 0) return TriangulationStatus::constraints_cross;
        const u32 u = tri[e], v = tri[next_in_triangle(e)];
        queue.push_back({u, v});
        const u32 twin = he[e];
        if (twin == none) return TriangulationStatus::internal_failure;
        const u32 w = tri[prev_in_triangle(twin)];
        const f64 o = orient2d(pa, pb, p_[w]);
        if (w == b || o == 0.0) {
            end = w;
        } else if (o > 0.0) {
            e = next_in_triangle(twin);
        } else {
            e = prev_in_triangle(twin);
        }
    }
    const TriangulationStatus status = remove_crossings(a, end, queue);
    if (status != TriangulationStatus::ok) return status;
    const u32 made = find_halfedge(a, end);
    if (made == none) return TriangulationStatus::internal_failure;
    locked_[made] = 1;
    if (he[made] != none) locked_[he[made]] = 1;
    reached = end;
    return TriangulationStatus::ok;
}

void Mesh::restore_delaunay() {
    stack_.clear();
    for (u32 h = 0; h < he.size(); ++h) {
        if (he[h] != none && h < he[h]) stack_.push_back(h);
    }
    while (!stack_.empty()) {
        const u32 a = stack_.back();
        stack_.pop_back();
        if (!illegal(a)) continue;
        const u32 b = he[a];
        const std::array<u32, 4> outer{next_in_triangle(a), next_in_triangle(b), a, b};
        flip(a);
        for (const u32 h : outer) {
            if (he[h] != none) stack_.push_back(h);
        }
    }
}

TriangulationStatus Mesh::constrain(std::span<const Edge2> constraints) {
    locked_.assign(tri.size(), 0);
    vert_he_.assign(p_.size(), none);
    for (u32 h = 0; h < tri.size(); ++h) vert_he_[tri[h]] = h;
    for (const Edge2 c : constraints) {
        u32 from = c.a;
        while (from != c.b) {
            u32 reached = from;
            const TriangulationStatus status = insert_constraint(from, c.b, reached);
            if (status != TriangulationStatus::ok) return status;
            from = reached;
        }
    }
    restore_delaunay();
    return TriangulationStatus::ok;
}

Triangulation triangulate_points(std::span<const Vec2d> points, std::span<const Edge2> constraints,
                                 std::span<const u32> order = {}) {
    Triangulation result;
    if (points.size() < 3) {
        result.status = TriangulationStatus::too_few_points;
        return result;
    }
    for (const Vec2d p : points) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !finite_in_range(p)) {
            result.status = TriangulationStatus::non_finite_coordinate;
            return result;
        }
    }
    for (const Edge2 c : constraints) {
        if (c.a >= points.size() || c.b >= points.size() || c.a == c.b) {
            result.status = TriangulationStatus::invalid_constraint;
            return result;
        }
    }
    Mesh mesh(points, order);
    TriangulationStatus status = mesh.build();
    if (status == TriangulationStatus::ok && !constraints.empty()) status = mesh.constrain(constraints);
    result.status = status;
    if (status == TriangulationStatus::ok) {
        result.triangles = std::move(mesh.tri);
        result.halfedges = std::move(mesh.he);
        result.hull = std::move(mesh.hull);
    }
    return result;
}
}

f64 orient2d(Vec2d a, Vec2d b, Vec2d c) noexcept {
    const f64 left = (a.x - c.x) * (b.y - c.y);
    const f64 right = (a.y - c.y) * (b.x - c.x);
    const f64 det = left - right;
    if (std::abs(det) > orient_error_bound * (std::abs(left) + std::abs(right))) return det;
    return orient2d_exact(a, b, c);
}

f64 incircle(Vec2d a, Vec2d b, Vec2d c, Vec2d d) noexcept {
    const f64 adx = a.x - d.x, ady = a.y - d.y, bdx = b.x - d.x, bdy = b.y - d.y;
    const f64 cdx = c.x - d.x, cdy = c.y - d.y;
    const f64 bc = bdx * cdy - cdx * bdy, ca = cdx * ady - adx * cdy, ab = adx * bdy - bdx * ady;
    const f64 alift = adx * adx + ady * ady, blift = bdx * bdx + bdy * bdy, clift = cdx * cdx + cdy * cdy;
    const f64 det = alift * bc + blift * ca + clift * ab;
    const f64 permanent = (std::abs(bdx * cdy) + std::abs(cdx * bdy)) * alift +
                          (std::abs(cdx * ady) + std::abs(adx * cdy)) * blift +
                          (std::abs(adx * bdy) + std::abs(bdx * ady)) * clift;
    if (std::abs(det) > incircle_error_bound * permanent) return det;
    return incircle_exact(a, b, c, d);
}

Triangulation delaunay_triangulate(std::span<const Vec2d> points_m, std::span<const Edge2> constraints) {
    return triangulate_points(points_m, constraints);
}

Triangulation delaunay_triangulate(std::span<const Vec2> points_m, std::span<const Edge2> constraints) {
    const std::vector<Vec2d> wide = widen(points_m);
    return triangulate_points(wide, constraints);
}

namespace detail {

Triangulation delaunay_triangulate_in_order(std::span<const Vec2d> points_m, std::span<const u32> order,
                                            std::span<const Edge2> constraints) {
    HX_CHECK(order.size() == points_m.size());
    std::vector<bool> seen(points_m.size());
    for (const u32 index : order) {
        HX_CHECK(index < seen.size() && !seen[index]);
        seen[index] = true;
    }
    return triangulate_points(points_m, constraints, order);
}

}

PolygonTriangulation triangulate_polygon(std::span<const Vec2d> vertices_m, std::span<const u32> ring_sizes) {
    PolygonTriangulation result;
    usize total = 0;
    for (const u32 size : ring_sizes) {
        if (size < 3) {
            result.status = TriangulationStatus::invalid_ring;
            return result;
        }
        total += size;
    }
    if (ring_sizes.empty() || total != vertices_m.size()) {
        result.status = TriangulationStatus::invalid_ring;
        return result;
    }
    for (const Vec2d p : vertices_m) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !finite_in_range(p)) {
            result.status = TriangulationStatus::non_finite_coordinate;
            return result;
        }
    }
    EarClipper clipper;
    if (!clipper.run(vertices_m, ring_sizes)) {
        result.status = TriangulationStatus::degenerate_polygon;
        return result;
    }
    result.triangles = std::move(clipper.triangles);
    return result;
}

PolygonTriangulation triangulate_polygon(std::span<const Vec2> vertices_m, std::span<const u32> ring_sizes) {
    const std::vector<Vec2d> wide = widen(vertices_m);
    return triangulate_polygon(wide, ring_sizes);
}

}
