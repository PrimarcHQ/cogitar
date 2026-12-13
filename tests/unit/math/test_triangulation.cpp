#include "cogitar/math/triangulation.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numbers>
#include <utility>
#include <vector>

using namespace hx;
using namespace hx::math;

// Test seam of the library, not part of the public header.
namespace hx::math::detail {
Triangulation delaunay_triangulate_in_order(std::span<const Vec2d> points_m, std::span<const u32> order,
                                            std::span<const Edge2> constraints);
}

namespace {

constexpr f64 infinity = std::numeric_limits<f64>::infinity();
constexpr f64 not_a_number = std::numeric_limits<f64>::quiet_NaN();

f64 unit(test::MathRandom& random) {
    return (static_cast<f64>(random.next_u32()) + 0.5) * 0x1p-32;
}

// Rings in one flat vertex array, with the ring sizes the API takes.
struct Shape {
    std::vector<Vec2d> vertices;
    std::vector<u32> ring_sizes;

    void add_ring(const std::vector<Vec2d>& ring) {
        vertices.insert(vertices.end(), ring.begin(), ring.end());
        ring_sizes.push_back(static_cast<u32>(ring.size()));
    }
};

f64 signed_area_m2(std::span<const Vec2d> ring) {
    f64 sum = 0;
    for (usize i = 0; i < ring.size(); ++i) {
        const Vec2d a = ring[i], b = ring[(i + 1) % ring.size()];
        sum += a.x * b.y - b.x * a.y;
    }
    return sum / 2;
}

// Even-odd over every ring, so holes subtract without special cases.
bool inside(const Shape& shape, Vec2d q) {
    bool in = false;
    usize first = 0;
    for (const u32 size : shape.ring_sizes) {
        for (usize i = 0; i < size; ++i) {
            const Vec2d a = shape.vertices[first + i], b = shape.vertices[first + (i + 1) % size];
            if ((a.y > q.y) != (b.y > q.y) && q.x < (b.x - a.x) * (q.y - a.y) / (b.y - a.y) + a.x) {
                in = !in;
            }
        }
        first += size;
    }
    return in;
}

f64 expected_area_m2(const Shape& shape) {
    f64 area = 0;
    usize first = 0;
    for (usize r = 0; r < shape.ring_sizes.size(); ++r) {
        const f64 ring = std::abs(signed_area_m2({shape.vertices.data() + first, shape.ring_sizes[r]}));
        area += r == 0 ? ring : -ring;
        first += shape.ring_sizes[r];
    }
    return area;
}

bool strictly_in_triangle(Vec2d a, Vec2d b, Vec2d c, Vec2d q) {
    return orient2d(a, b, q) > 0 && orient2d(b, c, q) > 0 && orient2d(c, a, q) > 0;
}

// The three checks together pin the cover: every triangle winds counter-clockwise, the areas add up
// to the polygon's, and random probes sit in exactly one triangle inside and none outside.
void expect_exact_cover(const Shape& shape, const std::vector<u32>& triangles, u32 seed) {
    REQUIRE(triangles.size() % 3 == 0);
    f64 area = 0;
    for (usize t = 0; t < triangles.size(); t += 3) {
        const Vec2d a = shape.vertices[triangles[t]], b = shape.vertices[triangles[t + 1]];
        const Vec2d c = shape.vertices[triangles[t + 2]];
        REQUIRE(orient2d(a, b, c) > 0);
        area += signed_area_m2(std::array{a, b, c});
    }
    const f64 expected = expected_area_m2(shape);
    CHECK(std::abs(area - expected) <= 1e-9 * expected);

    Vec2d lo = shape.vertices[0], hi = lo;
    for (const Vec2d v : shape.vertices) {
        lo = {std::min(lo.x, v.x), std::min(lo.y, v.y)};
        hi = {std::max(hi.x, v.x), std::max(hi.y, v.y)};
    }
    test::MathRandom random(seed);
    for (u32 probe = 0; probe < 4000; ++probe) {
        const Vec2d q{lo.x + unit(random) * (hi.x - lo.x), lo.y + unit(random) * (hi.y - lo.y)};
        u32 covering = 0;
        for (usize t = 0; t < triangles.size(); t += 3) {
            covering += strictly_in_triangle(shape.vertices[triangles[t]],
                                             shape.vertices[triangles[t + 1]],
                                             shape.vertices[triangles[t + 2]], q);
        }
        REQUIRE(covering == (inside(shape, q) ? 1u : 0u));
    }
}

std::vector<Vec2d> regular_ring(Vec2d centre, f64 radius, u32 count, bool counter_clockwise = true) {
    std::vector<Vec2d> ring;
    for (u32 i = 0; i < count; ++i) {
        const f64 angle = 2 * std::numbers::pi * i / count * (counter_clockwise ? 1.0 : -1.0);
        ring.push_back({centre.x + radius * std::cos(angle), centre.y + radius * std::sin(angle)});
    }
    return ring;
}

// Radius stays between half and full, so the outline is star-shaped and so simple.
std::vector<Vec2d> star_ring(test::MathRandom& random, u32 count, f64 radius) {
    std::vector<Vec2d> ring;
    for (u32 i = 0; i < count; ++i) {
        const f64 angle = 2 * std::numbers::pi * i / count;
        const f64 r = radius * (0.5 + 0.5 * unit(random));
        ring.push_back({r * std::cos(angle), r * std::sin(angle)});
    }
    return ring;
}

PolygonTriangulation run(const Shape& shape) {
    return triangulate_polygon(shape.vertices, shape.ring_sizes);
}

}

TEST_CASE("polygon_convex_ring_gives_n_minus_2_triangles_in_either_winding") {
    for (const bool counter_clockwise : {true, false}) {
        Shape shape;
        shape.add_ring(regular_ring({3, -2}, 10, 12, counter_clockwise));
        const PolygonTriangulation result = run(shape);
        REQUIRE(result.status == TriangulationStatus::ok);
        CHECK(result.triangles.size() == 3 * 10);
        expect_exact_cover(shape, result.triangles, 1);
    }
}

// A different search order must not change the first valid ear or resurrect clipped corners.
TEST_CASE("polygon_convex_chain_preserves_ear_order_across_block_boundaries") {
    for (const u32 count : {63u, 64u, 65u, 257u}) {
        Shape shape;
        std::vector<Vec2d> chain;
        for (u32 i = 0; i < count; ++i) {
            const f64 x = i;
            chain.push_back({x, x * x});
        }
        shape.add_ring(chain);
        const auto result = run(shape);
        REQUIRE(result.status == TriangulationStatus::ok);
        // Every corner is convex. Clipping from the last corner makes a fan about its predecessor.
        std::vector<u32> fan;
        for (u32 i = 0; i < count - 2; ++i) {
            fan.insert(fan.end(), {count - 2, i == 0 ? count - 1 : i - 1, i});
        }
        CHECK(result.triangles == fan);
    }
}

TEST_CASE("polygon_concave_comb_preserves_blocked_ears_across_runs") {
    Shape shape;
    std::vector<Vec2d> ring{{0, 0}, {60, 0}, {60, 1}};
    for (i32 tooth = 14; tooth >= 0; --tooth) {
        const f64 x = 4.0 * tooth;
        ring.insert(ring.end(), {{x + 3, 1}, {x + 3, 9}, {x + 1, 9}, {x + 1, 1}});
    }
    ring.push_back({0, 1});
    shape.add_ring(ring);
    const auto result = run(shape);
    REQUIRE(result.status == TriangulationStatus::ok);

    // The v1.0.3 order cuts every tooth before the fan along the base. Missing a
    // reflex blocker lets a diagonal cross a gap between teeth.
    std::vector<u32> expected{62, 63, 0, 62, 0, 1, 1, 2, 3};
    for (u32 i = 3; i <= 59; i += 4) {
        expected.insert(expected.end(), {i, i + 1, i + 2, i, i + 2, i + 3});
    }
    expected.insert(expected.end(), {59, 62, 1});
    for (u32 i = 3; i < 59; i += 4) {
        expected.insert(expected.end(), {1, i, i + 3, 1, i + 3, i + 4});
    }
    REQUIRE(result.triangles == expected);
    expect_exact_cover(shape, result.triangles, 15);
}

TEST_CASE("polygon_concave_shapes_are_covered_without_overlap_or_spill") {
    SUBCASE("l_shape") {
        Shape shape;
        shape.add_ring({{0, 0}, {6, 0}, {6, 2}, {2, 2}, {2, 6}, {0, 6}});
        const PolygonTriangulation result = run(shape);
        REQUIRE(result.status == TriangulationStatus::ok);
        CHECK(result.triangles.size() == 3 * 4);
        expect_exact_cover(shape, result.triangles, 2);
    }
    SUBCASE("comb") {
        Shape shape;
        std::vector<Vec2d> ring{{0, 0}, {32, 0}, {32, 1}};
        for (i32 tooth = 7; tooth >= 0; --tooth) {
            const f64 x = 4.0 * tooth;
            ring.insert(ring.end(), {{x + 3, 1}, {x + 3, 9}, {x + 1, 9}, {x + 1, 1}});
        }
        ring.push_back({0, 1});
        shape.add_ring(ring);
        const PolygonTriangulation result = run(shape);
        REQUIRE(result.status == TriangulationStatus::ok);
        CHECK(result.triangles.size() == 3 * (ring.size() - 2));
        expect_exact_cover(shape, result.triangles, 3);
    }
    SUBCASE("random_stars_have_n_minus_2_triangles") {
        test::MathRandom random(4);
        for (u32 trial = 0; trial < 20; ++trial) {
            Shape shape;
            const u32 count = 5 + trial * 7;
            shape.add_ring(star_ring(random, count, 50));
            const PolygonTriangulation result = run(shape);
            REQUIRE(result.status == TriangulationStatus::ok);
            CHECK(result.triangles.size() == 3 * (count - 2));
            expect_exact_cover(shape, result.triangles, 100 + trial);
        }
    }
}

TEST_CASE("polygon_holes_are_cut_out_and_triangle_count_follows_euler") {
    test::MathRandom random(5);
    Shape shape;
    shape.add_ring(star_ring(random, 200, 100));
    u32 total = 200;
    u32 holes = 0;
    // A 3x3 grid of holes around the origin stays inside the star's inner half-radius circle.
    for (i32 gy = -1; gy <= 1; ++gy) {
        for (i32 gx = -1; gx <= 1; ++gx) {
            const u32 sides = 5 + static_cast<u32>(gx + 1 + 3 * (gy + 1));
            shape.add_ring(regular_ring({30.0 * gx, 30.0 * gy}, 6, sides, (gx + gy) % 2 == 0));
            total += sides;
            ++holes;
        }
    }
    const PolygonTriangulation result = run(shape);
    REQUIRE(result.status == TriangulationStatus::ok);
    CHECK(result.triangles.size() == 3 * (total + 2 * holes - 2));
    expect_exact_cover(shape, result.triangles, 6);
}

TEST_CASE("polygon_touching_rings_and_collinear_points_are_handled") {
    SUBCASE("hole_touches_the_outline_at_a_corner") {
        Shape shape;
        shape.add_ring({{0, 0}, {10, 0}, {10, 10}, {0, 10}});
        shape.add_ring({{0, 0}, {2, 4}, {4, 2}});
        const PolygonTriangulation result = run(shape);
        REQUIRE(result.status == TriangulationStatus::ok);
        expect_exact_cover(shape, result.triangles, 7);
    }
    SUBCASE("outline_pinches_itself_at_one_point") {
        Shape shape;
        shape.add_ring({{0, 0}, {4, 0}, {2, 2}, {4, 4}, {0, 4}, {2, 2}});
        const PolygonTriangulation result = run(shape);
        REQUIRE(result.status == TriangulationStatus::ok);
        // Two triangles that share only the pinch point.
        CHECK(result.triangles.size() == 3 * 2);
        expect_exact_cover(shape, result.triangles, 8);
    }
    SUBCASE("collinear_vertices_on_the_edges") {
        Shape shape;
        std::vector<Vec2d> ring;
        for (u32 i = 0; i < 4; ++i) ring.push_back({2.0 * i, 0});
        for (u32 i = 0; i < 4; ++i) ring.push_back({8, 2.0 * i});
        for (u32 i = 0; i < 4; ++i) ring.push_back({8 - 2.0 * i, 8});
        for (u32 i = 0; i < 4; ++i) ring.push_back({0, 8 - 2.0 * i});
        shape.add_ring(ring);
        const PolygonTriangulation result = run(shape);
        REQUIRE(result.status == TriangulationStatus::ok);
        expect_exact_cover(shape, result.triangles, 9);
    }
}

TEST_CASE("polygon_f32_overload_matches_the_f64_result") {
    test::MathRandom random(10);
    Shape shape;
    shape.add_ring(star_ring(random, 60, 40));
    shape.add_ring(regular_ring({0, 0}, 5, 8, false));
    std::vector<Vec2> narrow;
    for (const Vec2d v : shape.vertices) narrow.push_back({static_cast<f32>(v.x), static_cast<f32>(v.y)});
    const PolygonTriangulation result = triangulate_polygon(narrow, shape.ring_sizes);
    REQUIRE(result.status == TriangulationStatus::ok);
    CHECK(result.triangles.size() == 3 * (68 + 2 - 2));
    Shape rounded;
    for (const Vec2 v : narrow) rounded.vertices.push_back({static_cast<f64>(v.x), static_cast<f64>(v.y)});
    rounded.ring_sizes = shape.ring_sizes;
    expect_exact_cover(rounded, result.triangles, 11);
}

TEST_CASE("polygon_bad_input_returns_a_status_and_no_triangles") {
    const std::vector<Vec2d> square{{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    const auto status_of = [](std::span<const Vec2d> vertices, std::vector<u32> sizes) {
        const PolygonTriangulation result = triangulate_polygon(vertices, sizes);
        CHECK(result.triangles.empty() == (result.status != TriangulationStatus::ok));
        return result.status;
    };
    CHECK(status_of(square, {4}) == TriangulationStatus::ok);
    CHECK(status_of({}, {}) == TriangulationStatus::invalid_ring);
    CHECK(status_of(square, {}) == TriangulationStatus::invalid_ring);
    CHECK(status_of(square, {2, 2}) == TriangulationStatus::invalid_ring);
    CHECK(status_of(square, {5}) == TriangulationStatus::invalid_ring);
    CHECK(status_of(square, {3}) == TriangulationStatus::invalid_ring);
    CHECK(status_of(square, {4, 0}) == TriangulationStatus::invalid_ring);
    for (const f64 bad : {not_a_number, infinity, -infinity, 1e101}) {
        std::vector<Vec2d> broken = square;
        broken[2].y = bad;
        CHECK(status_of(broken, {4}) == TriangulationStatus::non_finite_coordinate);
    }
    CHECK(status_of(std::vector<Vec2d>{{0, 0}, {1, 1}, {2, 2}, {3, 3}}, {4}) ==
          TriangulationStatus::degenerate_polygon);
    CHECK(status_of(std::vector<Vec2d>{{1, 1}, {1, 1}, {1, 1}}, {3}) ==
          TriangulationStatus::degenerate_polygon);
}

TEST_CASE("polygon_tangled_random_rings_never_crash_and_only_use_valid_indices") {
    test::MathRandom random(12);
    for (u32 trial = 0; trial < 300; ++trial) {
        Shape shape;
        const u32 outer = 3 + random.next_u32() % 30;
        std::vector<Vec2d> ring;
        for (u32 i = 0; i < outer; ++i) ring.push_back({std::floor(unit(random) * 8), std::floor(unit(random) * 8)});
        shape.add_ring(ring);
        if (trial % 2 == 0) {
            ring.clear();
            for (u32 i = 0; i < 4; ++i) ring.push_back({std::floor(unit(random) * 8), std::floor(unit(random) * 8)});
            shape.add_ring(ring);
        }
        const PolygonTriangulation result = run(shape);
        CHECK(result.triangles.size() % 3 == 0);
        for (const u32 index : result.triangles) CHECK(index < shape.vertices.size());
    }
}

TEST_CASE("predicates_incircle_is_scale_invariant_and_never_nan_in_range") {
    // Uniform scaling by a power of two cannot change the sign, but unscaled exact products at
    // 2^266 overflow to infinity and used to come back as NaN.
    const std::array<Vec2d, 5> base{{{0, 0}, {0, 1}, {0, 2}, {1, 0}, {1, 2}}};
    for (const int exponent : {0, 100, 266, 330}) {
        const f64 scale = std::ldexp(1.0, exponent);
        for (u32 mask = 0; mask < 32; ++mask) {
            if (std::popcount(mask) != 4) continue;
            std::vector<Vec2d> q;
            for (u32 i = 0; i < 5; ++i) {
                if (mask >> i & 1u) q.push_back(base[i]);
            }
            if (orient2d(q[0], q[1], q[2]) < 0) std::swap(q[1], q[2]);
            if (orient2d(q[0], q[1], q[2]) == 0) continue;
            const f64 expected = incircle(q[0], q[1], q[2], q[3]);
            const auto big = [&](Vec2d v) { return Vec2d{v.x * scale, v.y * scale}; };
            const f64 scaled = incircle(big(q[0]), big(q[1]), big(q[2]), big(q[3]));
            CHECK_FALSE(std::isnan(scaled));
            CHECK(((scaled > 0) - (scaled < 0)) == ((expected > 0) - (expected < 0)));
        }
    }
}

TEST_CASE("polygon_winding_of_a_sliver_comes_from_the_exact_turn") {
    // Exact area is 2^-53, far below the rounding of the coordinate sums.
    const f64 sliver = 1.0 + 0x1p-52;
    for (const bool reversed : {false, true}) {
        std::vector<Vec2d> ring{{0, 1}, {1, 1}, {0, sliver}};
        std::vector<Vec2d> flipped{{0, 1}, {0, sliver}, {1, 1}};
        // (0,1),(1,1),(0,1+2^-52) turns counter-clockwise.
        const PolygonTriangulation result = triangulate_polygon(reversed ? flipped : ring, std::vector<u32>{3});
        REQUIRE(result.status == TriangulationStatus::ok);
        REQUIRE(result.triangles.size() == 3);
        const std::vector<Vec2d>& used = reversed ? flipped : ring;
        CHECK(orient2d(used[result.triangles[0]], used[result.triangles[1]], used[result.triangles[2]]) > 0);
    }
}

#ifdef __SIZEOF_INT128__
namespace {

__extension__ typedef __int128 i128;

int sign_of(i128 v) { return (v > 0) - (v < 0); }
int sign_of(f64 v) { return (v > 0) - (v < 0); }

struct IntPoint {
    i64 x, y;
    Vec2d as_double() const { return {static_cast<f64>(x), static_cast<f64>(y)}; }
};

i128 orient_oracle(IntPoint a, IntPoint b, IntPoint c) {
    return static_cast<i128>(a.x - c.x) * (b.y - c.y) - static_cast<i128>(a.y - c.y) * (b.x - c.x);
}

i128 incircle_oracle(IntPoint a, IntPoint b, IntPoint c, IntPoint d) {
    const i128 adx = a.x - d.x, ady = a.y - d.y, bdx = b.x - d.x, bdy = b.y - d.y;
    const i128 cdx = c.x - d.x, cdy = c.y - d.y;
    return (adx * adx + ady * ady) * (bdx * cdy - cdx * bdy) +
           (bdx * bdx + bdy * bdy) * (cdx * ady - adx * cdy) +
           (cdx * cdx + cdy * cdy) * (adx * bdy - bdx * ady);
}

}

TEST_CASE("predicates_orient2d_sign_is_exact_on_nearly_collinear_points") {
    test::MathRandom random(13);
    u32 zeros = 0;
    for (u32 trial = 0; trial < 20000; ++trial) {
        const i64 range = trial % 2 == 0 ? (i64{1} << 50) : 16;
        const auto coordinate = [&] { return static_cast<i64>(unit(random) * static_cast<f64>(range)); };
        const IntPoint a{coordinate(), coordinate()}, b{coordinate(), coordinate()};
        // c is a rounded point on line ab, so the true determinant is tiny or zero.
        const f64 t = unit(random) * 3 - 1;
        const IntPoint c{a.x + static_cast<i64>(t * static_cast<f64>(b.x - a.x)),
                         a.y + static_cast<i64>(t * static_cast<f64>(b.y - a.y))};
        const int expected = sign_of(orient_oracle(a, b, c));
        zeros += expected == 0;
        CHECK(sign_of(orient2d(a.as_double(), b.as_double(), c.as_double())) == expected);
    }
    CHECK(zeros > 100);
}

TEST_CASE("predicates_incircle_sign_is_exact_on_nearly_cocircular_points") {
    test::MathRandom random(14);
    u32 zeros = 0;
    for (u32 trial = 0; trial < 20000; ++trial) {
        const i64 radius = trial % 2 == 0 ? (i64{1} << 19) : 5;
        const auto on_circle = [&] {
            const f64 angle = unit(random) * 2 * std::numbers::pi;
            return IntPoint{std::llround(static_cast<f64>(radius) * std::cos(angle)),
                            std::llround(static_cast<f64>(radius) * std::sin(angle))};
        };
        IntPoint p[4] = {on_circle(), on_circle(), on_circle(), on_circle()};
        if (orient_oracle(p[0], p[1], p[2]) < 0) std::swap(p[1], p[2]);
        const int expected = sign_of(incircle_oracle(p[0], p[1], p[2], p[3]));
        if (orient_oracle(p[0], p[1], p[2]) == 0) continue;
        zeros += expected == 0;
        CHECK(sign_of(incircle(p[0].as_double(), p[1].as_double(), p[2].as_double(), p[3].as_double())) ==
              expected);
    }
    CHECK(zeros > 100);
}
#endif

namespace {

u32 next_h(u32 h) { return h - h % 3 + (h + 1) % 3; }

bool properly_cross(Vec2d a, Vec2d b, Vec2d c, Vec2d d) {
    const f64 o1 = orient2d(a, b, c), o2 = orient2d(a, b, d), o3 = orient2d(c, d, a), o4 = orient2d(c, d, b);
    return ((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) && ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0));
}

bool has_edge(const Triangulation& t, u32 a, u32 b) {
    for (u32 h = 0; h < t.triangles.size(); ++h) {
        if (t.triangles[h] == a && t.triangles[next_h(h)] == b) return true;
    }
    return false;
}

// A constraint may pass through other points, in which case it appears as a chain of edges.
bool segment_present(const Triangulation& t, std::span<const Vec2d> p, u32 a, u32 b) {
    if (has_edge(t, a, b) || has_edge(t, b, a)) return true;
    for (u32 w = 0; w < p.size(); ++w) {
        if (w == a || w == b || orient2d(p[a], p[b], p[w]) != 0.0) continue;
        const f64 along = (p[w].x - p[a].x) * (p[b].x - p[a].x) + (p[w].y - p[a].y) * (p[b].y - p[a].y);
        const f64 length = (p[b].x - p[a].x) * (p[b].x - p[a].x) + (p[b].y - p[a].y) * (p[b].y - p[a].y);
        if (along > 0 && along < length && (has_edge(t, a, w) || has_edge(t, w, a)) &&
            segment_present(t, p, w, b)) {
            return true;
        }
    }
    return false;
}

// The full set of properties a valid triangulation of p must have, with expected values taken from
// the definitions: Euler's count, counter-clockwise triangles, matching twins, a convex hull whose
// area the triangles fill, and the empty-circle test on every edge (which implies it for every
// point), or on every point for small inputs.
// With constraints, only edges lying on a constraint may break the empty-circle test; every other
// edge must still pass it, which is the defining property of a constrained Delaunay triangulation.
bool on_constraint(std::span<const Vec2d> p, std::span<const Edge2> constraints, u32 u, u32 v) {
    return std::ranges::any_of(constraints, [&](Edge2 c) {
        const auto within = [&](u32 w) {
            const f64 along = (p[w].x - p[c.a].x) * (p[c.b].x - p[c.a].x) + (p[w].y - p[c.a].y) * (p[c.b].y - p[c.a].y);
            const f64 length = (p[c.b].x - p[c.a].x) * (p[c.b].x - p[c.a].x) + (p[c.b].y - p[c.a].y) * (p[c.b].y - p[c.a].y);
            return orient2d(p[c.a], p[c.b], p[w]) == 0.0 && along >= 0 && along <= length;
        };
        return within(u) && within(v);
    });
}

void expect_valid(std::span<const Vec2d> p, const Triangulation& t, bool delaunay = true,
                  std::span<const Edge2> constraints = {}) {
    REQUIRE(t.status == TriangulationStatus::ok);
    const usize h = t.hull.size();
    REQUIRE(t.triangles.size() % 3 == 0);
    REQUIRE(t.triangles.size() / 3 == 2 * p.size() - 2 - h);
    REQUIRE(t.halfedges.size() == t.triangles.size());
    std::vector<u8> used(p.size(), 0);
    f64 area = 0;
    bool ccw = true, twins = true, empty_circles = true;
    usize boundary = 0;
    for (u32 e = 0; e < t.triangles.size(); ++e) {
        used[t.triangles[e]] = 1;
        const u32 twin = t.halfedges[e];
        if (twin == no_halfedge) {
            ++boundary;
            continue;
        }
        twins = twins && t.halfedges[twin] == e && t.triangles[twin] == t.triangles[next_h(e)] &&
                t.triangles[next_h(twin)] == t.triangles[e];
        if (delaunay && !on_constraint(p, constraints, t.triangles[e], t.triangles[next_h(e)])) {
            const u32 b = t.triangles[e], c = t.triangles[next_h(e)], d = t.triangles[next_h(next_h(e))];
            const u32 apex = t.triangles[next_h(next_h(twin))];
            empty_circles = empty_circles && incircle(p[b], p[c], p[d], p[apex]) <= 0.0;
        }
    }
    for (usize e = 0; e < t.triangles.size(); e += 3) {
        const Vec2d a = p[t.triangles[e]], b = p[t.triangles[e + 1]], c = p[t.triangles[e + 2]];
        ccw = ccw && orient2d(a, b, c) > 0;
        area += signed_area_m2(std::array{a, b, c});
    }
    CHECK(ccw);
    CHECK(twins);
    CHECK(empty_circles);
    CHECK(boundary == h);
    CHECK(std::ranges::all_of(used, [](u8 v) { return v == 1; }));
    f64 hull_area = 0;
    bool convex = true;
    for (usize i = 0; i < h; ++i) {
        const Vec2d a = p[t.hull[i]], b = p[t.hull[(i + 1) % h]], c = p[t.hull[(i + 2) % h]];
        hull_area += (a.x * b.y - b.x * a.y) / 2;
        convex = convex && orient2d(a, b, c) >= 0.0;
    }
    CHECK(convex);
    CHECK(std::abs(area - hull_area) <= 1e-9 * hull_area);
    if (delaunay && constraints.empty() && p.size() <= 1500) {
        bool globally_empty = true;
        for (usize e = 0; e < t.triangles.size(); e += 3) {
            for (u32 q = 0; q < p.size() && globally_empty; ++q) {
                globally_empty = incircle(p[t.triangles[e]], p[t.triangles[e + 1]], p[t.triangles[e + 2]], p[q]) <= 0.0;
            }
        }
        CHECK(globally_empty);
    }
}

std::vector<Vec2d> random_points(u32 seed, u32 count, f64 scale_m = 100) {
    test::MathRandom random(seed);
    std::vector<Vec2d> points;
    for (u32 i = 0; i < count; ++i) points.push_back({unit(random) * scale_m, unit(random) * scale_m});
    return points;
}

std::vector<Vec2d> grid(u32 columns, u32 rows, f64 spacing_m = 1) {
    std::vector<Vec2d> points;
    for (u32 y = 0; y < rows; ++y) {
        for (u32 x = 0; x < columns; ++x) points.push_back({x * spacing_m, y * spacing_m});
    }
    return points;
}

}

TEST_CASE("delaunay_random_sets_from_3_to_100k_points_are_valid") {
    for (const u32 count : {3u, 4u, 5u, 7u, 20u, 100u, 1000u, 10000u, 100000u}) {
        const std::vector<Vec2d> points = random_points(20 + count, count);
        expect_valid(points, delaunay_triangulate(points));
    }
}

TEST_CASE("delaunay_f32_overload_triangulates_the_widened_points") {
    test::MathRandom random(21);
    std::vector<Vec2> narrow;
    std::vector<Vec2d> wide;
    for (u32 i = 0; i < 5000; ++i) {
        const Vec2 q{static_cast<f32>(unit(random) * 100), static_cast<f32>(unit(random) * 100)};
        narrow.push_back(q);
        wide.push_back({static_cast<f64>(q.x), static_cast<f64>(q.y)});
    }
    expect_valid(wide, delaunay_triangulate(std::span<const Vec2>(narrow)));
}

TEST_CASE("delaunay_grids_and_cocircular_points_keep_every_boundary_point") {
    SUBCASE("square_grid") {
        const std::vector<Vec2d> points = grid(40, 40);
        const Triangulation t = delaunay_triangulate(points);
        expect_valid(points, t);
        // 156 boundary points and 2 * 39 * 39 triangles.
        CHECK(t.hull.size() == 4 * 39);
        CHECK(t.triangles.size() == 3 * 2 * 39 * 39);
    }
    SUBCASE("sheared_grid_in_a_line_of_rows") {
        std::vector<Vec2d> points = grid(60, 3, 0.5);
        for (Vec2d& q : points) q.x += 0.25 * q.y;
        expect_valid(points, delaunay_triangulate(points));
    }
    SUBCASE("integer_points_on_one_circle") {
        std::vector<Vec2d> points;
        for (const auto& [a, b] : {std::pair{7, 24}, {15, 20}, {25, 0}, {20, 15}, {24, 7}}) {
            for (const f64 sx : {-1.0, 1.0}) {
                for (const f64 sy : {-1.0, 1.0}) {
                    for (const bool swap : {false, true}) {
                        const Vec2d q = swap ? Vec2d{sy * b, sx * a} : Vec2d{sx * a, sy * b};
                        if (std::ranges::find(points, q) == points.end()) points.push_back(q);
                    }
                }
            }
        }
        expect_valid(points, delaunay_triangulate(points));
    }
    SUBCASE("regular_polygon_with_its_centre") {
        std::vector<Vec2d> points = regular_ring({0, 0}, 1000, 64);
        points.push_back({0, 0});
        expect_valid(points, delaunay_triangulate(points));
    }
}

#if defined(HX_POSIX)
TEST_CASE("delaunay_rejects_invalid_insertion_orders_before_indexing_points") {
    static constexpr std::array points{Vec2d{0, 0}, Vec2d{1, 0}, Vec2d{0, 1}};
    CHECK(test::child_rejects([] {
        (void)detail::delaunay_triangulate_in_order(points, std::array{0u, 1u}, {});
    }));
    CHECK(test::child_rejects([] {
        (void)detail::delaunay_triangulate_in_order(points, std::array{0u, 1u, 1u}, {});
    }));
    CHECK(test::child_rejects([] {
        (void)detail::delaunay_triangulate_in_order(points, std::array{0u, 1u, 3u}, {});
    }));
}
#endif

TEST_CASE("delaunay_is_valid_for_any_insertion_order") {
    // A shuffled order puts points inside the hull, on hull edges and on interior edges, which
    // the radial order avoids, so this exercises the located insertion on every kind of input.
    test::MathRandom random(27);
    const auto shuffled = [&](u32 count) {
        std::vector<u32> order(count);
        for (u32 i = 0; i < count; ++i) order[i] = i;
        for (u32 i = count - 1; i > 0; --i) std::swap(order[i], order[random.next_u32() % (i + 1)]);
        return order;
    };
    std::vector<std::vector<Vec2d>> sets;
    sets.push_back(random_points(28, 300));
    sets.push_back(grid(15, 15));
    sets.push_back(grid(40, 3, 0.5));
    sets.push_back(regular_ring({0, 0}, 50, 40));
    sets.push_back({{0, 0}, {4, 0}, {2, 0}, {1, 0}, {3, 0}, {2, 3}, {2, 1}, {2, 2}});
    for (const std::vector<Vec2d>& points : sets) {
        for (u32 trial = 0; trial < 25; ++trial) {
            const std::vector<u32> order = shuffled(static_cast<u32>(points.size()));
            expect_valid(points, detail::delaunay_triangulate_in_order(points, order, {}));
        }
    }
}

TEST_CASE("delaunay_near_degenerate_sets_stay_valid") {
    test::MathRandom random(22);
    SUBCASE("points_a_few_ulps_off_one_line") {
        std::vector<Vec2d> points;
        for (u32 i = 0; i < 400; ++i) {
            const f64 x = 1.0 + i * 0.001;
            points.push_back({x, 2 * x + (unit(random) - 0.5) * 4e-16 * x});
        }
        points.push_back({1.2, 3.5});
        expect_valid(points, delaunay_triangulate(points));
    }
    SUBCASE("grid_jittered_by_one_ulp") {
        std::vector<Vec2d> points = grid(25, 25);
        for (Vec2d& q : points) {
            if (random.next_u32() & 1u) q.x = std::nextafter(q.x, 1e9);
            if (random.next_u32() & 1u) q.y = std::nextafter(q.y, -1e9);
        }
        expect_valid(points, delaunay_triangulate(points));
    }
    SUBCASE("tight_cluster_far_from_the_bounding_box_centre") {
        std::vector<Vec2d> points = grid(30, 30, 1.0);
        for (Vec2d& q : points) q = {q.x + 1e9, q.y + 1e9};
        points.insert(points.end(), {{0, 0}, {2e9, 0}, {0, 2e9}, {2e9, 2e9}, {1e9 - 3e8, 1e9 + 2e8}});
        expect_valid(points, delaunay_triangulate(points));
    }
    SUBCASE("points_on_a_large_circle_rounded_to_integers") {
        std::vector<Vec2d> points;
        for (u32 i = 0; i < 300; ++i) {
            const f64 angle = unit(random) * 2 * std::numbers::pi;
            const Vec2d q{std::round(1e6 * std::cos(angle)), std::round(1e6 * std::sin(angle))};
            if (std::ranges::find(points, q) == points.end()) points.push_back(q);
        }
        expect_valid(points, delaunay_triangulate(points));
    }
    SUBCASE("three_collinear_hull_points_and_one_apex") {
        const std::vector<Vec2d> points{{0, 0}, {2, 0}, {1, 0}, {1, 1}};
        const Triangulation t = delaunay_triangulate(points);
        expect_valid(points, t);
        CHECK(t.hull.size() == 4);
    }
}

TEST_CASE("delaunay_constraints_appear_and_the_cover_is_unchanged") {
    SUBCASE("random_non_crossing_segments") {
        const std::vector<Vec2d> points = random_points(23, 600);
        test::MathRandom random(24);
        std::vector<Edge2> constraints;
        for (u32 attempt = 0; attempt < 200 && constraints.size() < 60; ++attempt) {
            const u32 a = random.next_u32() % 600, b = random.next_u32() % 600;
            const bool crosses = a == b || std::ranges::any_of(constraints, [&](Edge2 c) {
                return properly_cross(points[a], points[b], points[c.a], points[c.b]) || a == c.a ||
                       a == c.b || b == c.a || b == c.b;
            });
            if (!crosses) constraints.push_back({a, b});
        }
        const Triangulation t = delaunay_triangulate(points, constraints);
        expect_valid(points, t, true, constraints);
        bool all_present = true, none_crossed = true;
        for (const Edge2 c : constraints) all_present = all_present && segment_present(t, points, c.a, c.b);
        for (u32 e = 0; e < t.triangles.size(); ++e) {
            for (const Edge2 c : constraints) {
                none_crossed = none_crossed && !properly_cross(points[t.triangles[e]], points[t.triangles[next_h(e)]],
                                                               points[c.a], points[c.b]);
            }
        }
        CHECK(all_present);
        CHECK(none_crossed);
    }
    SUBCASE("segments_through_grid_points_split_at_them") {
        const std::vector<Vec2d> points = grid(10, 10);
        // The last one runs from (0, 0) to (9, 3), through (3, 1) and (6, 2).
        const std::vector<Edge2> constraints{{0, 9}, {0, 99}, {0, 39}};
        const Triangulation t = delaunay_triangulate(points, constraints);
        expect_valid(points, t, true, constraints);
        for (const Edge2 c : constraints) CHECK(segment_present(t, points, c.a, c.b));
    }
    SUBCASE("existing_edges_repeated_and_reversed_change_nothing") {
        const std::vector<Vec2d> points = random_points(25, 400);
        const Triangulation plain = delaunay_triangulate(points);
        std::vector<Edge2> constraints;
        for (u32 e = 0; e < plain.triangles.size() && constraints.size() < 80; e += 7) {
            const Edge2 edge{plain.triangles[e], plain.triangles[next_h(e)]};
            constraints.push_back(edge);
            constraints.push_back({edge.b, edge.a});
        }
        const Triangulation t = delaunay_triangulate(points, constraints);
        expect_valid(points, t);
        CHECK(t.triangles.size() == plain.triangles.size());
    }
    SUBCASE("a_constraint_along_the_hull_and_one_across_everything") {
        const std::vector<Vec2d> points = random_points(26, 300);
        u32 left = 0, right = 0;
        for (u32 i = 0; i < points.size(); ++i) {
            if (points[i].x < points[left].x) left = i;
            if (points[i].x > points[right].x) right = i;
        }
        const std::vector<Edge2> constraints{{left, right}};
        const Triangulation t = delaunay_triangulate(points, constraints);
        expect_valid(points, t, true, constraints);
        CHECK(segment_present(t, points, left, right));
    }
}

TEST_CASE("delaunay_forced_flips_leave_every_unlocked_edge_delaunay") {
    // Segments a few edges long: each must flip several triangles, and the flips can leave
    // neighbouring edges non-Delaunay until they are restored.
    const std::vector<Vec2d> points = random_points(29, 1500);
    test::MathRandom random(31);
    std::vector<Edge2> constraints;
    for (u32 attempt = 0; attempt < 20000 && constraints.size() < 150; ++attempt) {
        const u32 a = random.next_u32() % 1500, b = random.next_u32() % 1500;
        const f64 dx = points[a].x - points[b].x, dy = points[a].y - points[b].y;
        if (a == b || dx * dx + dy * dy > 12 * 12) continue;
        const bool clash = std::ranges::any_of(constraints, [&](Edge2 c) {
            return properly_cross(points[a], points[b], points[c.a], points[c.b]) || a == c.a || a == c.b ||
                   b == c.a || b == c.b;
        });
        if (!clash) constraints.push_back({a, b});
    }
    REQUIRE(constraints.size() == 150);
    const Triangulation t = delaunay_triangulate(points, constraints);
    expect_valid(points, t, true, constraints);
    for (const Edge2 c : constraints) CHECK(segment_present(t, points, c.a, c.b));
}

TEST_CASE("delaunay_repeated_and_overlapping_constraints_are_accepted_and_crossings_rejected") {
    const std::vector<Vec2d> points = grid(10, 10);
    const std::vector<Edge2> once{{0, 39}, {40, 99}};
    const std::vector<Edge2> repeated{{0, 39}, {39, 0}, {40, 99}, {0, 39}, {13, 26}, {1, 2}};
    const Triangulation a = delaunay_triangulate(points, once);
    const Triangulation b = delaunay_triangulate(points, repeated);
    expect_valid(points, a, true, once);
    expect_valid(points, b, true, repeated);
    CHECK(a.triangles.size() == b.triangles.size());
    // (0,0)-(9,9) and (0,9)-(9,0) meet at (4.5, 4.5), which is not an input point.
    const Triangulation crossing = delaunay_triangulate(points, std::vector<Edge2>{{0, 99}, {90, 9}});
    CHECK(crossing.status == TriangulationStatus::constraints_cross);
    CHECK(crossing.triangles.empty());
    // Two segments that share an end point do not cross.
    CHECK(delaunay_triangulate(points, std::vector<Edge2>{{0, 99}, {99, 90}}).status == TriangulationStatus::ok);
}

TEST_CASE("delaunay_stays_valid_at_large_coordinate_scale") {
    // Unscaled exact in-circle products overflow near 2^266, which used to give NaN signs and
    // empty-circle violations while still reporting ok.
    for (const int exponent : {0, 100, 266, 320}) {
        const f64 scale = std::ldexp(1.0, exponent);
        std::vector<Vec2d> points{{0, 0}, {0, 1}, {0, 2}, {1, 0}, {1, 2}};
        const std::vector<Vec2d> more = random_points(30, 200, 4);
        points.insert(points.end(), more.begin(), more.end());
        for (Vec2d& q : points) q = {q.x * scale, q.y * scale};
        expect_valid(points, delaunay_triangulate(points));
    }
}

TEST_CASE("delaunay_bad_input_returns_a_status_and_no_triangles") {
    const auto status_of = [](std::vector<Vec2d> points, std::vector<Edge2> constraints = {}) {
        const Triangulation t = delaunay_triangulate(points, constraints);
        CHECK(t.triangles.empty());
        CHECK(t.halfedges.empty());
        CHECK(t.hull.empty());
        return t.status;
    };
    CHECK(status_of({}) == TriangulationStatus::too_few_points);
    CHECK(status_of({{0, 0}}) == TriangulationStatus::too_few_points);
    CHECK(status_of({{0, 0}, {1, 0}}) == TriangulationStatus::too_few_points);
    CHECK(status_of({{0, 0}, {1, 1}, {0, 0}, {3, 1}}) == TriangulationStatus::duplicate_points);
    CHECK(status_of({{1, 1}, {1, 1}, {1, 1}}) == TriangulationStatus::duplicate_points);
    // Two copies of one point plus another is both a duplicate and collinear; either way no result.
    CHECK(status_of({{0, 0}, {1, 1}, {0, 0}}) != TriangulationStatus::ok);
    CHECK(status_of({{0, 0}, {1, 0}, {2, 5}, {1, 0}, {7, 7}}) == TriangulationStatus::duplicate_points);
    CHECK(status_of({{0, 0}, {1, 2}, {2, 4}, {3, 6}, {-1, -2}}) == TriangulationStatus::collinear_points);
    CHECK(status_of({{0, 0}, {1, 1}, {2, 3}, {5, 0}}, {{0, 4}}) == TriangulationStatus::invalid_constraint);
    CHECK(status_of({{0, 0}, {1, 1}, {2, 3}, {5, 0}}, {{2, 2}}) == TriangulationStatus::invalid_constraint);
    CHECK(status_of({{0, 0}, {4, 4}, {0, 4}, {4, 0}, {9, 1}}, {{0, 1}, {2, 3}}) ==
          TriangulationStatus::constraints_cross);
    for (const f64 bad : {not_a_number, infinity, -infinity, 1e101}) {
        CHECK(status_of({{0, 0}, {1, 0}, {0, bad}}) == TriangulationStatus::non_finite_coordinate);
        CHECK(status_of({{bad, 0}, {1, 0}, {0, 1}}) == TriangulationStatus::non_finite_coordinate);
    }
    std::vector<Vec2> narrow{{0, 0}, {1, 0}, {0, std::numeric_limits<f32>::quiet_NaN()}};
    CHECK(delaunay_triangulate(narrow).status == TriangulationStatus::non_finite_coordinate);
}
