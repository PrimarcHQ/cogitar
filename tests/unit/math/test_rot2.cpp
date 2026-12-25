#include "cogitar/math/mat2.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"

#include <numbers>

using namespace hx;
using namespace hx::math;

namespace {
constexpr Rot2 quarter{0, 1};
constexpr f32 half_pi = std::numbers::pi_v<f32> / 2;
}

TEST_CASE("vec2 perpendiculars and cross products preserve handedness") {
    const Vec2 v{3, -2};
    CHECK(left_perp(v) == Vec2{2, 3});
    CHECK(right_perp(v) == Vec2{-2, -3});
    CHECK(cross(v, Vec2{1, 4}) == 14);
    CHECK(cross(v, 2) == Vec2{-4, -6});
    CHECK(cross(2, v) == Vec2{4, 6});
}

TEST_CASE("rot2 positive radians rotate counterclockwise") {
    const Rot2 q = rot2_from_angle(half_pi);
    CHECK(nearly_equal(rotate(q, {3, 2}), Vec2{-2, 3}, 3e-7f));
    CHECK(nearly_equal(inv_rotate(q, {-2, 3}), Vec2{3, 2}, 3e-7f));
    CHECK(relative_angle(Rot2{}, quarter) == -half_pi);
    CHECK(relative_angle(quarter, Rot2{-1, 0}) == -half_pi);
}

TEST_CASE("rot2 relative angle wraps across the negative X axis") {
    constexpr f32 rad_per_degree = std::numbers::pi_v<f32> / 180;
    const Rot2 target = rot2_from_angle(170 * rad_per_degree);
    const Rot2 reference = rot2_from_angle(-170 * rad_per_degree);
    CHECK(std::fabs(relative_angle(target, reference) + 20 * rad_per_degree) < 5e-7f);
    CHECK(relative_angle(Rot2{-1, 0}, Rot2{}) == std::numbers::pi_v<f32>);
}

TEST_CASE("rot2 one radian rounds both components to binary32") {
    CHECK(rot2_from_angle(1) == Rot2{0x1.14a28p-1f, 0x1.aed548p-1f});
}

TEST_CASE("rot2 composition conjugates only the first inverse operand") {
    const Rot2 q{0.6f, 0.8f};
    CHECK(inv_mul(q, q) == Rot2{});
    CHECK(mul(quarter, q) == Rot2{-0.8f, 0.6f});
    CHECK(inv_mul(quarter, q) == Rot2{0.8f, -0.6f});
    CHECK(mul(q, inverse(q)) == Rot2{});
}

TEST_CASE("rot2 integration normalizes a tangent step rather than an angle sum") {
    CHECK(integrate(quarter, -0.75f) == Rot2{0.6f, 0.8f});
}

TEST_CASE("rot2 nlerp keeps the sign of a chord too small to square") {
    CHECK(nlerp(Rot2{}, {-1, 0x1p-74f}, 0.5f) == quarter);
    CHECK(nlerp(Rot2{}, {-1, -0x1p-74f}, 0.5f) == Rot2{0, -1});
}

TEST_CASE("rot2 nlerp normalizes the chord and resolves its zero midpoint") {
    const Rot2 q = nlerp({}, quarter, 0.25f);
    CHECK(nearly_equal(Vec2{q.c, q.s}, Vec2{0.9486833f, 0.31622777f}, 1e-7f));
    CHECK(nlerp(quarter, {0, -1}, 0.5f) == Rot2{-1, 0});
}

TEST_CASE("transform2 and transform2d rotate before translating and preserve distant offsets") {
    const Transform2 a{{5, 7}, quarter};
    CHECK(transform_point(a, {2, 3}) == Vec2{2, 9});
    CHECK(inv_transform_point(a, {2, 9}) == Vec2{2, 3});
    const Transform2d b{{1e8, -1e8}, quarter};
    const Vec2d world{99999999.75, -99999999.5};
    CHECK(transform_point(b, {0.5f, 0.25f}) == world);
    CHECK(inv_transform_point(b, world) == Vec2{0.5f, 0.25f});
}

TEST_CASE("aabb2 bounds include touching corners but exclude separated boxes") {
    const Aabb2 a{{-3, 2}, {1, 8}}, b{{1, -1}, {2, 2}};
    CHECK(overlaps(a, b));
    CHECK_FALSE(overlaps(a, Aabb2{{2, 2}, {3, 8}}));
    CHECK_FALSE(overlaps(a, Aabb2{{0, 9}, {1, 10}}));
    CHECK(contains(a, Vec2{1, 8}));
    CHECK_FALSE(contains(a, Vec2{-4, 8}));
    CHECK_FALSE(contains(a, b));
    const auto both = aabb_union(a, b);
    CHECK(contains(both, a));
    CHECK(contains(both, b));
    CHECK(perimeter(both) == 28);
}

TEST_CASE("mat2 asymmetric system distinguishes columns and signs") {
    const Mat2 m{{{3, 1}, {5, 2}}};
    CHECK(m * Vec2{-2, 2} == Vec2{4, 2});
    const Mat2 inv = inverse(m);
    CHECK(inv.columns[0] == Vec2{2, -1});
    CHECK(inv.columns[1] == Vec2{-5, 3});
    const auto result = try_inverse(m);
    REQUIRE(result.has_value());
    CHECK(result->columns[0] == Vec2{2, -1});
    CHECK(inverse_or_zero(m).columns[1] == Vec2{-5, 3});
    CHECK(solve(m, {1, 0}) == Vec2{2, -1});
    CHECK(solve(m, {4, 2}) == Vec2{-2, 2});
}

TEST_CASE("mat2 tiny invertible blocks do not collapse to singular") {
    const Mat2 m{{{0x1p-80f, 0}, {0, 0x1p-80f}}};
    CHECK(inverse(m).columns[0] == Vec2{0x1p80f, 0});
    CHECK(solve(m, {0, 1}) == Vec2{0, 0x1p80f});
}

TEST_CASE("mat2 singular inverse traps unless a fallback is requested") {
    static constexpr Mat2 m{{{1, -2}, {-3, 6}}};
    CHECK_FALSE(try_inverse(m));
#if defined(HX_POSIX)
    CHECK(hx::test::child_rejects([] { (void)inverse(m); }));
#endif
    CHECK(inverse_or_zero(m).columns[0] == Vec2{});
    CHECK(inverse_or_zero(m).columns[1] == Vec2{});
    CHECK(solve(m, {1, 1}) == Vec2{});
}

TEST_CASE("mat2 rejects results outside binary32 before narrowing") {
    static constexpr Mat2 tiny{{{0x1p-129f, 0}, {0, 1}}};
    CHECK_FALSE(try_inverse(tiny));
#if defined(HX_POSIX)
    static constexpr Mat2 m{{{0.5f, 0}, {0, 0.5f}}};
    CHECK(hx::test::child_rejects([] { (void)inverse(tiny); }));
    CHECK(hx::test::child_rejects([] { (void)inverse_or_zero(tiny); }));
    CHECK(hx::test::child_rejects([] { (void)solve(m, {0x1p127f, 1}); }));
#endif
}
