#include "cogitar/math/obb.hpp"
#include "cogitar/math/projection.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"

#include <bit>
#include <limits>

namespace {
using namespace hx;
using namespace hx::math;

constexpr Obb cube{{}, {1, 1, 1}, quat_identity};
// Cycles X to Y, Y to Z and Z to X without rounding.
constexpr Quat cycle{0.5f, 0.5f, 0.5f, 0.5f};
constexpr Obb turned{{3, 4, 5}, {2, 1, 3}, cycle};

// Sandwich products avoid both the production rotation matrix and f32 corners.
Vec3d rotated(Quat q, Vec3d v, bool inverse = false) {
    const Quatd a{static_cast<f64>(q.x), static_cast<f64>(q.y), static_cast<f64>(q.z), static_cast<f64>(q.w)},
        b{-static_cast<f64>(q.x), -static_cast<f64>(q.y), -static_cast<f64>(q.z), static_cast<f64>(q.w)};
    const Quatd p{v.x, v.y, v.z, 0};
    const auto r = inverse ? b * p * a : a * p * b;
    return Vec3d{r.x, r.y, r.z} / dot(a, a);
}

void check_image(const Mat3x4& m, const Obb& source, const Obb& fit) {
    const auto [x, y, z] = widen(source.half_extents_m);
    const auto e = fit.half_extents_m;
    for (int i = 0; i < 8; ++i) {
        const Vec3d offset{i & 1 ? x : -x, i & 2 ? y : -y, i & 4 ? z : -z};
        const auto p = widen(source.centre_m) + rotated(source.rotation, offset);
        const auto& [a, b, c, t] = m.columns;
        const auto world = widen(a) * p.x + widen(b) * p.y + widen(c) * p.z + widen(t);
        const auto local = rotated(fit.rotation, world - widen(fit.centre_m), true);
        CHECK(std::fabs(local.x) <= e.x);
        CHECK(std::fabs(local.y) <= e.y);
        CHECK(std::fabs(local.z) <= e.z);
    }
}

TEST_CASE("obb_closed_face_does_not_bridge_one_float_step") {
    CHECK(overlaps(Aabb{{1, -1, -1}, {2, 1, 1}}, cube));
    CHECK_FALSE(overlaps(Aabb{{1 + 0x1p-23f, -1, -1}, {2, 1, 1}}, cube));
}

TEST_CASE("obb_each_face_and_edge_pair_can_be_the_only_separator") {
    // Columns for (1,2,3,4)/sqrt(30), multiplied by 15. Each normal exposes
    // a facet of the Minkowski sum. Move just beyond its relative interior:
    // the midpoint of each free edge (or face) contributes zero on that axis.
    constexpr Vec3 a[]{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    constexpr Vec3 b[]{{2, 14, -5}, {-10, 5, 10}, {11, 2, 10}};
    const Quat q = normalize(Quat{1, 2, 3, 4});
    const auto facet = [&](Vec3 n) {
        Vec3 contact{};
        for (Vec3 v : a) contact = contact + v * f32((dot(n, v) > 0) - (dot(n, v) < 0));
        for (Vec3 v : b) contact = contact + v * (f32((dot(n, v) > 0) - (dot(n, v) < 0)) / 15);
        const Vec3 step = normalize(n) * 0.001f;
        CHECK(overlaps(cube, Obb{contact - step, {1, 1, 1}, q}));
        CHECK_FALSE(overlaps(cube, Obb{contact + step, {1, 1, 1}, q}));
    };
    for (Vec3 x : a) facet(x);
    for (Vec3 y : b) facet(y);
    for (Vec3 x : a) for (Vec3 y : b) facet(cross(x, y));
}

TEST_CASE("obb_coincident_faces_survive_parallel_and_nearly_parallel_edges") {
    const Obb a{{}, {1, 1, 1}, cycle};
    CHECK(overlaps(a, Obb{{0, 2, 0}, {1, 1, 1}, cycle}));
    CHECK_FALSE(overlaps(a, Obb{{0, 2 + 0x1p-22f, 0}, {1, 1, 1}, cycle}));
    const auto twist = quat_from_axis_angle({0, 1, 0}, 0x1p-20f);
    CHECK(overlaps(a, Obb{{0, 2, 0}, {1, 1, 1}, twist * cycle}));
}

TEST_CASE("obb_signed_local_scale_preserves_corner_order_and_closed_bounds") {
    const auto box = obb_from_aabb({{0, -1, -1}, {2, 1, 1}}, {{3, 6, 5}, cycle, {-2, 1, 3}});
    CHECK(box.centre_m == turned.centre_m);
    CHECK(box.rotation == cycle);
    CHECK(box.half_extents_m == turned.half_extents_m);
    const auto points = corners(box);
    CHECK(points[0] == Vec3{0, 2, 4});
    CHECK(points[1] == Vec3{0, 6, 4});
    CHECK(points[2] == Vec3{0, 2, 6});
    CHECK(points[4] == Vec3{6, 2, 4});
    CHECK(enclosing_aabb(box).min_m == Vec3{0, 2, 4});
    CHECK(enclosing_aabb(box).max_m == Vec3{6, 6, 6});
    CHECK(contains(box, {6, 6, 6}));
    CHECK_FALSE(contains(box, {3, 4, 7}));
    CHECK(overlaps(box, Sphere{{3, 4, 7}, 1}));
    CHECK_FALSE(overlaps(box, Sphere{{6, 7, 7}, 1}));
    CHECK(classify(Plane{{0, 0, 1}, -6}, box) == PlaneSide::straddling);
    CHECK(classify(Plane{{0, 0, 1}, -7}, box) == PlaneSide::back);
    CHECK(classify(Plane{{0, 0, 1}, -3}, box) == PlaneSide::front);
}

TEST_CASE("obb_nonuniform_world_scale_cannot_drop_shear") {
    const Obb diamond{{}, {1, 1, 1}, quat_from_axis_angle({0, 0, 1}, 0.7853981634f)};
    const auto stretch = to_mat3x4(Transform{.scale = {2, 1, 1}});
    const auto fit = transform_obb(stretch, diamond);
    check_image(stretch, diamond, fit);
    const auto e = fit.half_extents_m;
    // The smallest f32 not below sqrt(2) bounds both outward-rounded widths.
    constexpr f64 upper_root = 0x1.6a09e8p0;
    CHECK(f64(e.x) * f64(e.y) * f64(e.z) <= 2 * upper_root * upper_root);
}

TEST_CASE("obb_rotated_shear_on_both_sides_of_frame_threshold_encloses_long_edges") {
    // At 45 degrees the signed dot changes by sqrt(2) ulps per step.
    constexpr f32 h = 0.70710677f;
    for (f32 skew : {5 * 0x1p-24f, 6 * 0x1p-24f}) {
        const Mat3x4 m{{{h, h, 0}, {-h + skew, h + skew, 0}, {0, 0, 1}, {}}};
        const Obb rod{{}, {1, 0x1p22f, 1}, quat_identity};
        check_image(m, rod, transform_obb(m, rod));
    }
}

TEST_CASE("obb_proxy_endpoints_round_out_even_for_sub_ulp_extents") {
    const Obb tiny{{1, -1, 0}, {0x1p-26f, 0x1p-26f, 0}, quat_identity};
    const auto a = enclosing_aabb(tiny);
    CHECK(f64(a.min_m.x) <= 1 - 0x1p-26);
    CHECK(f64(a.max_m.x) >= 1 + 0x1p-26);
    CHECK(f64(a.min_m.y) <= -1 - 0x1p-26);
    CHECK(f64(a.max_m.y) >= -1 + 0x1p-26);
}

TEST_CASE("obb_small_shear_is_not_a_rigid_motion_on_a_long_box") {
    auto shear = mat3x4_identity;
    shear.columns[1].x = 0x1p-23f;
    const Obb long_box{{}, {1, 0x1p23f, 1}, quat_identity};
    CHECK(contains(transform_obb(shear, long_box), {2, 0x1p23f, 1}));
}

TEST_CASE("obb_aligned_scale_preserves_a_collapsed_rotated_rectangle") {
    const Quat q = quat_from_axis_angle({0, 0, 1}, 0.7f);
    const auto m = to_mat3x4(Transform{{}, q, {2, -3, 0}});
    const auto flat = transform_obb(m, cube);
    check_image(m, cube, flat);
    CHECK(flat.half_extents_m.x == doctest::Approx(2));
    CHECK(flat.half_extents_m.y == doctest::Approx(3));
    CHECK(flat.half_extents_m.z == 0);
    CHECK_FALSE(contains(flat, {3, 3, 0}));
}

TEST_CASE("obb_rational_rotation_rounds_corners_to_nearest_and_proxy_outwards") {
    // A 1:3 half-angle ratio gives cos = 4/5, sin = 3/5.
    constexpr f32 s = 0.316226959228515625f;
    constexpr Obb b{{}, {1, 2, 1}, {0, 0, s, 3 * s}};
    const auto points = corners(b);
    const auto bounds = enclosing_aabb(b);
    const auto bits = [](Vec3 v) { return std::bit_cast<std::array<u32, 3>>(v); };
    CHECK(bits(points[7]) == bits({-0.4f, 2.2f, 1}));
    CHECK(bits(points[1]) == bits({2, -1, -1}));
    CHECK(bounds.min_m.x <= -2);
    CHECK(bounds.max_m.x >= 2);
    CHECK(bits(bounds.min_m).at(1) == std::bit_cast<u32>(-2.2f));
    CHECK(bits(bounds.max_m).at(1) == std::bit_cast<u32>(2.2f));
}

TEST_CASE("obb_rigid_motion_composes_in_world_order_without_growing_extents") {
    const Quat turn{1, 0, 0, 0};
    const auto moved = transform_obb(to_mat3x4(Transform{{1, 2, 3}, turn}), turned);
    CHECK(moved.rotation == turn * cycle);
    CHECK(moved.centre_m == Vec3{4, -2, -2});
    CHECK(moved.half_extents_m == turned.half_extents_m);
    const Quat third_turn{0.5f, -0.5f, -0.5f, 0.5f};
    const auto m = to_mat3x4(Transform{{1, 2, 3}, third_turn});
    const auto composed = transform_obb(m, turned);
    CHECK(composed.rotation == third_turn * cycle);
    CHECK(composed.half_extents_m == turned.half_extents_m);
    check_image(m, turned, composed);
}

TEST_CASE("obb_local_x_ray_keeps_closed_parallel_slabs") {
    for (Vec3 start : {Vec3{3, -3, 5}, Vec3{6, -3, 6}}) {
        const auto hit = ray_hit_distance_m({start, {0, 1, 0}}, turned);
        REQUIRE(hit.has_value());
        CHECK(std::bit_cast<u32>(*hit) == std::bit_cast<u32>(5.0f));
    }
    CHECK_FALSE(ray_hit_distance_m({{7, -3, 6}, {0, 1, 0}}, turned));
    CHECK(ray_hit_distance_m({{3, 4, 5}, {1, 0, 0}}, turned) == 0.0f);
}

TEST_CASE("obb_frustum_accepts_aligned_boxes_beyond_f32_bounds") {
    const auto f = Frustum::from_view_projection(perspective_reversed_z_infinite(1, 1, 1));
    REQUIRE(f.has_value());
    const Obb behind{{0x1.8p127f, 0, 10}, {0x1p127f, 1, 1}, quat_identity};
    CHECK(classify(*f, behind) == FrustumRelation::outside);
    // Even a unit extent exceeds the limit when the centre is already there.
    const Obb below{{0, -std::numeric_limits<f32>::max(), -10}, {1, 1, 1}, quat_identity};
    CHECK(classify(*f, below) == FrustumRelation::outside);
    const Obb distant{{0, 0, -0x1.8p127f}, {1, 1, 0x1p127f}, quat_identity};
    CHECK(classify(*f, distant) == FrustumRelation::inside);
}

TEST_CASE("obb_rotated_frustum_agrees_with_eight_corner_plane_votes") {
    const auto f = Frustum::from_view_projection(perspective_reversed_z_infinite(1, 1, 1));
    REQUIRE(f.has_value());
    for (int i = -12; i <= 12; ++i) {
        const Obb box{{f32(i), 0, -10}, {2, 1, 1}, normalize(Quat{1, 2, 3, 4})};
        auto expected = FrustumRelation::inside;
        for (const Plane& p : f->planes()) {
            bool any = false;
            for (Vec3 v : corners(box)) {
                const f32 d = dot(p.normal, v) + p.distance_m;
                if (d >= 0) any = true;
                if (d <= 0) expected = FrustumRelation::intersecting;
            }
            if (!any) {
                expected = FrustumRelation::outside;
                break;
            }
        }
        CHECK(classify(*f, box) == expected);
    }
}

#if defined(HX_POSIX)
TEST_CASE("obb_invalid_inputs_trap_in_children") {
    CHECK(test::child_traps([] { (void)corners({{}, {-1, 0, 0}, cycle}); }));
    CHECK(test::child_traps([] { (void)overlaps(cube, Obb{{}, {}, {0, 0, 0, 2}}); }));
    CHECK(test::child_traps([] { (void)contains(cube, {0, std::numeric_limits<f32>::infinity(), 0}); }));
}
#endif
}
