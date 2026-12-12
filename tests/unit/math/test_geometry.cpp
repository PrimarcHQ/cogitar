#include "cogitar/math/conventions.hpp"
#include "cogitar/math/geometry.hpp"
#include "cogitar/math/projection.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"

#include <limits>

using namespace hx;
using namespace hx::math;

namespace {

constexpr Aabb box{{-1, -2, -3}, {1, 2, 3}};
constexpr Sphere sphere{{0, 0, 0}, 1};
constexpr Plane plane{{1, 0, 0}, -2};
constexpr Vec3 forward{0, 0, -1};
constexpr Vec3 right{1, 0, 0};
constexpr Vec3 up{0, 1, 0};

// x_clip = x, y_clip = -y, z_clip = 2, w_clip = -z.
constexpr Mat4x4 infinite_projection{{{1, 0, 0, 0}, {0, -1, 0, 0},
                                     {0, 0, 0, -1}, {0, 0, 2, 0}}};

}

TEST_CASE("geometry_closed_bounds_contain_faces_and_allow_point_bounds") {
    CHECK(contains(box, {1, 2, 3}));
    CHECK_FALSE(contains(box, {1, 2, 3.25f}));
    CHECK(contains(sphere, {-1, 0, 0}));
    CHECK_FALSE(contains(sphere, {-1, 0, 0.25f}));
    constexpr Aabb point{{2, 4, -8}, {2, 4, -8}};
    CHECK(contains(point, {2, 4, -8}));
    CHECK_FALSE(contains(point, {2, 4, -7.5f}));
    CHECK(contains(Sphere{{2, 4, -8}, 0}, {2, 4, -8}));
}

TEST_CASE("geometry_overlap_includes_contact_without_accepting_corner_gaps") {
    CHECK(overlaps(box, Aabb{{1, 2, 3}, {2, 4, 8}}));
    CHECK_FALSE(overlaps(box, Aabb{{1, 2.25f, 3}, {2, 4, 8}}));
    CHECK(overlaps(sphere, Sphere{{2.5f, 0, 0}, 1.5f}));
    CHECK_FALSE(overlaps(sphere, Sphere{{2.5f, 0, 0}, 1.25f}));
    CHECK(overlaps(box, Sphere{{2, 1, 1}, 1}));
    CHECK_FALSE(overlaps(box, Sphere{{2, 3, 1}, 1}));
    CHECK(overlaps(box, Sphere{{1, 2, 3}, 0}));
}

TEST_CASE("geometry_sphere_distance_comparisons_keep_the_f32_exponent_range") {
    constexpr f32 largest = std::numeric_limits<f32>::max();
    constexpr f32 smallest = std::numeric_limits<f32>::denorm_min();
    CHECK_FALSE(contains(Sphere{{largest, 0, 0}, largest}, {-largest, 0, 0}));
    CHECK_FALSE(contains(Sphere{{0, 0, 0}, smallest}, {2 * smallest, 0, 0}));
    CHECK_FALSE(overlaps(Sphere{{largest, 0, 0}, largest}, Sphere{{-largest, 0, 0}, 1}));
}

TEST_CASE("geometry_plane_classifies_both_sides_and_counts_contact_as_straddling") {
    CHECK(classify(plane, box) == PlaneSide::back);
    CHECK(classify(plane, Aabb{{3, -2, -3}, {4, 2, 3}}) == PlaneSide::front);
    CHECK(classify(plane, Aabb{{2, -2, -3}, {4, 2, 3}}) == PlaneSide::straddling);
    CHECK(classify(Plane{{-1, 0, 0}, 2}, box) == PlaneSide::front);
    CHECK(classify(plane, sphere) == PlaneSide::back);
    CHECK(classify(plane, Sphere{{4, 0, 0}, 1}) == PlaneSide::front);
    CHECK(classify(plane, Sphere{{3, 0, 0}, 1}) == PlaneSide::straddling);
    CHECK(classify(plane, Sphere{{2, 0, 0}, 0}) == PlaneSide::straddling);
}

TEST_CASE("geometry_infinite_reversed_z_frustum_uses_inward_planes_in_documented_order") {
    const auto frustum = Frustum::from_view_projection(infinite_projection);
    REQUIRE(frustum.has_value());
    const auto& planes = frustum->planes();
    CHECK(planes[0].normal.x > 0);
    CHECK(planes[1].normal.x < 0);
    CHECK(planes[2].normal.y > 0);
    CHECK(planes[3].normal.y < 0);
    CHECK(planes[4].normal == forward);
    CHECK(planes[4].distance_m == -2);
    CHECK(planes[5].normal == Vec3{0, 0, 1});
    CHECK(planes[5].distance_m == std::numeric_limits<f32>::infinity());
    for (const Plane& face : planes) {
        CHECK(length_squared(face.normal) == doctest::Approx(1).epsilon(1e-6));
    }
    CHECK(contains(*frustum, {-2, 2, -2}));
    CHECK(contains(*frustum, {0, 0, -0x1p100f}));
    CHECK_FALSE(contains(*frustum, {0, 0, -1.75f}));
    CHECK_FALSE(contains(*frustum, {0, -2.25f, -2}));
    CHECK_FALSE(contains(*frustum, {2.25f, 0, -2}));
    CHECK_FALSE(contains(*frustum, {0, 0, 2}));
}

TEST_CASE("geometry_frustum_culls_bounds_and_preserves_near_contact") {
    const auto frustum = Frustum::from_view_projection(infinite_projection);
    REQUIRE(frustum.has_value());
    CHECK(classify(*frustum, Aabb{{-1, -1, -5}, {1, 1, -3}}) == FrustumRelation::inside);
    CHECK(classify(*frustum, Aabb{{-1, -1, -2}, {1, 1, -1}}) == FrustumRelation::intersecting);
    CHECK(classify(*frustum, Aabb{{-1, -1, -1.5f}, {1, 1, -1}}) == FrustumRelation::outside);
    CHECK(classify(*frustum, Sphere{{0, 0, -4}, 0.5f}) == FrustumRelation::inside);
    CHECK(classify(*frustum, Sphere{{0, 0, -2.5f}, 0.5f}) == FrustumRelation::intersecting);
    CHECK(classify(*frustum, Sphere{{4, 0, -2}, 0.5f}) == FrustumRelation::outside);
}

TEST_CASE("geometry_extraction_places_finite_far_and_transformed_near_in_world_space") {
    // z_clip = z/2 + 3: depth 1 at z=-2, and depth 0 at z=-6.
    Mat4x4 finite = infinite_projection;
    finite.columns[2].z = 0.5f;
    finite.columns[3].z = 3.0f;
    const auto frustum = Frustum::from_view_projection(finite);
    REQUIRE(frustum.has_value());
    CHECK(contains(*frustum, {0, 0, -6}));
    CHECK_FALSE(contains(*frustum, {0, 0, -6.25f}));
    CHECK(classify(*frustum, Sphere{{0, 0, -6.5f}, 0.5f}) == FrustumRelation::intersecting);
    CHECK(classify(*frustum, Aabb{{0, 0, -8}, {1, 1, -7}}) == FrustumRelation::outside);

    // View -Z is world +X; the eye is (3, 2, 1).
    constexpr Mat4x4 view{{{0, 0, -1, 0}, {0, 1, 0, 0}, {1, 0, 0, 0},
                           {-1, -2, 3, 1}}};
    const auto turned = Frustum::from_view_projection(infinite_projection * view);
    REQUIRE(turned.has_value());
    CHECK(contains(*turned, {5, 2, 1}));
    CHECK_FALSE(contains(*turned, {4.75f, 2, 1}));
    CHECK_FALSE(contains(*turned, {5, 2, 3.25f}));

    const auto projected = Frustum::from_view_projection(
        perspective_reversed_z_infinite(pi_f32 / 2, 1.0f, 2.0f));
    REQUIRE(projected.has_value());
    CHECK(contains(*projected, {0, 0, -4}));
    CHECK_FALSE(contains(*projected, {0, 0, -1}));
}

TEST_CASE("geometry_degenerate_or_nonfinite_frusta_do_not_become_valid_cullers") {
    CHECK_FALSE(Frustum::from_view_projection(Mat4x4{}).has_value());
    Mat4x4 singular = infinite_projection;
    singular.columns[0].y = 1;
    singular.columns[1].x = -1;
    CHECK_FALSE(Frustum::from_view_projection(singular).has_value());
    Mat4x4 impossible_far = infinite_projection;
    impossible_far.columns[3].z = -2;
    CHECK_FALSE(Frustum::from_view_projection(impossible_far).has_value());
    Mat4x4 nonfinite = infinite_projection;
    nonfinite.columns[3].w = std::numeric_limits<f32>::infinity();
    CHECK_FALSE(Frustum::from_view_projection(nonfinite).has_value());
    constexpr Mat4x4 negative_w{{{1, 0, 0, 0}, {0, -1, 0, 0},
                                 {0, 0, -1, 0}, {0, 0, 0, -1}}};
    CHECK_FALSE(Frustum::from_view_projection(negative_w).has_value());
}

TEST_CASE("geometry_reversed_z_orthographic_frustum_keeps_parallel_sides_and_two_depth_faces") {
    // The clip inequalities give x in [0, 4], y in [-5, 3] and z in [-10, -2].
    constexpr Mat4x4 clip_from_world{{{0.5f, 0, 0, 0}, {0, -0.25f, 0, 0},
                                      {0, 0, 0.125f, 0}, {-1, -0.25f, 1.25f, 1}}};
    const auto frustum = Frustum::from_view_projection(clip_from_world);
    REQUIRE(frustum.has_value());
    CHECK(contains(*frustum, {0, 3, -2}));
    CHECK(contains(*frustum, {4, -5, -10}));
    CHECK_FALSE(contains(*frustum, {4.25f, 0, -9}));
    CHECK_FALSE(contains(*frustum, {2, 3.25f, -4}));
    CHECK_FALSE(contains(*frustum, {2, 0, -1.75f}));
    CHECK_FALSE(contains(*frustum, {2, 0, -10.25f}));
    CHECK(classify(*frustum, Aabb{{1, -4, -9}, {3, 2, -3}}) == FrustumRelation::inside);
    CHECK(classify(*frustum, Aabb{{1, -4, -11}, {3, 2, -9}}) == FrustumRelation::intersecting);
    CHECK(classify(*frustum, Aabb{{1, -4, -12}, {3, 2, -11}}) == FrustumRelation::outside);
}

TEST_CASE("geometry_ray_box_handles_parallel_faces_and_ray_interval_endpoints") {
    CHECK(ray_hit_distance_m(Ray{{-3, 2, 3}, {1, -0.0f, 0}}, box) == 2);
    CHECK_FALSE(ray_hit_distance_m(Ray{{-3, 2.25f, 3}, right}, box).has_value());
    CHECK(ray_hit_distance_m(Ray{{4, 0, 0}, -right}, box) == 3);
    CHECK_FALSE(ray_hit_distance_m(Ray{{4, 0, 0}, right}, box).has_value());
    CHECK(ray_hit_distance_m(Ray{{1, 0, 0}, right}, box) == 0);
    CHECK(ray_hit_distance_m(Ray{{0, 0, 0}, right}, box) == 0);
    CHECK(ray_hit_distance_m(Ray{{-3, 0, 0}, right}, Aabb{{0, 0, 0}, {0, 0, 0}}) == 3);
    constexpr f32 tiny = std::numeric_limits<f32>::denorm_min();
    CHECK(ray_hit_distance_m(Ray{{-3, 2, 0}, {1, -tiny, 0}}, box) == 2);
    CHECK_FALSE(ray_hit_distance_m(Ray{{-3, 2, 0}, {1, tiny, 0}}, box).has_value());
    CHECK_FALSE(ray_hit_distance_m(Ray{{-3, 3, 0}, {0.6f, 0.8f, 0}}, box).has_value());
}

TEST_CASE("geometry_ray_sphere_reports_first_contact_tangency_and_inside_origin") {
    CHECK(ray_hit_distance_m(Ray{{-2, 0, 0}, right}, sphere) == 1);
    CHECK(ray_hit_distance_m(Ray{{-2, 1, 0}, right}, sphere) == 2);
    CHECK(ray_hit_distance_m(Ray{{0, 0, 0}, right}, sphere) == 0);
    CHECK(ray_hit_distance_m(Ray{{-2, 0, 0}, right}, Sphere{{0, 0, 0}, 0}) == 2);
    CHECK_FALSE(ray_hit_distance_m(Ray{{-2, 1.25f, 0}, right}, sphere).has_value());
    CHECK_FALSE(ray_hit_distance_m(Ray{{2, 0, 0}, right}, sphere).has_value());
    CHECK_FALSE(ray_hit_distance_m(Ray{{-0x1p60f, 2, 0}, right}, sphere).has_value());
}

TEST_CASE("geometry_ray_plane_is_two_sided_and_distinguishes_coplanar_from_parallel") {
    CHECK(ray_hit_distance_m(Ray{{0, 0, 0}, right}, plane) == 2);
    CHECK(ray_hit_distance_m(Ray{{4, 0, 0}, -right}, plane) == 2);
    CHECK(ray_hit_distance_m(Ray{{2, 0, 0}, up}, plane) == 0);
    CHECK_FALSE(ray_hit_distance_m(Ray{{0, 0, 0}, up}, plane).has_value());
    CHECK_FALSE(ray_hit_distance_m(Ray{{0, 0, 0}, -right}, plane).has_value());
    constexpr f32 tiny = std::numeric_limits<f32>::denorm_min();
    CHECK(ray_hit_distance_m(Ray{{0, 0, 0}, {tiny, 1, 0}}, plane) ==
          std::numeric_limits<f32>::infinity());
}

TEST_CASE("geometry_transform_bounds_reflects_shears_and_collapses_axes") {
    constexpr Mat3x4 transform{{{-2, 0, 0}, {1, 2, 0}, {0, -1, 0}, {0.5f, 1, -4}}};
    const Aabb result = transform_aabb(transform, box);
    CHECK(result.min_m == Vec3{-3.5f, -6, -4});
    CHECK(result.max_m == Vec3{4.5f, 8, -4});

    Mat3x4 shift = mat3x4_identity;
    shift.columns[3].x = 0x1p-25f;
    const Aabb shifted = transform_aabb(shift, Aabb{{1, 0, 0}, {1, 0, 0}});
    CHECK(shifted.min_m.x == 1.0f);
    CHECK(shifted.max_m.x == 0x1.000002p0f);
}

#if defined(HX_POSIX)
TEST_CASE("geometry_infinite_far_sentinel_frustum_still_culls_distant_bounds") {
    const auto frustum = Frustum::from_view_projection(infinite_projection);
    REQUIRE(frustum.has_value());
    const Aabb distant{{-1, -1, -0x1p60f}, {1, 1, -0x1p59f}};
    CHECK(classify(*frustum, distant) == FrustumRelation::inside);
}

TEST_CASE("geometry_infinite_far_sentinel_plane_traps_primitive_queries") {
    CHECK(test::child_traps([] {
        const auto f = Frustum::from_view_projection(infinite_projection);
        if (f) (void)classify(f->planes().back(), box);
    }));
    CHECK(test::child_traps([] {
        const auto f = Frustum::from_view_projection(infinite_projection);
        if (f) (void)classify(f->planes().back(), sphere);
    }));
    CHECK(test::child_traps([] {
        const auto f = Frustum::from_view_projection(infinite_projection);
        if (f) (void)ray_hit_distance_m(Ray{{0, 0, 0}, forward}, f->planes().back());
    }));
}

TEST_CASE("geometry_queries_trap_on_invalid_primitives") {
    CHECK(test::child_traps([] { (void)contains(Aabb{{1, 0, 0}, {0, 0, 0}}, {0, 0, 0}); }));
    CHECK(test::child_traps([] { (void)overlaps(box, Sphere{{0, 0, 0}, -1}); }));
    CHECK(test::child_traps([] { (void)classify(Plane{{2, 0, 0}, 0}, sphere); }));
    CHECK(test::child_traps([] { (void)ray_hit_distance_m(Ray{{0, 0, 0}, {}}, box); }));
    CHECK(test::child_traps([] {
        (void)contains(box, {0, std::numeric_limits<f32>::quiet_NaN(), 0});
    }));
}

namespace {

constexpr f32 quiet_nan = std::numeric_limits<f32>::quiet_NaN();
constexpr f32 positive_infinity = std::numeric_limits<f32>::infinity();
constexpr Aabb inverted_box{{0, 1, 0}, {0, 0, 0}};
constexpr Sphere negative_sphere{{0, 0, 0}, -1};
constexpr Ray invalid_direction{{0, 0, 0}, {2, 0, 0}};
constexpr Ray nonfinite_origin{{0, quiet_nan, 0}, right};

}

TEST_CASE("geometry_bounds_transforms_reject_invalid_inputs_and_overflow") {
    CHECK(test::child_traps([] { (void)transform_aabb(mat3x4_identity, inverted_box); }));
    CHECK(test::child_traps([] {
        Mat3x4 transform = mat3x4_identity;
        transform.columns[3].y = positive_infinity;
        (void)transform_aabb(transform, box);
    }));
    CHECK(test::child_traps([] {
        constexpr f32 largest = std::numeric_limits<f32>::max();
        Mat3x4 transform = mat3x4_identity;
        transform.columns[0].x = 2.0f;
        (void)transform_aabb(transform, Aabb{{0, 0, 0}, {largest, 1, 1}});
    }));
}

TEST_CASE("geometry_overlap_and_classification_reject_invalid_bounds") {
    CHECK(test::child_traps([] { (void)overlaps(box, inverted_box); }));
    CHECK(test::child_traps([] { (void)overlaps(sphere, negative_sphere); }));
    CHECK(test::child_traps([] { (void)overlaps(inverted_box, sphere); }));
    CHECK(test::child_traps([] { (void)classify(plane, inverted_box); }));
    CHECK(test::child_traps([] { (void)classify(plane, Sphere{{0, 0, quiet_nan}, 1}); }));
    CHECK(test::child_traps([] {
        const auto f = Frustum::from_view_projection(infinite_projection);
        if (f) (void)classify(*f, inverted_box);
    }));
    CHECK(test::child_traps([] {
        const auto f = Frustum::from_view_projection(infinite_projection);
        if (f) (void)classify(*f, negative_sphere);
    }));
}

TEST_CASE("geometry_ray_queries_reject_invalid_rays_and_targets") {
    CHECK(test::child_traps([] { (void)ray_hit_distance_m(nonfinite_origin, box); }));
    CHECK(test::child_traps([] { (void)ray_hit_distance_m(invalid_direction, sphere); }));
    CHECK(test::child_traps([] { (void)ray_hit_distance_m(nonfinite_origin, plane); }));
    CHECK(test::child_traps([] { (void)ray_hit_distance_m(Ray{{}, right}, inverted_box); }));
    CHECK(test::child_traps([] { (void)ray_hit_distance_m(Ray{{}, right}, negative_sphere); }));
    CHECK(test::child_traps([] {
        (void)ray_hit_distance_m(Ray{{}, right}, Plane{{0, 0, 0}, -1});
    }));
}

TEST_CASE("geometry_standalone_planes_reject_nonfinite_distances") {
    CHECK(test::child_traps([] { (void)classify(Plane{right, quiet_nan}, box); }));
    CHECK(test::child_traps([] { (void)classify(Plane{right, -positive_infinity}, sphere); }));
    CHECK(test::child_traps([] {
        (void)ray_hit_distance_m(Ray{{}, right}, Plane{right, quiet_nan});
    }));
}
#endif
