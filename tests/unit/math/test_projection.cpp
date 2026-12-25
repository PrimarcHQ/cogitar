// EDT-03-t01 rows P test the reversed-Z infinite projection, pixel and ray conversions and metres
// per pixel. Expected values come from the packet's closed forms evaluated in f64.
#include "cogitar/math/conventions.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/projection.hpp"
#include "cogitar/math/world_position.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"

#include <cmath>
#include <limits>
#include <optional>

using namespace hx;
using namespace hx::math;

namespace {

constexpr f32 fov_default_rad = 1.04719755f;
constexpr f32 nan_f32 = std::numeric_limits<f32>::quiet_NaN();

Mat4x4 matrix_row_1() {
    return perspective_reversed_z_infinite(pi_f32 / 2, 2.0f, 0.1f);
}

bool is_near(f64 actual, f64 expected, f64 tolerance) {
    return std::fabs(actual - expected) <= tolerance;
}

bool is_near_relative(f64 actual, f64 expected, f64 relative) {
    return std::fabs(actual - expected) <= relative * std::fabs(expected);
}

Mat4x4 with_element(Mat4x4 m, u32 row, u32 column, f32 value) {
    f32* lane[4] = {&m.columns[column].x, &m.columns[column].y, &m.columns[column].z,
                    &m.columns[column].w};
    *lane[row] = value;
    return m;
}

void sink_ray(const Mat4x4& m) {
    [[maybe_unused]] const Vec3d ray = view_ray_direction(m, NdcPoint{0.0, 0.0});
}

}

TEST_CASE("perspective_puts_the_documented_values_in_four_elements_and_zero_in_the_rest") {
    const Mat4x4 m = matrix_row_1();
    CHECK(element(m, 0, 0) == 0.4999999701976776f);
    CHECK(element(m, 1, 1) == -0.9999999403953552f);
    CHECK(element(m, 2, 3) == 0.1f);
    CHECK(element(m, 3, 2) == -1.0f);
    for (u32 row = 0; row < 4; ++row) {
        for (u32 column = 0; column < 4; ++column) {
            const bool is_named = (row == 0 && column == 0) || (row == 1 && column == 1) ||
                                  (row == 2 && column == 3) || (row == 3 && column == 2);
            if (is_named) continue;
            CAPTURE(row);
            CAPTURE(column);
            CHECK(element(m, row, column) == 0.0f);
        }
    }
}

TEST_CASE("perspective_scales_the_first_diagonal_by_the_aspect_ratio") {
    const Mat4x4 camera = perspective_reversed_z_infinite(fov_default_rad, 16.0f / 9.0f, 0.1f);
    CHECK(element(camera, 0, 0) == 0.9742785096168518f);
    CHECK(element(camera, 1, 1) == -1.7320507764816284f);
    const Mat4x4 square_fov = perspective_reversed_z_infinite(pi_f32 / 2, 256.0f / 144.0f, 0.1f);
    CHECK(element(square_fov, 0, 0) == 0.5625f);
    const Mat4x4 window = perspective_reversed_z_infinite(fov_default_rad, 2560.0f / 1412.0f, 0.1f);
    CHECK(element(window, 0, 0) == 0.9553342461585999f);
}

TEST_CASE("perspective_maps_view_depth_to_near_over_distance_in_clip_space") {
    const Mat4x4 m = matrix_row_1();
    CHECK(m * Vec4{0, 0, -0.1f, 1} == Vec4{0, 0, 0.1f, 0.1f});
    CHECK(m * Vec4{0, 0, -1000, 1} == Vec4{0, 0, 0.1f, 1000});
    CHECK(m * Vec4{1, 1, -2, 1} == Vec4{0.4999999701976776f, -0.9999999403953552f, 0.1f, 2});
}

TEST_CASE("reversed_z_maps_the_near_plane_and_infinity_to_opposite_ndc_depths") {
    constexpr f32 near_m = 0.1f;
    const Mat4x4 m = matrix_row_1();
    const Vec4 near_clip = m * Vec4{0, 0, -near_m, 1};
    HX_REQUIRE(near_clip.w > 0.0f);
    CHECK(near_clip.z / near_clip.w == 1.0f);

    // A homogeneous direction (w = 0) is the limit of a point receding to infinity.
    const Vec4 infinity_clip = m * Vec4{0, 0, -1, 0};
    HX_REQUIRE(infinity_clip.w > 0.0f);
    CHECK(infinity_clip.z / infinity_clip.w == 0.0f);

    // At 90 degrees and aspect 2, the frustum half-width and half-height at depth 1 are 2 and 1.
    // Two binary32 epsilons allow for rounding the supplied FOV and the focal scale.
    constexpr f32 tolerance = 2.0f * std::numeric_limits<f32>::epsilon();
    for (const f32 side : {-1.0f, 1.0f}) {
        const Vec4 corner_clip = m * Vec4{2.0f * side, side, -1.0f, 1.0f};
        HX_REQUIRE(corner_clip.w > 0.0f);
        CHECK(std::fabs(corner_clip.x / corner_clip.w - side) <= tolerance);
        CHECK(std::fabs(corner_clip.y / corner_clip.w + side) <= tolerance);
    }
}

TEST_CASE("ndc_from_pixel_maps_corners_and_centres_with_the_top_row_at_minus_one") {
    const NdcPoint top_left = ndc_from_pixel(0, 0, 200, 100);
    CHECK(top_left.x == -1.0);
    CHECK(top_left.y == -1.0);
    const NdcPoint bottom_right = ndc_from_pixel(200, 100, 200, 100);
    CHECK(bottom_right.x == 1.0);
    CHECK(bottom_right.y == 1.0);
    const NdcPoint centre = ndc_from_pixel(100, 50, 200, 100);
    CHECK(centre.x == 0.0);
    CHECK(centre.y == 0.0);
    const NdcPoint corner_pixel = ndc_from_pixel(199.5, 0.5, 200, 100);
    CHECK(is_near(corner_pixel.x, 0.995, 1e-15));
    CHECK(is_near(corner_pixel.y, -0.99, 1e-15));
}

TEST_CASE("view_ray_direction_handles_extreme_finite_screen_positions") {
    const auto p = perspective_off_axis_reversed_z_infinite(-1, 1, -1, 1, 1);
    CHECK(view_ray_direction(p, {0x1p600, 0}) == Vec3d{1, 0, -0x1p-600});
    const Vec3d diagonal = view_ray_direction(p, {3 * 0x1p600, 4 * 0x1p600});
    CHECK(std::fabs(diagonal.x - 0.6) < 1e-15);
    CHECK(std::fabs(diagonal.y + 0.8) < 1e-15);
    CHECK(std::fabs(diagonal.z * 0x1p600 + 0.2) < 1e-15);
    const auto wide = perspective_off_axis_reversed_z_infinite(-1, 1, -4, 4, 1);
    CHECK(view_ray_direction(wide, {0, 0x1p1023}) == Vec3d{0, -1, -0x1p-1025});
}

TEST_CASE("view_ray_direction_stays_unit_across_the_scaling_boundary_with_minimal_diagonals") {
    auto p = perspective_off_axis_reversed_z_infinite(-1, 1, -1, 1, 1);
    p.columns[0].x = 0x1p-149f;
    p.columns[1].y = -0x1p-149f;
    for (const f64 position : {std::nextafter(0x1p362, 0.0), std::nextafter(0x1p362, 0x1p363)}) {
        const Vec3d ray = view_ray_direction(p, {position, position});
        CHECK(std::fabs(length(ray) - 1.0) < 1e-15);
        CHECK(ray.x > 0);
        CHECK(ray.y == -ray.x);
        CHECK(std::fabs(ray.z * 0x1p511 + ray.x) < 1e-15);
    }
}

TEST_CASE("view_ray_direction_of_the_top_right_pixel_looks_up_and_right_and_is_unit") {
    const Vec3d ray = view_ray_direction(matrix_row_1(), ndc_from_pixel(199.5, 0.5, 200, 100));
    // The expected ray is (1.99, 0.99, -1) normalised, up to f32 rounding of P00 and P11.
    CHECK(is_near(ray.x, 0.8164931527955598, 1e-12));
    CHECK(is_near(ray.y, 0.4061950860641227, 1e-12));
    CHECK(is_near(ray.z, -0.4102980422757665, 1e-12));
    CHECK(is_near(length(ray), 1.0, 1e-15));
}

TEST_CASE("view_ray_direction_of_the_centre_pixel_is_exactly_forward") {
    const Mat4x4 m = perspective_reversed_z_infinite(pi_f32 / 2, 256.0f / 144.0f, 0.1f);
    const Vec3d centre = view_ray_direction(m, ndc_from_pixel(128, 72, 256, 144));
    CHECK(centre.x == 0.0);
    CHECK(centre.y == 0.0);
    CHECK(centre.z == -1.0);
    const Vec3d off = view_ray_direction(m, ndc_from_pixel(127.5, 71.5, 256, 144));
    CHECK(is_near(off.x, -0.006944109570671696, 1e-12));
    CHECK(is_near(off.y, 0.006944109984572881, 1e-12));
    CHECK(is_near(off.z, -0.9999517781767243, 1e-12));
}

TEST_CASE("pixel_from_view_projects_points_and_refuses_the_camera_plane_and_behind") {
    const Mat4x4 m = matrix_row_1();
    const std::optional<PixelPoint> projected = pixel_from_view(m, Vec3d{1, 1, -2}, 200, 100);
    HX_REQUIRE(projected.has_value());
    CHECK(is_near(projected->x_px, 124.99999850988388, 1e-9));
    CHECK(is_near(projected->y_px, 25.00000149011612, 1e-9));

    const Vec3d r5 = view_ray_direction(m, ndc_from_pixel(199.5, 0.5, 200, 100));
    const std::optional<PixelPoint> corner = pixel_from_view(m, r5 * 5.0, 200, 100);
    HX_REQUIRE(corner.has_value());
    CHECK(is_near(corner->x_px, 199.5, 1e-6));
    CHECK(is_near(corner->y_px, 0.5, 1e-6));

    CHECK_FALSE(pixel_from_view(m, Vec3d{0, 0, 0}, 200, 100).has_value());
    CHECK_FALSE(pixel_from_view(m, Vec3d{0, 0, 1}, 200, 100).has_value());
}

TEST_CASE("pixel_from_view_inverts_view_ray_direction_at_pixel_centres_within_1e_minus_6") {
    const Mat4x4 m = matrix_row_1();
    const u32 columns[3] = {0, 37, 199};
    const u32 rows[3] = {0, 50, 99};
    for (const u32 i : columns) {
        for (const u32 j : rows) {
            const f64 x_px = i + 0.5;
            const f64 y_px = j + 0.5;
            const Vec3d ray = view_ray_direction(m, ndc_from_pixel(x_px, y_px, 200, 100));
            const std::optional<PixelPoint> back = pixel_from_view(m, ray * 3.0, 200, 100);
            CAPTURE(i);
            CAPTURE(j);
            HX_REQUIRE(back.has_value());
            CHECK(is_near(back->x_px, x_px, 1e-6));
            CHECK(is_near(back->y_px, y_px, 1e-6));
        }
    }
}

TEST_CASE("metres_per_pixel_is_twice_depth_times_tan_half_fov_over_height") {
    const f64 at_10_m = metres_per_pixel(10.0, fov_default_rad, 1412);
    CHECK(is_near_relative(at_10_m, 0.008177766127718278, 1e-15));
    CHECK(is_near_relative(metres_per_pixel(1.0, fov_default_rad, 1412), 0.0008177766127718277,
                           1e-15));
    CHECK(
        is_near_relative(metres_per_pixel(1000.0, fov_default_rad, 1412), 100.0 * at_10_m, 1e-15));
}

TEST_CASE("is_reversed_z_infinite_accepts_the_projection_and_rejects_each_broken_element") {
    CHECK(is_reversed_z_infinite(matrix_row_1()));
    CHECK(is_reversed_z_infinite(
        perspective_reversed_z_infinite(fov_default_rad, 16.0f / 9.0f, 0.1f)));
    CHECK(
        is_reversed_z_infinite(perspective_reversed_z_infinite(pi_f32 / 2, 256.0f / 144.0f, 0.1f)));
    CHECK(is_reversed_z_infinite(
        perspective_reversed_z_infinite(fov_default_rad, 2560.0f / 1412.0f, 0.1f)));
    CHECK_FALSE(is_reversed_z_infinite(mat4x4_identity));
    CHECK_FALSE(is_reversed_z_infinite(with_element(matrix_row_1(), 3, 2, -0.5f)));
    CHECK_FALSE(is_reversed_z_infinite(with_element(matrix_row_1(), 2, 2, 0.1f)));
    CHECK_FALSE(is_reversed_z_infinite(with_element(matrix_row_1(), 3, 3, 1.0f)));
    CHECK_FALSE(is_reversed_z_infinite(with_element(matrix_row_1(), 0, 0, -0.4999999701976776f)));
    CHECK_FALSE(is_reversed_z_infinite(with_element(matrix_row_1(), 1, 1, 0.9999999403953552f)));
}

TEST_CASE("is_reversed_z_infinite_rejects_off_axis_terms_and_a_non_positive_near") {
    // The review's case: with P02 = 0.25 the matrix sends (1, 1, -2) to clip x of about 0, the
    // centre column at 100 px of 200, while a helper reading only P00 would put it at 125 px.
    const Mat4x4 off_axis = with_element(matrix_row_1(), 0, 2, 0.25f);
    CHECK(off_axis * Vec4{1, 1, -2, 1} == Vec4{0.4999999701976776f - 0.5f, -0.9999999403953552f,
                                               0.1f, 2});
    CHECK_FALSE(is_reversed_z_infinite(off_axis));
    CHECK_FALSE(is_reversed_z_infinite(with_element(matrix_row_1(), 1, 2, 0.25f)));
    CHECK_FALSE(is_reversed_z_infinite(with_element(matrix_row_1(), 0, 3, 1.0f)));
    CHECK_FALSE(is_reversed_z_infinite(with_element(matrix_row_1(), 3, 0, 0.5f)));
    CHECK_FALSE(is_reversed_z_infinite(with_element(matrix_row_1(), 2, 3, 0.0f)));
    CHECK_FALSE(is_reversed_z_infinite(with_element(matrix_row_1(), 2, 3, -0.1f)));
    CHECK_FALSE(is_reversed_z_infinite(with_element(matrix_row_1(), 0, 0, nan_f32)));
    CHECK_FALSE(is_reversed_z_infinite(
        with_element(matrix_row_1(), 1, 1, -std::numeric_limits<f32>::infinity())));
    CHECK(is_reversed_z_infinite(with_element(matrix_row_1(), 2, 3, 0.25f)));
    CHECK(is_reversed_z_infinite(perspective_reversed_z_infinite(fov_default_rad, 1.0f, 1e-4f)));
}

// The trap tests fork a child (hx/test/child.hpp), which exists only on POSIX; Windows builds
// skip them, as README.md states.
#if defined(HX_POSIX)
TEST_CASE("perspective_traps_on_a_fov_outside_zero_to_pi_exclusive_or_not_finite") {
    CHECK(test::child_traps([] {
        [[maybe_unused]] const Mat4x4 m = perspective_reversed_z_infinite(0.0f, 1.0f, 0.1f);
    }));
    CHECK(test::child_traps([] {
        [[maybe_unused]] const Mat4x4 m = perspective_reversed_z_infinite(pi_f32, 1.0f, 0.1f);
    }));
    CHECK(test::child_traps([] {
        [[maybe_unused]] const Mat4x4 m = perspective_reversed_z_infinite(nan_f32, 1.0f, 0.1f);
    }));
}

TEST_CASE("perspective_traps_on_a_non_positive_aspect_or_near") {
    CHECK(test::child_rejects([] {
        [[maybe_unused]] const Mat4x4 m = perspective_reversed_z_infinite(1.0f, 0.0f, 0.1f);
    }));
    CHECK(test::child_rejects([] {
        [[maybe_unused]] const Mat4x4 m = perspective_reversed_z_infinite(1.0f, -1.0f, 0.1f);
    }));
    CHECK(test::child_rejects([] {
        [[maybe_unused]] const Mat4x4 m = perspective_reversed_z_infinite(1.0f, 1.0f, 0.0f);
    }));
    CHECK(test::child_rejects([] {
        [[maybe_unused]] const Mat4x4 m = perspective_reversed_z_infinite(1.0f, 1.0f, -0.1f);
    }));
}

TEST_CASE("ndc_from_pixel_traps_on_a_zero_extent") {
    CHECK(test::child_rejects(
        [] { [[maybe_unused]] const NdcPoint p = ndc_from_pixel(1.0, 1.0, 0, 100); }));
    CHECK(test::child_rejects(
        [] { [[maybe_unused]] const NdcPoint p = ndc_from_pixel(1.0, 1.0, 100, 0); }));
}

TEST_CASE("view_ray_direction_traps_on_a_matrix_outside_the_reversed_z_form") {
    CHECK(test::child_rejects([] { sink_ray(mat4x4_identity); }));
}

TEST_CASE("pixel_from_view_traps_on_a_matrix_outside_the_reversed_z_form") {
    CHECK(test::child_rejects([] {
        [[maybe_unused]] const std::optional<PixelPoint> p =
            pixel_from_view(mat4x4_identity, Vec3d{0, 0, -1}, 200, 100);
    }));
}

TEST_CASE("metres_per_pixel_traps_on_a_non_positive_depth_or_a_zero_height") {
    CHECK(
        test::child_rejects([] { [[maybe_unused]] const f64 m = metres_per_pixel(0.0, 1.0f, 100); }));
    CHECK(test::child_rejects(
        [] { [[maybe_unused]] const f64 m = metres_per_pixel(-1.0, 1.0f, 100); }));
    CHECK(test::child_rejects([] { [[maybe_unused]] const f64 m = metres_per_pixel(1.0, 1.0f, 0); }));
}

TEST_CASE("metres_per_pixel_traps_on_a_non_finite_depth_in_every_build") {
    CHECK(test::child_rejects([] {
        [[maybe_unused]] const f64 m =
            metres_per_pixel(std::numeric_limits<f64>::infinity(), fov_default_rad, 1440);
    }));
    CHECK(test::child_rejects([] {
        [[maybe_unused]] const f64 m =
            metres_per_pixel(std::numeric_limits<f64>::quiet_NaN(), fov_default_rad, 1440);
    }));
}

TEST_CASE("pixel_from_view_traps_on_a_non_finite_view_point_in_every_build") {
    constexpr f64 nan_f64 = std::numeric_limits<f64>::quiet_NaN();
    constexpr f64 inf_f64 = std::numeric_limits<f64>::infinity();
    CHECK(test::child_rejects([] {
        const Mat4x4 p = perspective_reversed_z_infinite(fov_default_rad, 16.0f / 9.0f, 0.1f);
        [[maybe_unused]] const std::optional<PixelPoint> r =
            pixel_from_view(p, Vec3d{nan_f64, 0, -1}, 2560, 1440);
    }));
    CHECK(test::child_rejects([] {
        const Mat4x4 p = perspective_reversed_z_infinite(fov_default_rad, 16.0f / 9.0f, 0.1f);
        [[maybe_unused]] const std::optional<PixelPoint> r =
            pixel_from_view(p, Vec3d{0, inf_f64, -1}, 2560, 1440);
    }));
    CHECK(test::child_rejects([] {
        const Mat4x4 p = perspective_reversed_z_infinite(fov_default_rad, 16.0f / 9.0f, 0.1f);
        [[maybe_unused]] const std::optional<PixelPoint> r =
            pixel_from_view(p, Vec3d{0, 0, nan_f64}, 2560, 1440);
    }));
}

TEST_CASE("ndc_from_pixel_traps_on_a_non_finite_pixel_in_every_build") {
    CHECK(test::child_rejects([] {
        [[maybe_unused]] const NdcPoint p =
            ndc_from_pixel(std::numeric_limits<f64>::quiet_NaN(), 10, 2560, 1440);
    }));
    CHECK(test::child_rejects([] {
        [[maybe_unused]] const NdcPoint p =
            ndc_from_pixel(10, std::numeric_limits<f64>::infinity(), 2560, 1440);
    }));
}

#if HX_ASSERT_LEVEL >= 1
TEST_CASE("perspective_traps_when_a_tiny_fov_overflows_p11_to_infinity") {
    // The value 1e-39f is subnormal: P11 overflows to -inf while P00 stays finite.
    CHECK(test::child_rejects([] {
        [[maybe_unused]] const Mat4x4 m = perspective_reversed_z_infinite(1e-39f, 100.0f, 0.1f);
    }));
}

TEST_CASE("pixel_from_view_traps_when_the_pixel_result_overflows_from_finite_inputs") {
    // x / -z with z = -1e-310 exceeds the f64 range although every input is finite.
    CHECK(test::child_rejects([] {
        const Mat4x4 p = perspective_reversed_z_infinite(fov_default_rad, 16.0f / 9.0f, 0.1f);
        [[maybe_unused]] const std::optional<PixelPoint> r =
            pixel_from_view(p, Vec3d{1.0, 0.0, -1e-310}, 2560, 1440);
    }));
}
#endif
#endif
