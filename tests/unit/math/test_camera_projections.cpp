#include "cogitar/math/conventions.hpp"
#include "cogitar/math/geometry.hpp"
#include "cogitar/math/mat4x4d.hpp"
#include "cogitar/math/projection.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <cmath>

using namespace hx;
using namespace hx::math;

namespace {

constexpr f32 right_angle_rad = pi_f32 / 2.0f;
// Allow rounding of the input f32 angle, projection coefficients and homogeneous division.
constexpr f64 projection_tolerance = 1e-6;

void check_columns(const Mat4x4& actual, const Mat4x4& expected) {
    for (u32 column = 0; column < 4; ++column) {
        CHECK(actual.columns[column] == expected.columns[column]);
    }
}

void check_ray(const Vec3d& ray, const Vec3d& expected) {
    CHECK(length(ray - expected) < projection_tolerance);
}

f64 max_relative_element_delta(const Mat4x4& actual, const Mat4x4d& expected) {
    f64 max_rel = 0.0;
    for (u32 column = 0; column < 4; ++column) {
        for (u32 row = 0; row < 4; ++row) {
            const f64 reference = element(expected, row, column);
            const f64 delta = std::fabs(static_cast<f64>(element(actual, row, column)) - reference);
            const f64 scale = std::max({std::fabs(reference), 1.0});
            max_rel = std::max(max_rel, delta / scale);
        }
    }
    return max_rel;
}

}

TEST_CASE("finite perspective has reciprocal depth and the requested field of view") {
    const Mat4x4 p = perspective_reversed_z(right_angle_rad, 2, 2, 10);
    // Near half-extents are (4, 2). At z=-2 and -10, clip z must be 2 and 0.
    CHECK(std::fabs(static_cast<f64>(p.columns[0].x) - 0.5) < projection_tolerance);
    CHECK(std::fabs(static_cast<f64>(p.columns[1].y) + 1.0) < projection_tolerance);
    CHECK(p.columns[2] == Vec4{0, 0, 0.25f, -1});
    CHECK(p.columns[3] == Vec4{0, 0, 2.5f, 0});
    CHECK((p * Vec4{0, 0, -2, 1}) == Vec4{0, 0, 2, 2});
    CHECK((p * Vec4{0, 0, -4, 1}) == Vec4{0, 0, 1.5f, 4});
    CHECK((p * Vec4{0, 0, -10, 1}) == Vec4{0, 0, 0, 10});
}

TEST_CASE("orthographic size is depth independent and depth falls linearly") {
    const Mat4x4 p = orthographic_reversed_z(8, 4, 2, 10);
    check_columns(p, {{{0.25f, 0, 0, 0}, {0, -0.5f, 0, 0}, {0, 0, 0.125f, 0}, {0, 0, 1.25f, 1}}});
    CHECK((p * Vec4{4, 2, -2, 1}) == Vec4{1, -1, 1, 1});
    CHECK((p * Vec4{4, 2, -6, 1}) == Vec4{1, -1, 0.5f, 1});
    CHECK((p * Vec4{4, 2, -10, 1}) == Vec4{1, -1, 0, 1});
    CHECK(view_ray_direction(p, {-1, 1}) == Vec3d{0, 0, -1});
    CHECK(view_ray_direction(p, {1, -1}) == Vec3d{0, 0, -1});
    CHECK((view_from_clip(p) * Vec4{1, -1, 1, 1}) == Vec4{4, 2, -2, 1});
}

TEST_CASE("off-axis bounds fix the near corners and optical centre for either depth range") {
    const Mat4x4 finite = perspective_off_axis_reversed_z(-1, 3, -2, 6, 2, 10);
    const Mat4x4 infinite = perspective_off_axis_reversed_z_infinite(-1, 3, -2, 6, 2);
    check_columns(finite,
                  {{{1, 0, 0, 0}, {0, -0.5f, 0, 0}, {0.5f, -0.5f, 0.25f, -1}, {0, 0, 2.5f, 0}}});
    check_columns(infinite, {{{1, 0, 0, 0}, {0, -0.5f, 0, 0}, {0.5f, -0.5f, 0, -1}, {0, 0, 2, 0}}});
    for (const Mat4x4& p : {finite, infinite}) {
        CHECK((p * Vec4{-1, -2, -2, 1}) == Vec4{-2, 2, 2, 2});
        CHECK((p * Vec4{3, 6, -2, 1}) == Vec4{2, -2, 2, 2});
        CHECK((p * Vec4{1, 2, -2, 1}) == Vec4{0, 0, 2, 2});
        CHECK_FALSE(is_reversed_z_infinite(p));
    }
    CHECK((finite * Vec4{5, 10, -10, 1}) == Vec4{0, 0, 0, 10});
    CHECK((infinite * Vec4{1, 2, -2, 0}) == Vec4{0, 0, 0, 2});
    CHECK((view_from_clip(infinite) * Vec4{0, 0, 0, 1}) == Vec4{0.5f, 1, -1, 0});
}

TEST_CASE("Metal flips the whole projection Y row without moving top-left pixels") {
    for (const ClipConvention convention : {ClipConvention::vulkan, ClipConvention::metal}) {
        const f32 top = convention == ClipConvention::metal ? 1.0f : -1.0f;
        const Mat4x4 p = perspective_off_axis_reversed_z(-1, 3, -2, 6, 2, 10, convention);
        CHECK((p * Vec4{-1, 6, -2, 1}) == Vec4{-2, top * 2, 2, 2});
        CHECK(ndc_from_pixel(0, 0, 400, 200, convention).y == top);
        const auto pixel = pixel_from_view(p, {-1, 6, -2}, 400, 200, convention);
        HX_REQUIRE(pixel.has_value());
        CHECK(pixel->x_px == 0.0);
        CHECK(pixel->y_px == 0.0);
    }
}

TEST_CASE("camera projection inverses and rays undo homogeneous projection") {
    constexpr Vec4 point{2, 3, -6, 1};
    const f64 inverse_length = 1.0 / 7.0;
    const Vec3d direction{2 * inverse_length, 3 * inverse_length, -6 * inverse_length};
    for (const ClipConvention convention : {ClipConvention::vulkan, ClipConvention::metal}) {
        const Mat4x4 projections[] = {
            perspective_reversed_z_infinite(right_angle_rad, 2, 2, convention),
            perspective_reversed_z(right_angle_rad, 2, 2, 10, convention),
            perspective_off_axis_reversed_z(-1, 3, -2, 6, 2, 10, convention),
            perspective_off_axis_reversed_z_infinite(-1, 3, -2, 6, 2, convention),
            orthographic_reversed_z(8, 4, 2, 10, convention)};
        for (const Mat4x4& p : projections) {
            const Vec4 clip = p * point;
            const Vec4 ndc = clip / clip.w;
            const Vec4 restored = view_from_clip(p) * ndc;
            const Vec4 view = restored / restored.w;
            CHECK(length(to_f64(view) - to_f64(point)) < 4 * projection_tolerance);
            const NdcPoint ndc_xy{static_cast<f64>(ndc.x), static_cast<f64>(ndc.y)};
            check_ray(view_ray_direction(p, ndc_xy), clip.w == 1.0f ? Vec3d{0, 0, -1} : direction);
        }
    }
}

TEST_CASE("view_from_clip carries literal orthographic inverse coefficients") {
    const Mat4x4 inv = view_from_clip(orthographic_reversed_z(8, 4, 2, 10));
    check_columns(inv, {{{4, 0, 0, 0}, {0, -2, 0, 0}, {0, 0, 8, 0}, {0, 0, -10, 1}}});
}

TEST_CASE("view_from_clip inverts random camera projections within relative tolerance") {
    constexpr f64 relative_tolerance = 5e-5;
    hx::test::MathRandom random(0xc4ea91u);
    const Mat4x4 projections[] = {
        perspective_reversed_z(right_angle_rad, 1.5f, 2, 20),
        perspective_off_axis_reversed_z(-2, 4, -1, 5, 3, 50),
        orthographic_reversed_z(12, 6, 1, 40)};
    for (const Mat4x4& p : projections) {
        const Mat4x4 inv = view_from_clip(p);
        const Mat4x4d reference = inverse(to_f64(p));
        CHECK(max_relative_element_delta(inv, reference) < relative_tolerance);
        for (u32 sample = 0; sample < 512; ++sample) {
            const f32 x = random.next_f32_unit() * 6.0f - 3.0f;
            const f32 y = random.next_f32_unit() * 6.0f - 3.0f;
            const f32 z = -(random.next_f32_unit() * 10.0f + 1.0f);
            const Vec4 view{x, y, z, 1};
            const Vec4 clip = p * view;
            const Vec4 ndc = clip / clip.w;
            const Vec4 restored = inv * ndc;
            const Vec4 roundtrip = restored / restored.w;
            const Vec4d delta = to_f64(roundtrip) - to_f64(view);
            const f64 scale = std::max({std::fabs(static_cast<f64>(view.x)),
                                        std::fabs(static_cast<f64>(view.y)),
                                        std::fabs(static_cast<f64>(view.z)), 1.0});
            CHECK(length(delta) / scale < relative_tolerance);
        }
    }
}

TEST_CASE("jitter translates pixels equally at every depth without changing clip depth") {
    for (const ClipConvention convention : {ClipConvention::vulkan, ClipConvention::metal}) {
        const Mat4x4 projections[] = {
            perspective_off_axis_reversed_z(-1, 3, -2, 6, 2, 10, convention),
            orthographic_reversed_z(8, 4, 2, 10, convention)};
        for (const Mat4x4& p : projections) {
            // One NDC unit is 128 px horizontally and 64 px vertically.
            const Mat4x4 jittered = jitter_projection(p, {1.0 / 512, -1.0 / 128});
            check_columns(jitter_projection(p, {}), p);
            for (const f32 z_m : {-2.0f, -8.0f}) {
                const Vec4 before_clip = p * Vec4{1, 2, z_m, 1};
                const Vec4 after_clip = jittered * Vec4{1, 2, z_m, 1};
                CHECK(after_clip.z == before_clip.z);
                CHECK(after_clip.w == before_clip.w);
                CHECK((view_from_clip(jittered) * after_clip) == Vec4{1, 2, z_m, 1});
                const Vec3d point_m{1, 2, static_cast<f64>(z_m)};
                const auto before = pixel_from_view(p, point_m, 256, 128, convention);
                const auto after = pixel_from_view(jittered, point_m, 256, 128, convention);
                HX_REQUIRE(before.has_value());
                HX_REQUIRE(after.has_value());
                CHECK(after->x_px - before->x_px == 0.25);
                CHECK(after->y_px - before->y_px ==
                      (convention == ClipConvention::metal ? 0.5 : -0.5));
            }
        }
    }
}

TEST_CASE("Halton reverses binary and ternary digits after the radix point") {
    constexpr NdcPoint expected[]{
        {0, 0}, {0.5, 1.0 / 3}, {0.25, 2.0 / 3}, {0.75, 1.0 / 9}, {0.125, 4.0 / 9}};
    for (u32 i = 0; i < 5; ++i) {
        const NdcPoint sample = halton_2_3(i);
        CHECK(sample.x == expected[i].x);
        CHECK(std::fabs(sample.y - expected[i].y) < 1e-15);
    }
}

TEST_CASE("look-at places the eye at zero with right-handed axes and negative-Z forward") {
    const Mat4x4 view = look_at({1, 2, 3}, {5, 2, 3}, {1, 2, 0});
    CHECK((view * Vec4{1, 2, 3, 1}) == Vec4{0, 0, 0, 1});
    CHECK((view * Vec4{5, 2, 3, 1}) == Vec4{0, 0, -4, 1});
    CHECK((view * Vec4{1, 3, 4, 1}) == Vec4{1, 1, 0, 1});
}

TEST_CASE("look-at accepts an up vector just above the parallel-up sine cutoff") {
    // eye-target axis is +Z; for up = (0, sin a, cos a) the sine to that axis is sin a.
    constexpr f32 sine_to_view_axis = 2e-6f;
    const Vec3 up{0, sine_to_view_axis, std::sqrt(1.0f - sine_to_view_axis * sine_to_view_axis)};
    const Mat4x4 view = look_at({}, {0, 0, -4}, up);
    CHECK((view * Vec4{0, 0, 0, 1}) == Vec4{0, 0, 0, 1});
    CHECK((view * Vec4{0, 0, -4, 1}) == Vec4{0, 0, -4, 1});
    for (const Vec3& axis : {truncate(view.columns[0]), truncate(view.columns[1]),
                           truncate(view.columns[2])}) {
        CHECK(std::fabs(length(axis) - 1.0f) < static_cast<f32>(projection_tolerance));
    }
}

TEST_CASE("relative look-at preserves a target offset below world-space f32 precision") {
    constexpr WorldPosition origin{0x1p40, 0x1p40, 0x1p40};
    const Mat4x4 view =
        look_at_relative(origin + Vec3{1, 2, 3}, origin + Vec3{1, 2, 2}, {0, 1, 0}, origin);
    CHECK((view * Vec4{1, 2, 3, 1}) == Vec4{0, 0, 0, 1});
    CHECK((view * Vec4{1, 2, 2, 1}) == Vec4{0, 0, -1, 1});
}

TEST_CASE("frusta from new projections preserve sides and distinguish finite and infinite far") {
    for (const ClipConvention convention : {ClipConvention::vulkan, ClipConvention::metal}) {
        const Mat4x4 projections[] = {
            perspective_reversed_z(right_angle_rad, 2, 2, 10, convention),
            orthographic_reversed_z(8, 4, 2, 10, convention),
            perspective_off_axis_reversed_z(-1, 3, -2, 6, 2, 10, convention),
            perspective_off_axis_reversed_z_infinite(-1, 3, -2, 6, 2, convention)};
        for (u32 i = 0; i < 4; ++i) {
            const auto frustum = Frustum::from_view_projection(projections[i], convention);
            HX_REQUIRE(frustum.has_value());
            CHECK(contains(*frustum, {0, 0, -4}));
            CHECK_FALSE(contains(*frustum, {0, 0, -1}));
            CHECK_FALSE(contains(*frustum, {20, 0, -4}));
            CHECK(contains(*frustum, {0, 0, -20}) == (i == 3));
            CHECK(frustum->planes()[2].normal.y > 0.0f);
            CHECK(frustum->planes()[3].normal.y < 0.0f);
            // At depth 4 the asymmetric horizontal interval is [-2, 6], not [-4, 4].
            if (i >= 2) {
                CHECK(contains(*frustum, {5, 0, -4}));
                CHECK_FALSE(contains(*frustum, {-3, 0, -4}));
            }
        }
    }
}

#if defined(HX_POSIX)
TEST_CASE("camera constructors trap instead of producing degenerate projections or views") {
    CHECK(test::child_rejects([] { (void)perspective_reversed_z(0, 1, 2, 10); }));
    CHECK(test::child_rejects([] { (void)perspective_reversed_z(pi_f32, 1, 2, 10); }));
    CHECK(test::child_rejects([] { (void)perspective_reversed_z(1, 1, 2, 2); }));
    CHECK(test::child_rejects([] { (void)perspective_off_axis_reversed_z(-1, 3, -2, 6, 2, 1); }));
    CHECK(test::child_rejects(
        [] { (void)perspective_off_axis_reversed_z_infinite(1, 1, -2, 6, 2); }));
    CHECK(test::child_rejects([] { (void)orthographic_reversed_z(8, -4, 2, 10); }));
    CHECK(test::child_rejects([] { (void)orthographic_reversed_z(0, 4, 2, 10); }));
    CHECK(test::child_rejects([] { (void)orthographic_reversed_z(8, 4, 10, 2); }));
    CHECK(test::child_rejects([] { (void)look_at({}, {1, 2, 3}, {2, 4, 6}); }));
    CHECK(test::child_rejects([] { (void)look_at({}, {1, 2, 3}, {}); }));
    CHECK(test::child_rejects([] { (void)look_at({}, {}, {0, 1, 0}); }));
    CHECK(test::child_rejects([] { (void)view_from_clip(mat4x4_identity); }));
    CHECK(test::child_rejects([] {
        constexpr WorldPosition origin{3, 4, 5};
        (void)look_at_relative(origin, origin, {0, 1, 0}, origin);
    }));
    CHECK(test::child_rejects([] {
        constexpr WorldPosition origin{0, 0, 0};
        (void)look_at_relative(origin, origin + Vec3{0, 0, 1}, {0, 0, 1}, origin);
    }));
    CHECK(test::child_rejects([] {
        constexpr f32 sine_to_view_axis = 5e-7f;
        const Vec3 up{0, sine_to_view_axis,
                      std::sqrt(1.0f - sine_to_view_axis * sine_to_view_axis)};
        (void)look_at({}, {0, 0, -4}, up);
    }));
}
#endif
