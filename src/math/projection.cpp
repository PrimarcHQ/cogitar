#include "cogitar/math/projection.hpp"

#include "cogitar/base/assert.hpp"
#include "cogitar/math/conventions.hpp"
#include "cogitar/math/transcendental.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace hx::math {

namespace {

constexpr f64 unit_length_tolerance = 1e-12;

enum class ProjectionForm : u8 { unsupported, perspective, orthographic };

ProjectionForm projection_form(const Mat4x4& p) noexcept {
    const Vec4 x = p.columns[0];
    const Vec4 y = p.columns[1];
    const Vec4 z = p.columns[2];
    const Vec4 w = p.columns[3];
    if (!std::isfinite(x.x) || x.x <= 0.0f || x != Vec4{x.x, 0, 0, 0}) {
        return ProjectionForm::unsupported;
    }
    if (!std::isfinite(y.y) || y.y == 0.0f || y != Vec4{0, y.y, 0, 0}) {
        return ProjectionForm::unsupported;
    }
    if (!is_finite(z) || !is_finite(w)) return ProjectionForm::unsupported;
    if (z.w == -1.0f && z.z >= 0.0f && w.z > 0.0f && w == Vec4{0, 0, w.z, 0}) {
        return ProjectionForm::perspective;
    }
    if (w.w == 1.0f && z.z > 0.0f && w.z >= 1.0f && z == Vec4{0, 0, z.z, 0}) {
        return ProjectionForm::orthographic;
    }
    return ProjectionForm::unsupported;
}

f64 projection_y_sign(ClipConvention convention) noexcept {
    HX_CHECK(convention == ClipConvention::vulkan || convention == ClipConvention::metal);
    return convention == ClipConvention::vulkan ? -1.0 : 1.0;
}

void assert_clip_y_matches_p11(f32 p11, ClipConvention convention) noexcept {
    const f64 expected = projection_y_sign(convention);
    HX_ASSERT((expected < 0.0 && p11 < 0.0f) || (expected > 0.0 && p11 > 0.0f));
}

f32 matrix_coefficient(f64 value) noexcept {
    constexpr f64 limit = static_cast<f64>(std::numeric_limits<f32>::max());
    HX_CHECK(std::fabs(value) <= limit);
    return static_cast<f32>(value);
}

void check_perspective_near(f32 near_m) noexcept {
    HX_CHECK(std::isfinite(near_m));
    HX_CHECK(near_m > 0.0f);
}

f64 depth_span_m(f32 near_m, f32 far_m) noexcept {
    HX_CHECK(std::isfinite(far_m));
    HX_CHECK(far_m > near_m);
    return static_cast<f64>(far_m) - static_cast<f64>(near_m);
}

Mat4x4 perspective_matrix(f64 scale_x, f64 scale_y, NdcPoint shift, f32 near_m) noexcept {
    const f32 x = matrix_coefficient(scale_x);
    const f32 y = matrix_coefficient(scale_y);
    HX_CHECK(x > 0.0f);
    HX_CHECK(y != 0.0f);
    return {{{x, 0, 0, 0},
             {0, y, 0, 0},
             {matrix_coefficient(shift.x), matrix_coefficient(shift.y), 0, -1},
             {0, 0, near_m, 0}}};
}

Mat4x4 with_finite_far(Mat4x4 p, f32 near_m, f32 far_m) noexcept {
    // z_c = a*z + b equals near_m at z=-near_m; at z=-far_m rounding the coefficients to f32
    // leaves a residual scale of about (6e-8)·near/far, which may be zero or either sign.
    const f64 a = static_cast<f64>(near_m) / depth_span_m(near_m, far_m);
    p.columns[2].z = matrix_coefficient(a);
    p.columns[3].z = matrix_coefficient(a * static_cast<f64>(far_m));
    HX_CHECK(p.columns[2].z > 0.0f);
    HX_ASSERT(p.columns[3].z > 0.0f);
    return p;
}

Mat4x4 look_at_frame(const Vec3d& eye_m, const Vec3d& backwards_m, Vec3 up) noexcept {
    HX_CHECK(is_finite(up));
    const f64 backwards_length_m = length(backwards_m);
    HX_CHECK(std::isfinite(backwards_length_m));
    HX_CHECK_MSG(backwards_length_m > 0.0, "Look-at requires distinct eye and target positions.");
    const Vec3d up_wide = widen(up);
    const Vec3d sideways_m = cross(up_wide, backwards_m);
    const f64 sideways_length_m = length(sideways_m);
    HX_CHECK(std::isfinite(sideways_length_m));
    // Parallel up blows up after normalize; coarser than f32 can distinguish as noise.
    constexpr f64 up_sine_min = 1e-6;
    HX_CHECK_MSG(sideways_length_m > up_sine_min * length(up_wide) * backwards_length_m,
                 "Look-at requires a non-zero up vector not parallel to the view axis.");
    const Vec3d back = backwards_m / backwards_length_m;
    const Vec3d view_up = normalize(cross(back, sideways_m / sideways_length_m));
    const Vec3d right = cross(view_up, back);
    HX_ASSERT(std::fabs(length_squared(right) - 1.0) <= unit_length_tolerance);
    const Vec3 x = to_f32(right);
    const Vec3 y = to_f32(view_up);
    const Vec3 z = to_f32(back);
    return {{{x.x, y.x, z.x, 0},
             {x.y, y.y, z.y, 0},
             {x.z, y.z, z.z, 0},
             {matrix_coefficient(-dot(right, eye_m)), matrix_coefficient(-dot(view_up, eye_m)),
              matrix_coefficient(-dot(back, eye_m)), 1}}};
}

f64 radical_inverse(u32 index, u32 base) noexcept {
    f64 fraction = 1.0;
    f64 sample = 0.0;
    constexpr u32 digit_count_max = std::numeric_limits<u32>::digits;
    for (u32 digit = 0; digit < digit_count_max && index != 0; ++digit) {
        fraction /= static_cast<f64>(base);
        sample += fraction * static_cast<f64>(index % base);
        index /= base;
    }
    HX_ASSERT(index == 0);
    HX_ASSERT(0.0 <= sample && sample < 1.0);
    return sample;
}

}

Mat4x4 perspective_reversed_z_infinite(f32 vertical_fov_rad, f32 aspect, f32 near_m,
                                       ClipConvention convention) noexcept {
    HX_CHECK(0.0f < vertical_fov_rad && vertical_fov_rad < pi_f32);
    HX_CHECK(std::isfinite(aspect));
    HX_CHECK(aspect > 0.0f);
    check_perspective_near(near_m);
    const f64 focal = 1.0 / tan(static_cast<f64>(vertical_fov_rad) * 0.5);
    return perspective_matrix(focal / static_cast<f64>(aspect),
                              projection_y_sign(convention) * focal, {}, near_m);
}

Mat4x4 perspective_reversed_z(f32 vertical_fov_rad, f32 aspect, f32 near_m, f32 far_m,
                              ClipConvention convention) noexcept {
    return with_finite_far(
        perspective_reversed_z_infinite(vertical_fov_rad, aspect, near_m, convention), near_m,
        far_m);
}

Mat4x4 perspective_off_axis_reversed_z_infinite(f32 left_m, f32 right_m, f32 bottom_m, f32 top_m,
                                                f32 near_m, ClipConvention convention) noexcept {
    HX_CHECK(std::isfinite(left_m) && std::isfinite(right_m));
    HX_CHECK(std::isfinite(bottom_m) && std::isfinite(top_m));
    HX_CHECK(left_m < right_m);
    HX_CHECK(bottom_m < top_m);
    check_perspective_near(near_m);
    const f64 left = static_cast<f64>(left_m);
    const f64 right = static_cast<f64>(right_m);
    const f64 bottom = static_cast<f64>(bottom_m);
    const f64 top = static_cast<f64>(top_m);
    const f64 width_m = right - left;
    const f64 height_m = top - bottom;
    const f64 diameter_m = 2.0 * static_cast<f64>(near_m);
    const f64 y_sign = projection_y_sign(convention);
    return perspective_matrix(diameter_m / width_m, y_sign * diameter_m / height_m,
                              {(right + left) / width_m, y_sign * (top + bottom) / height_m},
                              near_m);
}

Mat4x4 perspective_off_axis_reversed_z(f32 left_m, f32 right_m, f32 bottom_m, f32 top_m, f32 near_m,
                                       f32 far_m, ClipConvention convention) noexcept {
    return with_finite_far(perspective_off_axis_reversed_z_infinite(left_m, right_m, bottom_m,
                                                                    top_m, near_m, convention),
                           near_m, far_m);
}

Mat4x4 orthographic_reversed_z(f32 width_m, f32 height_m, f32 near_m, f32 far_m,
                               ClipConvention convention) noexcept {
    HX_CHECK(std::isfinite(width_m) && width_m > 0.0f);
    HX_CHECK(std::isfinite(height_m) && height_m > 0.0f);
    HX_CHECK(std::isfinite(near_m) && near_m >= 0.0f);
    const f64 span_m = depth_span_m(near_m, far_m);
    const f32 slope = matrix_coefficient(1.0 / span_m);
    HX_CHECK(slope > 0.0f);
    return {
        {{matrix_coefficient(2.0 / static_cast<f64>(width_m)), 0, 0, 0},
         {0, matrix_coefficient(projection_y_sign(convention) * 2.0 / static_cast<f64>(height_m)),
          0, 0},
         {0, 0, slope, 0},
         {0, 0, matrix_coefficient(static_cast<f64>(far_m) / span_m), 1}}};
}

Mat4x4 look_at(Vec3 eye_m, Vec3 target_m, Vec3 up) noexcept {
    HX_CHECK(is_finite(eye_m));
    HX_CHECK(is_finite(target_m));
    return look_at_frame(widen(eye_m), widen(eye_m) - widen(target_m), up);
}

Mat4x4 look_at_relative(const WorldPosition& eye, const WorldPosition& target, Vec3 up,
                        const WorldPosition& origin) noexcept {
    HX_CHECK(is_finite(eye) && is_finite(target) && is_finite(origin));
    // Subtract the world-space positions before narrowing the translation, so a nearby target
    // still defines a direction even if both points would round to the same relative Vec3.
    return look_at_frame(widen(to_relative(eye, origin)), eye - target, up);
}

Mat4x4 view_from_clip(const Mat4x4& p) noexcept {
    const ProjectionForm form = projection_form(p);
    HX_CHECK_MSG(form != ProjectionForm::unsupported, "Expected a reversed-Z camera projection.");
    const f64 sx = static_cast<f64>(p.columns[0].x);
    const f64 sy = static_cast<f64>(p.columns[1].y);
    const f64 a = static_cast<f64>(p.columns[2].z);
    const f64 b = static_cast<f64>(p.columns[3].z);
    const f32 ix = matrix_coefficient(1.0 / sx);
    const f32 iy = matrix_coefficient(1.0 / sy);
    // Solve the sparse equations directly: no cofactors or determinant, hence fewer operations
    // and no determinant overflow/underflow when the inverse coefficients fit in f32.
    if (form == ProjectionForm::perspective) {
        // w_c fixes view z, after which z_c fixes view w.
        return {{{ix, 0, 0, 0},
                 {0, iy, 0, 0},
                 {0, 0, 0, matrix_coefficient(1.0 / b)},
                 {matrix_coefficient(static_cast<f64>(p.columns[2].x) / sx),
                  matrix_coefficient(static_cast<f64>(p.columns[2].y) / sy), -1,
                  matrix_coefficient(a / b)}}};
    }
    return {{{ix, 0, 0, 0},
             {0, iy, 0, 0},
             {0, 0, matrix_coefficient(1.0 / a), 0},
             {matrix_coefficient(-static_cast<f64>(p.columns[3].x) / sx),
              matrix_coefficient(-static_cast<f64>(p.columns[3].y) / sy),
              matrix_coefficient(-b / a), 1}}};
}

Mat4x4 jitter_projection(const Mat4x4& clip_from_view, NdcPoint offset) noexcept {
    const ProjectionForm form = projection_form(clip_from_view);
    HX_CHECK_MSG(form != ProjectionForm::unsupported, "Expected a reversed-Z camera projection.");
    HX_CHECK(std::isfinite(offset.x));
    HX_CHECK(std::isfinite(offset.y));
    Mat4x4 p = clip_from_view;
    // Adding offset * w_c to clip x/y makes the displacement constant after division.
    Vec4& column = p.columns[form == ProjectionForm::perspective ? 2 : 3];
    if (offset.x != 0.0) {
        column.x =
            matrix_coefficient(static_cast<f64>(column.x) + offset.x * static_cast<f64>(column.w));
    }
    if (offset.y != 0.0) {
        column.y =
            matrix_coefficient(static_cast<f64>(column.y) + offset.y * static_cast<f64>(column.w));
    }
    return p;
}

NdcPoint halton_2_3(u32 index) noexcept {
    return {radical_inverse(index, 2), radical_inverse(index, 3)};
}

NdcPoint ndc_from_pixel(f64 x_px, f64 y_px, u32 width_px, u32 height_px,
                        ClipConvention convention) noexcept {
    HX_CHECK(width_px > 0);
    HX_CHECK(height_px > 0);
    HX_CHECK(std::isfinite(x_px));
    HX_CHECK(std::isfinite(y_px));
    const NdcPoint ndc{2.0 * x_px / static_cast<f64>(width_px) - 1.0,
                       -projection_y_sign(convention) *
                           (2.0 * y_px / static_cast<f64>(height_px) - 1.0)};
    HX_ASSERT(std::isfinite(ndc.x));
    HX_ASSERT(std::isfinite(ndc.y));
    return ndc;
}

Vec3d view_ray_direction(const Mat4x4& clip_from_view, NdcPoint ndc) noexcept {
    const ProjectionForm form = projection_form(clip_from_view);
    HX_CHECK_MSG(form != ProjectionForm::unsupported, "Expected a reversed-Z camera projection.");
    HX_CHECK(std::isfinite(ndc.x));
    HX_CHECK(std::isfinite(ndc.y));
    if (form == ProjectionForm::orthographic) return {0, 0, -1};
    // For directions w_c can be one and view z is then -1; the depth row is irrelevant.
    const Vec4 shift = clip_from_view.columns[2];
    const f64 x = shift.x == 0.0f ? ndc.x : ndc.x + static_cast<f64>(shift.x);
    const f64 y = shift.y == 0.0f ? ndc.y : ndc.y + static_cast<f64>(shift.y);
    // A nonzero f32 diagonal can amplify by 2^149. Leave room to square both
    // components, scaling before division so even the quotients stay finite.
    const f64 largest = std::max(std::fabs(x), std::fabs(y));
    Vec3d unnormalised{x, y, -1.0};
    if (largest > 0x1p362) unnormalised = unnormalised / largest;
    unnormalised.x /= static_cast<f64>(clip_from_view.columns[0].x);
    unnormalised.y /= static_cast<f64>(clip_from_view.columns[1].y);
    const f64 unnormalised_length = length(unnormalised);
    HX_ASSERT(unnormalised_length > 0.0);
    const Vec3d ray = unnormalised * (1.0 / unnormalised_length);
    HX_ASSERT(std::fabs(length(ray) - 1.0) <= unit_length_tolerance);
    HX_ASSERT(ray.z < 0.0 || (largest > 0x1p362 && ray.z == 0.0));
    return ray;
}

std::optional<PixelPoint> pixel_from_view(const Mat4x4& clip_from_view, const Vec3d& view_point_m,
                                          u32 width_px, u32 height_px,
                                          ClipConvention convention) noexcept {
    const ProjectionForm form = projection_form(clip_from_view);
    HX_CHECK_MSG(form != ProjectionForm::unsupported, "Expected a reversed-Z camera projection.");
    assert_clip_y_matches_p11(clip_from_view.columns[1].y, convention);
    const f64 y_sign = projection_y_sign(convention);
    HX_CHECK(width_px > 0);
    HX_CHECK(height_px > 0);
    HX_CHECK(is_finite(view_point_m));
    if (view_point_m.z >= 0.0) return std::nullopt;

    f64 x_ndc = static_cast<f64>(clip_from_view.columns[0].x) * view_point_m.x;
    f64 y_ndc = static_cast<f64>(clip_from_view.columns[1].y) * view_point_m.y;
    if (form == ProjectionForm::perspective) {
        // Cancel the z-dependent shift's divide analytically, retaining the legacy operation
        // order (including signed zero) when the projection has no shift.
        const f64 depth_m = -view_point_m.z;
        x_ndc /= depth_m;
        y_ndc /= depth_m;
        if (clip_from_view.columns[2].x != 0.0f) {
            x_ndc -= static_cast<f64>(clip_from_view.columns[2].x);
        }
        if (clip_from_view.columns[2].y != 0.0f) {
            y_ndc -= static_cast<f64>(clip_from_view.columns[2].y);
        }
    } else {
        x_ndc += static_cast<f64>(clip_from_view.columns[3].x);
        y_ndc += static_cast<f64>(clip_from_view.columns[3].y);
    }
    const PixelPoint pixel{(x_ndc + 1.0) * 0.5 * static_cast<f64>(width_px),
                           (-y_sign * y_ndc + 1.0) * 0.5 * static_cast<f64>(height_px)};
    HX_ASSERT(std::isfinite(pixel.x_px));
    HX_ASSERT(std::isfinite(pixel.y_px));
    return pixel;
}

f64 metres_per_pixel(f64 view_depth_m, f32 vertical_fov_rad, u32 height_px) noexcept {
    HX_CHECK(std::isfinite(view_depth_m));
    HX_CHECK(view_depth_m > 0.0);
    HX_CHECK(height_px > 0);
    const bool is_fov_in_range = vertical_fov_rad > 0.0f && vertical_fov_rad < pi_f32;
    HX_CHECK(is_fov_in_range);
    const f64 size_m = 2.0 * view_depth_m * tan(static_cast<f64>(vertical_fov_rad) * 0.5) /
                       static_cast<f64>(height_px);
    HX_ASSERT(size_m > 0.0);
    HX_ASSERT(std::isfinite(size_m));
    return size_m;
}

bool is_reversed_z_infinite(const Mat4x4& p) noexcept {
    return p.columns[1].y < 0.0f && p.columns[2] == Vec4{0, 0, 0, -1} &&
           projection_form(p) == ProjectionForm::perspective;
}

}
