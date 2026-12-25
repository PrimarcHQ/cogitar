#pragma once

#include "cogitar/base/types.hpp"
#include "cogitar/math/conventions.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/world_position.hpp"

#include <optional>

namespace hx::math {

struct NdcPoint {
    f64 x;
    f64 y;
};

struct PixelPoint {
    f64 x_px;
    f64 y_px;
};

// Reversed-Z perspective with the far plane at infinity: view -z maps to clip (z_c, w_c) = (near_m,
// -z) so stored depth is near_m/(-z). Perspective requires FOV in (0, pi), positive aspect and
// near, and (for finite projections) far > near. Parameters and matrix coefficients must be finite.
[[nodiscard]] Mat4x4
perspective_reversed_z_infinite(f32 vertical_fov_rad, f32 aspect, f32 near_m,
                                ClipConvention convention = ClipConvention::vulkan) noexcept;
[[nodiscard]] Mat4x4
perspective_reversed_z(f32 vertical_fov_rad, f32 aspect, f32 near_m, f32 far_m,
                       ClipConvention convention = ClipConvention::vulkan) noexcept;

// Bounds are in view space at z = -near_m and must be strictly ordered on each axis.
[[nodiscard]] Mat4x4
perspective_off_axis_reversed_z(f32 left_m, f32 right_m, f32 bottom_m, f32 top_m, f32 near_m,
                                f32 far_m,
                                ClipConvention convention = ClipConvention::vulkan) noexcept;
[[nodiscard]] Mat4x4 perspective_off_axis_reversed_z_infinite(
    f32 left_m, f32 right_m, f32 bottom_m, f32 top_m, f32 near_m,
    ClipConvention convention = ClipConvention::vulkan) noexcept;

// Centred on the view axis, with positive full extents and 0 <= near < far.
[[nodiscard]] Mat4x4
orthographic_reversed_z(f32 width_m, f32 height_m, f32 near_m, f32 far_m,
                        ClipConvention convention = ClipConvention::vulkan) noexcept;

// Right-handed view-from-world, with -Z pointing at the target. Traps on coincident points
// or an up vector that cannot define a frame (zero or within 1e-6 sine of parallel).
[[nodiscard]] Mat4x4 look_at(Vec3 eye_m, Vec3 target_m, Vec3 up) noexcept;
// View-from-relative-world: apply to points converted with to_relative(point, origin).
[[nodiscard]] Mat4x4 look_at_relative(const WorldPosition& eye, const WorldPosition& target,
                                      Vec3 up, const WorldPosition& origin) noexcept;

// Accepts the projection forms above, including jitter. Multiply by homogeneous clip
// coordinates (or NDC xyz with w=1), then divide by the resulting w for a finite view point.
// An infinite projection at NDC depth zero instead produces a direction (w=0).
[[nodiscard]] Mat4x4 view_from_clip(const Mat4x4& clip_from_view) noexcept;

// Offset in the projection's own NDC axes. Keep an unjittered matrix for stable picking/culling.
[[nodiscard]] Mat4x4 jitter_projection(const Mat4x4& clip_from_view, NdcPoint offset) noexcept;
// Zero-based radical inverses in bases two and three, in [0, 1) before centring or pixel scaling.
// Index 0 is (0, 0), which becomes (-0.5, -0.5) after subtracting 0.5; TAA usually starts at 1.
[[nodiscard]] NdcPoint halton_2_3(u32 index) noexcept;

// Pixels have a top-left origin in both conventions. Traps on a zero extent. Use the same
// convention as the projection (Vulkan: P11 < 0; Metal: P11 > 0).
[[nodiscard]] NdcPoint ndc_from_pixel(f64 x_px, f64 y_px, u32 width_px, u32 height_px,
                                      ClipConvention convention = ClipConvention::vulkan) noexcept;

// Unit view-space ray direction for any projection above. Orthographic directions are all -Z;
// use view_from_clip at NDC depth 1 for the corresponding near-plane ray origin.
// At extreme screen positions the returned z can underflow to zero. Check it before dividing by it.
[[nodiscard]] Vec3d view_ray_direction(const Mat4x4& clip_from_view, NdcPoint ndc) noexcept;

// Returns the pixel of a view-space point, or nullopt at or behind the camera plane, which is an
// expected outcome for a point being dragged, not an error. Asserts sign(P11) matches convention.
[[nodiscard]] std::optional<PixelPoint>
pixel_from_view(const Mat4x4& clip_from_view, const Vec3d& view_point_m, u32 width_px,
                u32 height_px, ClipConvention convention = ClipConvention::vulkan) noexcept;

// Serves the gizmo, which sizes its handles from the result so they keep one on-screen size at any
// depth.
[[nodiscard]] f64 metres_per_pixel(f64 view_depth_m, f32 vertical_fov_rad, u32 height_px) noexcept;

// Recognizes only the legacy symmetric, unjittered Vulkan form: P00 > 0 and P11 < 0, both
// finite; P23 (near_m) finite and > 0; P32 == -1; and every other element zero, so no off-axis
// P02 or P12 and no translation. It returns false, and never traps, for any other matrix.
[[nodiscard]] bool is_reversed_z_infinite(const Mat4x4& clip_from_view) noexcept;

}
