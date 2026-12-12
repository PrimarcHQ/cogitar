#pragma once

#include "cogitar/base/assert.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/quat.hpp"
#include "cogitar/math/vec.hpp"
#include "cogitar/math/vecd.hpp"

#include <cmath>
#include <span>

namespace hx::math {

struct WorldPosition {
    f64 x_m, y_m, z_m;
    friend constexpr bool operator==(WorldPosition, WorldPosition) noexcept = default;
};

static_assert(sizeof(WorldPosition) == 24);

// This bound keeps spacing between float coordinates at or below 2^-6 m (15.625 mm) at |delta| =
// relative_range_m_max. Deterministic probe figures are in test_world_rebasing.cpp.
inline constexpr f64 relative_range_m_max = 131072.0;

inline constexpr f64 rebase_cell_m = relative_range_m_max;

// Grid shift n*rebase_cell_m is exactly representable in f32 when |n| <= 2^24 (significand bits);
// |n| = 2^24 + 1 rounds (see test_world_rebasing.cpp shift_cell_boundaries).
inline constexpr i64 rebase_shift_cells_max = 16777216;

// Cell-aligned coordinates must satisfy |axis_m| <= this so any two grid origins differ by at
// most rebase_shift_cells_max cells on each axis.
inline constexpr f64 rebase_world_abs_m_max =
    static_cast<f64>(rebase_shift_cells_max) * rebase_cell_m * 0.5;

// Rebasing triggers only after the camera leaves a neighbourhood of the current origin; half a
// cell keeps the camera inside the same snapped tile until the threshold, plus a margin.
inline constexpr f64 rebase_hysteresis_m = 4096.0;

inline constexpr f64 rebase_distance_threshold_m =
    rebase_cell_m * 0.5 + rebase_hysteresis_m;

struct RebaseOrigin {
    WorldPosition origin_m{};
};

struct RebaseResult {
    Vec3 shift_relative_m;
    WorldPosition origin_m;
};

[[nodiscard]] constexpr Vec3d operator-(const WorldPosition& a, const WorldPosition& b) noexcept {
    return Vec3d{.x = a.x_m - b.x_m, .y = a.y_m - b.y_m, .z = a.z_m - b.z_m};
}

[[nodiscard]] constexpr Vec3d rotate(Quat unit_q, const Vec3d& v) noexcept {
    const Vec3d u = widen(Vec3{.x = unit_q.x, .y = unit_q.y, .z = unit_q.z});
    const f64 w = static_cast<f64>(unit_q.w);
    const Vec3d t = cross(u, v) * 2.0;
    return v + t * w + cross(u, t);
}

[[nodiscard]] constexpr WorldPosition operator+(const WorldPosition& p, Vec3 delta_m) noexcept {
    return WorldPosition{.x_m = p.x_m + static_cast<f64>(delta_m.x),
                         .y_m = p.y_m + static_cast<f64>(delta_m.y),
                         .z_m = p.z_m + static_cast<f64>(delta_m.z)};
}

[[nodiscard]] constexpr WorldPosition operator+(const WorldPosition& p,
                                                const Vec3d& delta_m) noexcept {
    return WorldPosition{
        .x_m = p.x_m + delta_m.x, .y_m = p.y_m + delta_m.y, .z_m = p.z_m + delta_m.z};
}

[[nodiscard]] bool is_finite(const WorldPosition& p) noexcept;

[[nodiscard]] bool is_rebase_cell_aligned(const WorldPosition& origin_m,
                                           f64 cell_m = rebase_cell_m) noexcept;

[[nodiscard]] inline Vec3 to_relative(const WorldPosition& position,
                                      const WorldPosition& origin) noexcept {
    const Vec3d delta_m = position - origin;
    const auto narrow = [](f64 axis_m) {
        HX_ASSERT(std::fabs(axis_m) <= relative_range_m_max);
        return static_cast<f32>(axis_m);
    };
    return Vec3{.x = narrow(delta_m.x), .y = narrow(delta_m.y), .z = narrow(delta_m.z)};
}

struct HiLo {
    Vec3 hi;
    Vec3 lo;
};

// relative_from_hi_lo matches to_relative within one f32 ulp per axis at 100 km-scale offsets;
// see test_world_rebasing.cpp (bit-identical case at 125 mm offset, one-ulp case at 1 mm).
[[nodiscard]] inline HiLo split_hi_lo(const WorldPosition& position) noexcept {
    constexpr f64 abs_coordinate_m_max = 0x1p127;
    const auto high = [](f64 axis_m) {
        HX_ASSERT(std::fabs(axis_m) < abs_coordinate_m_max);
        const f32 hi = static_cast<f32>(axis_m);
        HX_ASSERT_SLOW(std::isfinite(hi));
        return hi;
    };
    const auto low = [](f64 axis_m, f32 hi) {
        return static_cast<f32>(axis_m - static_cast<f64>(hi));
    };
    const Vec3 hi{.x = high(position.x_m), .y = high(position.y_m), .z = high(position.z_m)};
    return HiLo{.hi = hi,
                .lo = Vec3{.x = low(position.x_m, hi.x),
                           .y = low(position.y_m, hi.y),
                           .z = low(position.z_m, hi.z)}};
}

[[nodiscard]] Vec3 relative_from_hi_lo(const HiLo& position, const HiLo& origin) noexcept;

// Nearest cell to the camera; must match should_rebase_origin (no rebase when it equals origin).
[[nodiscard]] WorldPosition snap_origin_to_cell(const WorldPosition& camera_m,
                                                 f64 cell_m = rebase_cell_m) noexcept;

[[nodiscard]] bool should_rebase_origin(const WorldPosition& camera_m,
                                         const RebaseOrigin& origin,
                                         f64 threshold_m = rebase_distance_threshold_m) noexcept;

// origin_m must be cell-aligned (RebaseOrigin stores the snapped grid). shift_relative_m is the
// exact f32 delta between the old and new snapped origins; validate before narrowing.
//
// shift_relative_positions is bitwise-equal to recomputing to_relative(world, new_origin) only when
// each stored Vec3 came from to_relative on the same old origin and the world offset survived f32
// storage (exact relatives). Otherwise recompute from WorldPosition — e.g. world 131071.999 m narrows
// to 131072.0f relative, so shifting cannot recover -0.001 m after a rebase.
[[nodiscard]] RebaseResult rebase_origin(const RebaseOrigin& current,
                                          const WorldPosition& camera_m,
                                          f64 cell_m = rebase_cell_m) noexcept;

void shift_relative_positions(Vec3 shift_relative_m, std::span<Vec3> positions_m) noexcept;

}
