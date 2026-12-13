#include "cogitar/math/world_position.hpp"

#include "cogitar/base/assert.hpp"
#include "cogitar/base/config.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/vec.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
#include <xmmintrin.h>
#endif

namespace hx::math {

namespace {

f32 relative_axis(f32 hi, f32 lo, f32 origin_hi, f32 origin_lo) noexcept {
    const f32 hi_difference = hi - origin_hi;
    const f32 lo_difference = lo - origin_lo;
    return hi_difference + lo_difference;
}

[[nodiscard]] f64 snap_axis_nearest_m(f64 axis_m, f64 cell_m) noexcept {
    HX_ASSERT(cell_m > 0.0);
    HX_ASSERT(std::isfinite(axis_m));
    return std::round(axis_m / cell_m) * cell_m;
}

[[nodiscard]] bool axis_within_rebase_world_m(f64 axis_m) noexcept {
    HX_ASSERT(std::isfinite(axis_m));
    return std::fabs(axis_m) <= rebase_world_abs_m_max;
}

[[nodiscard]] bool axis_is_exact_f32_m(f64 axis_m) noexcept {
    const f32 narrowed = static_cast<f32>(axis_m);
    return static_cast<f64>(narrowed) == axis_m;
}

[[nodiscard]] bool is_rebase_shift_axis_m(f64 axis_m, f64 cell_m) noexcept {
    if (axis_m == 0.0) {
        return true;
    }
    HX_ASSERT(cell_m == rebase_cell_m);
    const f64 cell_index = axis_m / cell_m;
    const auto n = static_cast<i64>(cell_index);
    if (static_cast<f64>(n) != cell_index) {
        return false;
    }
    if (n > rebase_shift_cells_max || n < -rebase_shift_cells_max) {
        return false;
    }
    return axis_is_exact_f32_m(axis_m);
}

[[nodiscard]] Vec3 shift_between_snapped_origins(const WorldPosition& from_m,
                                                  const WorldPosition& to_m) noexcept {
    HX_ASSERT(is_rebase_cell_aligned(from_m));
    HX_ASSERT(is_rebase_cell_aligned(to_m));
    HX_ASSERT(axis_within_rebase_world_m(from_m.x_m));
    HX_ASSERT(axis_within_rebase_world_m(from_m.y_m));
    HX_ASSERT(axis_within_rebase_world_m(from_m.z_m));
    HX_ASSERT(axis_within_rebase_world_m(to_m.x_m));
    HX_ASSERT(axis_within_rebase_world_m(to_m.y_m));
    HX_ASSERT(axis_within_rebase_world_m(to_m.z_m));
    const Vec3d delta_m = from_m - to_m;
    HX_ASSERT(is_rebase_shift_axis_m(delta_m.x, rebase_cell_m));
    HX_ASSERT(is_rebase_shift_axis_m(delta_m.y, rebase_cell_m));
    HX_ASSERT(is_rebase_shift_axis_m(delta_m.z, rebase_cell_m));
    const auto narrowed = [](f64 axis_m) {
        HX_ASSERT(axis_is_exact_f32_m(axis_m));
        return static_cast<f32>(axis_m);
    };
    return Vec3{.x = narrowed(delta_m.x), .y = narrowed(delta_m.y), .z = narrowed(delta_m.z)};
}

[[nodiscard]] bool is_finite_vec3(const Vec3& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

}

bool is_finite(const WorldPosition& p) noexcept {
    return std::isfinite(p.x_m) && std::isfinite(p.y_m) && std::isfinite(p.z_m);
}

bool is_rebase_cell_aligned(const WorldPosition& origin_m, f64 cell_m) noexcept {
    HX_ASSERT(cell_m == rebase_cell_m);
    if (!is_finite(origin_m)) {
        return false;
    }
    const auto aligned = [cell_m](f64 axis_m) {
        if (!axis_within_rebase_world_m(axis_m)) {
            return false;
        }
        return std::fmod(axis_m, cell_m) == 0.0;
    };
    return aligned(origin_m.x_m) && aligned(origin_m.y_m) && aligned(origin_m.z_m);
}

Vec3 relative_from_hi_lo(const HiLo& position, const HiLo& origin) noexcept {
    HX_ASSERT(is_finite_vec3(position.hi));
    HX_ASSERT(is_finite_vec3(position.lo));
    HX_ASSERT(is_finite_vec3(origin.hi));
    HX_ASSERT(is_finite_vec3(origin.lo));
    return Vec3{.x = relative_axis(position.hi.x, position.lo.x, origin.hi.x, origin.lo.x),
                .y = relative_axis(position.hi.y, position.lo.y, origin.hi.y, origin.lo.y),
                .z = relative_axis(position.hi.z, position.lo.z, origin.hi.z, origin.lo.z)};
}

WorldPosition snap_origin_to_cell(const WorldPosition& camera_m, f64 cell_m) noexcept {
    HX_ASSERT(cell_m == rebase_cell_m);
    HX_ASSERT(is_finite(camera_m));
    HX_ASSERT(axis_within_rebase_world_m(camera_m.x_m));
    HX_ASSERT(axis_within_rebase_world_m(camera_m.y_m));
    HX_ASSERT(axis_within_rebase_world_m(camera_m.z_m));
    return WorldPosition{.x_m = snap_axis_nearest_m(camera_m.x_m, cell_m),
                         .y_m = snap_axis_nearest_m(camera_m.y_m, cell_m),
                         .z_m = snap_axis_nearest_m(camera_m.z_m, cell_m)};
}

bool should_rebase_origin(const WorldPosition& camera_m, const RebaseOrigin& origin,
                          f64 threshold_m) noexcept {
    HX_ASSERT(threshold_m > 0.0);
    HX_ASSERT(threshold_m <= rebase_cell_m);
    HX_ASSERT(is_finite(camera_m));
    HX_ASSERT(is_finite(origin.origin_m));
    HX_ASSERT(is_rebase_cell_aligned(origin.origin_m));
    const WorldPosition target = snap_origin_to_cell(camera_m, rebase_cell_m);
    if (target == origin.origin_m) {
        return false;
    }
    const Vec3d delta_m = camera_m - origin.origin_m;
    const f64 distance_m =
        std::max({std::fabs(delta_m.x), std::fabs(delta_m.y), std::fabs(delta_m.z)});
    return distance_m >= threshold_m;
}

RebaseResult rebase_origin(const RebaseOrigin& current, const WorldPosition& camera_m,
                           f64 cell_m) noexcept {
    HX_ASSERT(cell_m == rebase_cell_m);
    HX_ASSERT(is_finite(camera_m));
    HX_ASSERT(is_finite(current.origin_m));
    HX_ASSERT(is_rebase_cell_aligned(current.origin_m));
    const WorldPosition snapped = snap_origin_to_cell(camera_m, cell_m);
    const Vec3 shift_relative_m = shift_between_snapped_origins(current.origin_m, snapped);
    return RebaseResult{.shift_relative_m = shift_relative_m, .origin_m = snapped};
}

void shift_relative_positions(Vec3 shift_relative_m, std::span<Vec3> positions_m) noexcept {
    HX_ASSERT(is_finite_vec3(shift_relative_m));
#if defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
    // Four tightly packed xyz triples repeat every three registers. Rotating the shift
    // instead of the data avoids both a transpose and a read past the last triple.
    const auto [x, y, z] = shift_relative_m;
    const __m128 shifts[] = {_mm_setr_ps(x, y, z, x), _mm_setr_ps(y, z, x, y),
                             _mm_setr_ps(z, x, y, z)};
    const __m128 bound = _mm_set1_ps(static_cast<f32>(relative_range_m_max));
    while (positions_m.size() >= 4) {
        __m128 packed[3];
        static_assert(sizeof packed == 4 * sizeof(Vec3));
        std::memcpy(packed, positions_m.data(), sizeof packed);
        // With a finite shift the ordered range check also rejects every non-finite input.
        __m128 valid = _mm_cmpeq_ps(bound, bound);
        for (usize i = 0; i < 3; ++i) {
            packed[i] = _mm_add_ps(packed[i], shifts[i]);
            const __m128 magnitude = _mm_andnot_ps(_mm_set1_ps(-0.0f), packed[i]);
            valid = _mm_and_ps(valid, _mm_cmple_ps(magnitude, bound));
        }
        HX_ASSERT(_mm_movemask_ps(valid) == 15);
        std::memcpy(positions_m.data(), packed, sizeof packed);
        positions_m = positions_m.subspan(4);
    }
#endif
    for (Vec3& position_m : positions_m) {
        HX_ASSERT(is_finite_vec3(position_m));
        position_m.x += shift_relative_m.x;
        position_m.y += shift_relative_m.y;
        position_m.z += shift_relative_m.z;
        HX_ASSERT(static_cast<f64>(std::fabs(position_m.x)) <= relative_range_m_max);
        HX_ASSERT(static_cast<f64>(std::fabs(position_m.y)) <= relative_range_m_max);
        HX_ASSERT(static_cast<f64>(std::fabs(position_m.z)) <= relative_range_m_max);
    }
}

}
