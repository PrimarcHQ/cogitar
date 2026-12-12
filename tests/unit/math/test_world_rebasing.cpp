#include "cogitar/base/types.hpp"
#include "cogitar/math/vec.hpp"
#include "cogitar/math/world_position.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <span>

using namespace hx;
using namespace hx::math;

namespace {

[[nodiscard]] constexpr WorldPosition world_from_um(const i64 axis_um) noexcept {
    return WorldPosition{.x_m = static_cast<f64>(axis_um) * 1.0e-6,
                         .y_m = 0.0,
                         .z_m = 0.0};
}

[[nodiscard]] f32 reference_relative_um_x(const i64 object_um, const i64 camera_um) noexcept {
    const i64 delta_um = object_um - camera_um;
    return static_cast<f32>(static_cast<f64>(delta_um) * 1.0e-6);
}

[[nodiscard]] f32 float_spacing_m(const f64 magnitude_m) noexcept {
    if (magnitude_m == 0.0) {
        return std::numeric_limits<f32>::epsilon();
    }
    const f32 magnitude = static_cast<f32>(std::fabs(magnitude_m));
    return std::nextafter(magnitude, std::numeric_limits<f32>::infinity()) - magnitude;
}

[[nodiscard]] f64 binary64_spacing_m(const f64 magnitude_m) noexcept {
    if (magnitude_m == 0.0) {
        return std::numeric_limits<f64>::epsilon();
    }
    const f64 magnitude = std::fabs(magnitude_m);
    return std::nextafter(magnitude, std::numeric_limits<f64>::infinity()) - magnitude;
}

// Large |world| with tiny separation: f64 subtract leaves residue up to twice the f64 ulp at |world|.
[[nodiscard]] f64 drift_error_bound_m(const f64 world_magnitude_m,
                                        const f64 relative_magnitude_m) noexcept {
    return std::max(static_cast<f64>(float_spacing_m(relative_magnitude_m)),
                    2.0 * binary64_spacing_m(world_magnitude_m));
}

[[nodiscard]] f64 jitter_error_bound_m(const f64 step_m, const f64 world_magnitude_m,
                                          const f64 relative_magnitude_m) noexcept {
    const f64 scale_m = std::max(step_m, relative_magnitude_m);
    return std::max(2.0 * static_cast<f64>(float_spacing_m(scale_m)),
                    2.0 * binary64_spacing_m(world_magnitude_m));
}

[[nodiscard]] bool shift_delta_is_exact_f32_m(const f64 axis_m) noexcept {
    const f32 narrowed = static_cast<f32>(axis_m);
    return static_cast<f64>(narrowed) == axis_m;
}

[[nodiscard]] f64 component_error_m(const f32 actual, const f32 reference) noexcept {
    return std::fabs(static_cast<f64>(actual) - static_cast<f64>(reference));
}

[[nodiscard]] usize ulp_distance_f32(const f32 a, const f32 b) noexcept {
    if (a == b) {
        return 0;
    }
    const u32 bits_a = std::bit_cast<u32>(a);
    const u32 bits_b = std::bit_cast<u32>(b);
    return static_cast<usize>(bits_a > bits_b ? bits_a - bits_b : bits_b - bits_a);
}

struct ProbeStats {
    f64 max_jitter_m;
    f64 max_drift_m;
};

ProbeStats probe_camera_steps_um(const i64 radius_um, const i64 step_um, const usize frames) {
    const i64 object_um = radius_um;
    ProbeStats stats{.max_jitter_m = 0.0, .max_drift_m = 0.0};
    Vec3 previous{};
    bool has_previous = false;
    for (usize frame = 0; frame < frames; ++frame) {
        const i64 camera_um = object_um + static_cast<i64>(frame) * step_um;
        const WorldPosition object = world_from_um(object_um);
        const WorldPosition camera = world_from_um(camera_um);
        const Vec3 relative = to_relative(object, camera);
        const f32 reference_x = reference_relative_um_x(object_um, camera_um);
        const f64 world_m =
            std::max(std::fabs(static_cast<f64>(object_um) * 1.0e-6),
                     std::fabs(static_cast<f64>(camera_um) * 1.0e-6));
        const f64 relative_x_m = std::fabs(static_cast<f64>(relative.x));
        const f64 drift_bound = drift_error_bound_m(world_m, relative_x_m);
        const f64 error_x = component_error_m(relative.x, reference_x);
        stats.max_drift_m = std::max(stats.max_drift_m, error_x);
        CHECK(error_x <= drift_bound);
        if (has_previous) {
            const f64 step_m = static_cast<f64>(step_um) * 1.0e-6;
            const f64 frame_delta =
                std::fabs(static_cast<f64>(relative.x - previous.x) + static_cast<f64>(step_m));
            stats.max_jitter_m = std::max(stats.max_jitter_m, frame_delta);
            const f64 jitter_bound = jitter_error_bound_m(step_m, world_m, relative_x_m);
            CHECK(frame_delta <= jitter_bound);
        }
        previous = relative;
        has_previous = true;
    }
    return stats;
}

}

TEST_CASE("rebase_shift_cell_f32_exact_boundary") {
    for (const i64 n :
         {rebase_shift_cells_max - 1, rebase_shift_cells_max, rebase_shift_cells_max + 1}) {
        const f64 delta_m = static_cast<f64>(n) * rebase_cell_m;
        CHECK(shift_delta_is_exact_f32_m(delta_m) == (n <= rebase_shift_cells_max));
    }
}

TEST_CASE("rebase_snaps_to_dyadic_cell_and_shifts_relatives_exactly") {
    RebaseOrigin origin{.origin_m = {}};
    REQUIRE(is_rebase_cell_aligned(origin.origin_m));
    const WorldPosition camera{.x_m = 150000.0, .y_m = -8000.0, .z_m = 4096.0};
    REQUIRE(should_rebase_origin(camera, origin));
    const RebaseResult rebase = rebase_origin(origin, camera);
    CHECK(rebase.origin_m.x_m == 131072.0);
    CHECK(rebase.origin_m.y_m == 0.0);
    CHECK(rebase.origin_m.z_m == 0.0);
    CHECK(rebase.shift_relative_m == Vec3{-131072.0f, 0.0f, 0.0f});
    std::array<Vec3, 2> relatives{Vec3{1.0f, -2.0f, 3.0f}, Vec3{0.25f, 0.0f, -1.0f}};
    shift_relative_positions(rebase.shift_relative_m, relatives);
    CHECK(relatives[0] == Vec3{-131071.0f, -2.0f, 3.0f});
}

TEST_CASE("rebase_stationary_camera_settles_after_one_rebase") {
    RebaseOrigin origin{.origin_m = {}};
    const WorldPosition camera{.x_m = 70000.0, .y_m = 0.0, .z_m = 0.0};
    REQUIRE(should_rebase_origin(camera, origin));
    const RebaseResult first = rebase_origin(origin, camera);
    origin.origin_m = first.origin_m;
    for (usize frame = 0; frame < 64; ++frame) {
        CHECK_FALSE(should_rebase_origin(camera, origin));
    }
}

TEST_CASE("rebase_oscillating_camera_across_threshold_settles") {
    RebaseOrigin origin{.origin_m = {}};
    WorldPosition camera{.x_m = rebase_distance_threshold_m + 2048.0, .y_m = 0.0, .z_m = 0.0};
    usize rebase_count = 0;
    for (usize frame = 0; frame < 32; ++frame) {
        camera.x_m = (frame % 2 == 0) ? rebase_distance_threshold_m + 2048.0
                                      : rebase_distance_threshold_m - 2048.0;
        if (should_rebase_origin(camera, origin)) {
            const RebaseResult rebase = rebase_origin(origin, camera);
            origin.origin_m = rebase.origin_m;
            ++rebase_count;
        }
    }
    CHECK(rebase_count <= 1);
    for (usize frame = 0; frame < 16; ++frame) {
        CHECK_FALSE(should_rebase_origin(camera, origin));
    }
}

// A packed shift must neither mix axes nor overwrite neighbouring positions at either end.
TEST_CASE("shift_preserves_every_component_and_tail_bit") {
    using Bits = std::array<u32, 3>;
    const Vec3 shift{0.25f, -2.5f, -0.0f};
    for (usize count = 0; count <= 17; ++count) {
        std::array<Vec3, 19> points{};
        for (usize i = 0; i < points.size(); ++i) {
            points[i] = {static_cast<f32>(i) * 0.1f, -static_cast<f32>(i), i % 2 ? -0.0f : 3.0f};
        }
        auto expected = points;
        for (usize i = 1; i <= count; ++i) expected[i] += shift;
        shift_relative_positions(shift, std::span(points).subspan(1, count));
        for (usize i = 0; i < points.size(); ++i) {
            CHECK(std::bit_cast<Bits>(points[i]) == std::bit_cast<Bits>(expected[i]));
        }
    }
}

TEST_CASE("shift_stored_relative_matches_recompute_when_exact") {
    RebaseOrigin origin{.origin_m = {}};
    const RebaseResult rebase =
        rebase_origin(origin, WorldPosition{.x_m = 72000.0, .y_m = 0.0, .z_m = 0.0});
    origin.origin_m = rebase.origin_m;
    for (i64 x_um = -1024; x_um <= 1024; ++x_um) {
        for (i64 y_um = -1024; y_um <= 1024; y_um += 16) {
            const WorldPosition world{
                .x_m = rebase_cell_m * 0.5 + static_cast<f64>(x_um) * 1.0e-6,
                .y_m = static_cast<f64>(y_um) * 1.0e-6,
                .z_m = 0.0};
            const Vec3 stored = to_relative(world, WorldPosition{});
            Vec3 shifted = stored;
            shift_relative_positions(rebase.shift_relative_m, std::span<Vec3>(&shifted, 1));
            const Vec3 recomputed = to_relative(world, origin.origin_m);
            CHECK(shifted == recomputed);
        }
    }
}

TEST_CASE("shift_stored_relative_loses_subfloat_detail_without_recompute") {
    RebaseOrigin origin{.origin_m = {}};
    const WorldPosition point{.x_m = 131071.999, .y_m = 0.0, .z_m = 0.0};
    const Vec3 stored = to_relative(point, origin.origin_m);
    CHECK(stored.x == 131072.0f);
    const RebaseResult rebase =
        rebase_origin(origin, WorldPosition{.x_m = 150000.0, .y_m = 0.0, .z_m = 0.0});
    Vec3 shifted = stored;
    shift_relative_positions(rebase.shift_relative_m, std::span<Vec3>(&shifted, 1));
    const Vec3 recomputed = to_relative(point, rebase.origin_m);
    CHECK(shifted.x == 0.0f);
    CHECK(recomputed.x == -0.001f);
    CHECK(shifted != recomputed);
}

TEST_CASE("precision_probe_at_large_distances") {
    constexpr struct Row {
        i64 radius_um;
    } rows[] = {{100000000000LL}, {1000000000000LL}, {10000000000000LL}};
    for (const Row& row : rows) {
        const ProbeStats millimetre = probe_camera_steps_um(row.radius_um, 1000, 4096);
        const f64 radius_m = static_cast<f64>(row.radius_um) * 1.0e-6;
        std::printf("probe %g m step 1 mm: max_jitter %g m, max_drift %g m\n", radius_m,
                    millimetre.max_jitter_m, millimetre.max_drift_m);
        const ProbeStats micrometre = probe_camera_steps_um(row.radius_um, 1, 1024);
        std::printf("probe %g m step 1 um: max_jitter %g m, max_drift %g m\n", radius_m,
                    micrometre.max_jitter_m, micrometre.max_drift_m);
    }
}

TEST_CASE("hi_lo_relative_matches_to_relative_within_one_ulp_at_100_km") {
    constexpr f64 radius_m = 100000.0;
    const WorldPosition object{.x_m = radius_m, .y_m = 5.5, .z_m = -3.25};
    const WorldPosition camera{.x_m = radius_m + 0.125, .y_m = -2.0, .z_m = 1.0};
    const Vec3 direct = to_relative(object, camera);
    const Vec3 hi_lo = relative_from_hi_lo(split_hi_lo(object), split_hi_lo(camera));
    CHECK(direct == hi_lo);

    const WorldPosition tight_object{.x_m = 100000.001, .y_m = 0.0, .z_m = 0.0};
    const WorldPosition tight_camera{.x_m = 100000.002, .y_m = 0.0, .z_m = 0.0};
    const Vec3 tight_direct = to_relative(tight_object, tight_camera);
    const Vec3 tight_hi_lo =
        relative_from_hi_lo(split_hi_lo(tight_object), split_hi_lo(tight_camera));
    CHECK(ulp_distance_f32(tight_direct.x, tight_hi_lo.x) <= 1);
    CHECK(tight_hi_lo.x != tight_direct.x);
}

#if HX_ASSERT_LEVEL >= 1 && defined(HX_POSIX)
TEST_CASE("rebase_rejects_off_grid_origin") {
    CHECK(hx::test::child_rejects([] {
        RebaseOrigin origin{.origin_m = {.x_m = 0.001, .y_m = 0.0, .z_m = 0.0}};
        (void)rebase_origin(origin, WorldPosition{.x_m = 70000.0, .y_m = 0.0, .z_m = 0.0});
    }));
}

TEST_CASE("shift_relative_positions_rejects_out_of_range_result") {
    CHECK(hx::test::child_rejects([] {
        std::array<Vec3, 4> relatives{};
        relatives.back().z = std::numeric_limits<f32>::quiet_NaN();
        shift_relative_positions({}, relatives);
    }));
    CHECK(hx::test::child_rejects([] {
        std::array<Vec3, 4> relatives{};
        relatives[1].y = 1.0f;
        shift_relative_positions({0, 131072.0f, 0}, relatives);
    }));
    CHECK(hx::test::child_rejects([] {
        std::array<Vec3, 1> relatives{Vec3{-1.0f, 0.0f, 0.0f}};
        shift_relative_positions(Vec3{-131072.0f, 0.0f, 0.0f}, relatives);
    }));
}
#endif
