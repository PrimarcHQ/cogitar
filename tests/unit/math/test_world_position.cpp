#include "cogitar/base/types.hpp"
#include "cogitar/math/vec.hpp"
#include "cogitar/math/world_position.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"

#include <limits>

using namespace hx;
using namespace hx::math;

TEST_CASE("world_relative_subtracts_before_narrowing") {
    constexpr f64 origin_m = 0x1p31;
    CHECK(to_relative({origin_m + 0.5, -origin_m - 2.25, origin_m + 1.0},
                      {origin_m, -origin_m, origin_m}) == Vec3{0.5f, -2.25f, 1.0f});
}

TEST_CASE("world_split_preserves_residuals_after_rounding_hi") {
    constexpr f64 base_m = 0x1p24;
    const HiLo parts = split_hi_lo({.x_m = base_m + 1, .y_m = -base_m - 3, .z_m = 0.25});
    CHECK(parts.hi == Vec3{0x1p24f, -0x1.000004p24f, 0.25f});
    CHECK(parts.lo == Vec3{1.0f, 1.0f, 0.0f});
    const HiLo origin = split_hi_lo({.x_m = base_m, .y_m = -base_m, .z_m = 0.0});
    CHECK(relative_from_hi_lo(parts, origin) == Vec3{1.0f, -3.0f, 0.25f});
}

TEST_CASE("world_relative_accepts_the_exact_range_limit") {
    constexpr f64 max_m = relative_range_m_max;
    constexpr f32 max_f32_m = static_cast<f32>(max_m);
    CHECK(to_relative({max_m, -max_m, 0.0}, {}) == Vec3{max_f32_m, -max_f32_m, 0.0f});
}

#if HX_ASSERT_LEVEL >= 1 && defined(HX_POSIX)
TEST_CASE("world_relative_rejects_out_of_range_and_nonfinite_differences") {
    CHECK(
        hx::test::child_rejects([] { (void)to_relative({relative_range_m_max + 1, 0.0, 0.0}, {}); }));
    CHECK(hx::test::child_rejects(
        [] { (void)to_relative({}, {0.0, 0.0, std::numeric_limits<f64>::quiet_NaN()}); }));
}

TEST_CASE("world_split_rejects_coordinates_unrepresentable_in_hi") {
    CHECK(hx::test::child_rejects([] { (void)split_hi_lo({0.0, -0x1p128, 0.0}); }));
    CHECK(hx::test::child_rejects(
        [] { (void)split_hi_lo({0.0, 0.0, std::numeric_limits<f64>::infinity()}); }));
}
#endif
