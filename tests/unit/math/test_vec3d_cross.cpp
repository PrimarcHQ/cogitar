// Small binary fractions make each product and difference exact.
#include "cogitar/math/world_position.hpp"
#include "hx/test/test.hpp"

using namespace hx;
using namespace hx::math;

TEST_CASE("cross_of_x_and_y_axes_is_the_z_axis") {
    CHECK(cross(Vec3d{1.0, 0.0, 0.0}, Vec3d{0.0, 1.0, 0.0}) == Vec3d{0.0, 0.0, 1.0});
}

TEST_CASE("cross_of_one_two_three_and_four_five_six_is_minus_three_six_minus_three") {
    CHECK(cross(Vec3d{1.0, 2.0, 3.0}, Vec3d{4.0, 5.0, 6.0}) == Vec3d{-3.0, 6.0, -3.0});
}

TEST_CASE("cross_of_fractional_operands_is_exact_and_flips_sign_when_arguments_swap") {
    const Vec3d a{.x = 1.5, .y = -2.25, .z = 4.0};
    const Vec3d b{.x = 0.5, .y = 8.0, .z = -3.0};
    CHECK(cross(a, b) == Vec3d{-25.25, 6.5, 13.125});
    CHECK(cross(b, a) == Vec3d{25.25, -6.5, -13.125});
}

TEST_CASE("cross_of_a_vector_with_itself_is_zero") {
    const Vec3d a{.x = 1.5, .y = -2.25, .z = 4.0};
    CHECK(cross(a, a) == Vec3d{0.0, 0.0, 0.0});
}
