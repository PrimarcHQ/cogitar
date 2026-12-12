#include "cogitar/base/types.hpp"
#include "cogitar/math/conventions.hpp"
#include "cogitar/math/simd_half.hpp"
#include "cogitar/math/vec.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"
#include "sample_random.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <limits>

using namespace hx;
using namespace hx::math;

TEST_CASE("half conversion rounds ties to even and preserves signed zero and subnormals") {
    const simd::Float8 floats{-0.0f, 1.0f, 0x1.002p0f, 0x1.006p0f,
                              0x1p-24f, 0x1p-25f, 0x1.ffcp15f, 0x1.ffep15f};
    const simd::Half8 words{0x8000, 0x3c00, 0x3c00, 0x3c02, 0x0001, 0x0000, 0x7bff, 0x7c00};
    CHECK(simd::narrow_half(floats) == words);
    CHECK((std::bit_cast<std::array<u32, 8>>(simd::widen_half(words))) ==
          std::array<u32, 8>{0x80000000, 0x3f800000, 0x3f800000, 0x3f804000,
                             0x33800000, 0, 0x477fe000, 0x7f800000});
}

namespace {

f32 nan_f32() {
    return std::numeric_limits<hx::f32>::quiet_NaN();
}

f32 inf_f32() {
    return std::numeric_limits<hx::f32>::infinity();
}

f32 uniform(hx::test::MathRandom& random, f32 low, f32 high) {
    return low + (high - low) * random.next_f32_unit();
}

Vec3 random_vec3(hx::test::MathRandom& random, f32 half_range) {
    return {.x = uniform(random, -half_range, half_range),
            .y = uniform(random, -half_range, half_range),
            .z = uniform(random, -half_range, half_range)};
}

}

TEST_CASE("vec3_operators_give_exact_results_on_small_integer_and_half_values") {
    const Vec3 a{.x = 1.0f, .y = -2.0f, .z = 0.5f};
    const Vec3 b{.x = 4.0f, .y = 0.5f, .z = -2.0f};
    CHECK((a + b) == Vec3{5.0f, -1.5f, -1.5f});
    CHECK((a - b) == Vec3{-3.0f, -2.5f, 2.5f});
    CHECK((-a) == Vec3{-1.0f, 2.0f, -0.5f});
    CHECK((a * b) == Vec3{4.0f, -1.0f, -1.0f});
    CHECK((a / b) == Vec3{0.25f, -4.0f, -0.25f});
    CHECK((a * 2.0f) == Vec3{2.0f, -4.0f, 1.0f});
    CHECK((2.0f * a) == Vec3{2.0f, -4.0f, 1.0f});
    CHECK((a / 2.0f) == Vec3{0.5f, -1.0f, 0.25f});
    CHECK(dot(a, b) == 2.0f);
    CHECK(length_squared(a) == 5.25f);
    CHECK(length(Vec3{2.0f, 3.0f, 6.0f}) == 7.0f);
}

TEST_CASE("vec3_compound_assignment_matches_the_binary_operators") {
    Vec3 v{.x = 1.0f, .y = 2.0f, .z = 3.0f};
    v += Vec3{.x = 0.5f, .y = 0.5f, .z = 0.5f};
    CHECK(v == Vec3{1.5f, 2.5f, 3.5f});
    v -= Vec3{.x = 1.5f, .y = 0.5f, .z = 3.5f};
    CHECK(v == Vec3{0.0f, 2.0f, 0.0f});
    v *= 2.5f;
    CHECK(v == Vec3{0.0f, 5.0f, 0.0f});
}

TEST_CASE("vec2_and_vec4_operators_give_exact_results") {
    const Vec2 a{.x = 1.5f, .y = -2.0f};
    const Vec2 b{.x = 0.5f, .y = 4.0f};
    CHECK((a + b) == Vec2{2.0f, 2.0f});
    CHECK((a - b) == Vec2{1.0f, -6.0f});
    CHECK((a * b) == Vec2{0.75f, -8.0f});
    CHECK((a / b) == Vec2{3.0f, -0.5f});
    CHECK(dot(a, b) == -7.25f);
    CHECK(length(Vec2{3.0f, 4.0f}) == 5.0f);

    const Vec4 c{.x = 1.0f, .y = 2.0f, .z = 3.0f, .w = 4.0f};
    const Vec4 d{.x = 0.5f, .y = -1.0f, .z = 2.0f, .w = 0.5f};
    CHECK((c + d) == Vec4{1.5f, 1.0f, 5.0f, 4.5f});
    CHECK((c - d) == Vec4{0.5f, 3.0f, 1.0f, 3.5f});
    CHECK((c * d) == Vec4{0.5f, -2.0f, 6.0f, 2.0f});
    CHECK((-c) == Vec4{-1.0f, -2.0f, -3.0f, -4.0f});
    CHECK(dot(c, d) == 6.5f);
    CHECK(length_squared(c) == 30.0f);
}

TEST_CASE("vec_min_max_abs_work_per_component") {
    const Vec3 a{.x = 1.0f, .y = -2.0f, .z = 3.0f};
    const Vec3 b{.x = -1.0f, .y = 2.0f, .z = 3.0f};
    CHECK(min(a, b) == Vec3{-1.0f, -2.0f, 3.0f});
    CHECK(max(a, b) == Vec3{1.0f, 2.0f, 3.0f});
    CHECK(abs(a) == Vec3{1.0f, 2.0f, 3.0f});
}

TEST_CASE("extend_and_truncate_round_trip_a_vec3") {
    const Vec3 v{.x = 1.0f, .y = 2.0f, .z = 3.0f};
    CHECK(extend(v, 4.0f) == Vec4{1.0f, 2.0f, 3.0f, 4.0f});
    CHECK(truncate(Vec4{5.0f, 6.0f, 7.0f, 8.0f}) == Vec3{5.0f, 6.0f, 7.0f});
}

TEST_CASE("cross_of_basis_vectors_follows_the_right_hand_rule") {
    const Vec3 x{.x = 1.0f, .y = 0.0f, .z = 0.0f};
    const Vec3 y{.x = 0.0f, .y = 1.0f, .z = 0.0f};
    const Vec3 z{.x = 0.0f, .y = 0.0f, .z = 1.0f};
    CHECK(cross(x, y) == z);
    CHECK(cross(y, z) == x);
    CHECK(cross(z, x) == y);
}

TEST_CASE("cross_is_anti_commutative_on_exact_values") {
    const Vec3 a{.x = 1.0f, .y = 2.0f, .z = 3.0f};
    const Vec3 b{.x = -4.0f, .y = 0.5f, .z = 2.0f};
    CHECK(cross(a, b) == -cross(b, a));
    CHECK(cross(a, b) ==
          Vec3{2.0f * 2.0f - 3.0f * 0.5f, 3.0f * -4.0f - 1.0f * 2.0f, 1.0f * 0.5f - 2.0f * -4.0f});
    CHECK(cross(a, a) == Vec3{0.0f, 0.0f, 0.0f});
}

TEST_CASE("cross_is_orthogonal_to_its_operands_within_1e-5_relative_for_random_vectors") {
    // A few 2^-24 roundings allow a small nonzero dot product.
    hx::test::MathRandom random(0x5eed0001);
    for (int i = 0; i < 10000; ++i) {
        const Vec3 a = random_vec3(random, 10.0f);
        const Vec3 b = random_vec3(random, 10.0f);
        const f32 bound = 1e-5f * length_squared(a) * length(b);
        const Vec3 c = cross(a, b);
        CHECK(std::fabs(dot(c, a)) <= bound);
        CHECK(std::fabs(dot(c, b)) <= 1e-5f * length_squared(b) * length(a));
    }
}

// A reciprocal followed by multiplication can round differently from division.
TEST_CASE("vec3_normalize_keeps_quotient_bits_including_signed_zero") {
    using Bits = std::array<u32, 3>;
    hx::test::MathRandom random(0x2291ba1u);
    for (int i = 0; i < 10000; ++i) {
        Vec3 v = random_vec3(random, 20.0f);
        if (i % 2) v.z = -0.0f;
        const f32 divisor = length(v);
        CHECK(std::bit_cast<Bits>(normalize(v)) == std::bit_cast<Bits>(v / divisor));
    }
}

TEST_CASE("vec4_normalize_uses_per_lane_division_not_a_shared_reciprocal") {
    using Words = std::array<u32, 4>;
    const Vec4 input{std::bit_cast<f32>(0xbf1d406eu), std::bit_cast<f32>(0x3f800000u),
                     std::bit_cast<f32>(0x3f800000u), std::bit_cast<f32>(0x3f800000u)};
    constexpr Words expected{0xbeab2297u, 0x3f0b4d05u, 0x3f0b4d05u, 0x3f0b4d05u};
    CHECK(std::bit_cast<Words>(normalize(input)) == expected);
}

TEST_CASE("normalize_of_3_4_0_gives_0_6_0_8_0_within_one_ulp") {
    // An exact length of 5 limits the error to rounding the quotients.
    const Vec3 n = normalize(Vec3{.x = 3.0f, .y = 4.0f, .z = 0.0f});
    CHECK(nearly_equal(n, Vec3{0.6f, 0.8f, 0.0f}, 0x1p-24f));
    CHECK(n.z == 0.0f);
}

TEST_CASE("normalize_returns_unit_length_within_float_error_for_random_vectors") {
    // The sqrt and one division per component leave a relative error of a few 2^-24.
    hx::test::MathRandom random(0x5eed0002);
    for (int i = 0; i < 1000; ++i) {
        Vec3 v = random_vec3(random, 100.0f);
        v.x += 1.0f;
        CHECK(std::fabs(length(normalize(v)) - 1.0f) <= 4e-7f);
    }
}

#if HX_ASSERT_LEVEL >= 1 && defined(HX_POSIX)
TEST_CASE("normalize_traps_on_zero_and_non_finite_input") {
    using hx::test::child_rejects;
    CHECK(child_rejects([] {
        const f32 zero = 0.0f;
        [[maybe_unused]] const Vec3 n = normalize(Vec3{zero, zero, zero});
    }));
    CHECK(child_rejects([] {
        const f32 zero = 0.0f;
        [[maybe_unused]] const Vec2 n = normalize(Vec2{zero, zero});
    }));
    CHECK(child_rejects([] {
        const f32 zero = 0.0f;
        [[maybe_unused]] const Vec4 n = normalize(Vec4{zero, zero, zero, zero});
    }));
    CHECK(child_rejects([] {
        const f32 zero = 0.0f;
        [[maybe_unused]] const Vec3 n = normalize(Vec3{nan_f32(), zero, zero});
    }));
    CHECK(child_rejects([] {
        const f32 zero = 0.0f;
        [[maybe_unused]] const Vec3 n = normalize(Vec3{inf_f32(), zero, zero});
    }));
}
#endif

TEST_CASE("lerp_at_zero_returns_a_and_at_one_returns_b_for_exact_operands") {
    const Vec3 a{.x = 1.0f, .y = -2.0f, .z = 0.5f};
    const Vec3 b{.x = 4.0f, .y = 0.5f, .z = -2.0f};
    CHECK(lerp(a, b, 0.0f) == a);
    CHECK(lerp(a, b, 1.0f) == b);
    CHECK(lerp(a, b, 0.5f) == Vec3{2.5f, -0.75f, -0.75f});
    CHECK(lerp(Vec2{0.0f, 2.0f}, Vec2{4.0f, 4.0f}, 0.25f) == Vec2{1.0f, 2.5f});
    CHECK(lerp(Vec4{0, 0, 0, 0}, Vec4{2, 4, 6, 8}, 0.5f) == Vec4{1, 2, 3, 4});
}

TEST_CASE("is_finite_is_false_for_a_nan_or_inf_component_in_any_slot") {
    CHECK(is_finite(Vec3{1.0f, -2.0f, 3.0f}));
    CHECK(!is_finite(Vec3{nan_f32(), 0.0f, 0.0f}));
    CHECK(!is_finite(Vec3{0.0f, nan_f32(), 0.0f}));
    CHECK(!is_finite(Vec3{0.0f, 0.0f, nan_f32()}));
    CHECK(!is_finite(Vec3{inf_f32(), 0.0f, 0.0f}));
    CHECK(!is_finite(Vec3{0.0f, -inf_f32(), 0.0f}));
    CHECK(!is_finite(Vec2{0.0f, inf_f32()}));
    CHECK(!is_finite(Vec4{0.0f, 0.0f, 0.0f, nan_f32()}));
    CHECK(is_finite(Vec4{0.0f, 0.0f, 0.0f, 1.0f}));
}

TEST_CASE("nearly_equal_accepts_a_difference_equal_to_the_tolerance_and_rejects_more") {
    // 0.5 and 0.25 are exact, so the boundary difference is exactly representable.
    CHECK(nearly_equal(Vec3{1.0f, 1.0f, 1.0f}, Vec3{1.25f, 0.75f, 1.0f}, 0.25f));
    CHECK(!nearly_equal(Vec3{1.0f, 1.0f, 1.0f}, Vec3{1.5f, 1.0f, 1.0f}, 0.25f));
    CHECK(!nearly_equal(Vec3{1.0f, 1.0f, 1.0f}, Vec3{1.0f, 1.0f, 0.5f}, 0.25f));
    CHECK(!nearly_equal(Vec3{nan_f32(), 0.0f, 0.0f}, Vec3{nan_f32(), 0.0f, 0.0f}, 1.0f));
}

TEST_CASE("world_axes_are_right_handed_with_view_forward_opposite_to_backward") {
    CHECK(cross(world_right, world_up) == world_backward);
    CHECK(cross(world_up, world_backward) == world_right);
    CHECK(cross(world_backward, world_right) == world_up);
    CHECK(view_forward == -world_backward);
    CHECK(world_up == Vec3{0.0f, 1.0f, 0.0f});
    CHECK(dot(world_right, world_up) == 0.0f);
}

TEST_CASE("pi_constants_match_the_decimal_expansion_to_their_own_precision") {
    CHECK(pi_f64 == 3.14159265358979323846);
    CHECK(pi_f32 == 3.14159265358979323846f);
}
