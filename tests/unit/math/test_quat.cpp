#include "cogitar/base/cpu.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/conventions.hpp"
#include "cogitar/math/mat3.hpp"
#include "cogitar/math/quat.hpp"
#include "cogitar/math/transcendental.hpp"
#include "cogitar/math/vec.hpp"
#include "vendor/core-math/f32/sincosf.h"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <limits>

using namespace hx;
using namespace hx::math;

// A permutation, changed subtraction sign or fused product can pass rotation-tolerance tests.
TEST_CASE("quat_product_keeps_the_unfused_component_bits") {
    using QBits = std::array<u32, 4>;
    constexpr Quat i{1, 0, 0, 0}, j{0, 1, 0, 0};
    static_assert((i * j) == Quat{0, 0, 1, 0});
    hx::test::MathRandom random(0x7b120u);
    const auto next = [&] { return random.next_f32_unit() * 2.0f - 1.0f; };
    const auto check = [](Quat a, Quat b) {
        const Quat product{a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                           a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                           a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
                           a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
        CHECK(std::bit_cast<QBits>(a * b) == std::bit_cast<QBits>(product));
    };
    check({-0.0f, 0, -0.0f, 1}, {0, -0.0f, -0x1p-149f, 0});
    {
        const cpu::ScopedFpExceptionMask exceptions;
        // Keep the subtracted x products at runtime: XOR would reverse their NaN signs.
        const volatile f32 nan = std::bit_cast<f32>(0x7fc12345u);
        const volatile f32 inf = std::numeric_limits<f32>::infinity();
        check({nan, 2, 3, 4}, {1, 2, 3, 4});
        check({inf, 2, 3, 4}, {0, 2, 0, 4});
    }
    for (int k = 0; k < 20000; ++k) {
        const Quat a = normalize(Quat{next(), next(), next(), next()});
        check(a, {next(), next(), next(), next()});
    }
}

TEST_CASE("axis_angle_preserves_separate_sine_and_cosine_bits") {
    const auto check = [](f32 angle) {
        const f32 half = angle * 0.5f;
        const Quat result = quat_from_axis_angle(Vec3{1, 0, 0}, angle);
        CAPTURE(angle);
        REQUIRE(std::bit_cast<u32>(result.x) == std::bit_cast<u32>(hx::math::sin(half)));
        REQUIRE(std::bit_cast<u32>(result.w) == std::bit_cast<u32>(hx::math::cos(half)));
    };
    for (i32 i = -131072; i <= 131072; ++i) {
        check(static_cast<f32>(i) * 0x1p-12f);
    }
    hx::test::MathRandom random_bits(0xa7319c4du);
    for (u32 sample = 0; sample < 65'536; ++sample) {
        const u32 word = random_bits.next_u32();
        // Random sign and full mantissa with exponent below 2^26 (biased exponent < 153).
        const u32 exponent = ((word >> 23u) & 0xffu) % 153u;
        const f32 half = std::bit_cast<f32>((word & 0x807fffffu) | (exponent << 23u));
        const CogitarSinCosF32 paired = hx_sincosf(half);
        CAPTURE(sample);
        CAPTURE(half);
        REQUIRE(std::bit_cast<u32>(paired.sine) == std::bit_cast<u32>(hx::math::sin(half)));
        REQUIRE(std::bit_cast<u32>(paired.cosine) == std::bit_cast<u32>(hx::math::cos(half)));
    }
    for (i32 i = -64; i <= 64; ++i) {
        const f32 angle = static_cast<f32>(i) * 0x1.921fb6p+1f;
        check(std::nextafter(angle, -std::numeric_limits<f32>::infinity()));
        check(angle);
        check(std::nextafter(angle, std::numeric_limits<f32>::infinity()));
    }
    constexpr f32 hard_halves[] = {
        0.0f, std::numeric_limits<f32>::denorm_min(), 0x1p-126f, 0x1p-11f,
        0x1.75b8a2p-1f, 0x1.4f0654p+0f, 0x1.2d97c8p+2f, 0x1.2d97c8p+3f,
        0x1.52144bp+3f, 0x1.33333p+13f, 0x1p+26f, 0x1.4555p+51f, 0x1.48a858p+54f,
        0x1.3170fp+63f, 0x1.2b9622p+67f,
    };
    for (f32 half : hard_halves) {
        check(2.0f * half);
        check(-2.0f * half);
    }
    check(std::numeric_limits<f32>::max());
    check(-std::numeric_limits<f32>::max());
    check(std::numeric_limits<f32>::infinity());
    check(-std::numeric_limits<f32>::infinity());
    check(std::bit_cast<f32>(u32{0x7fc12345}));
    check(std::bit_cast<f32>(u32{0x7f812345}));
}

TEST_CASE("axis_angle_preserves_invalid_exceptions_from_separate_trig_calls") {
    for (u32 bits : {0x7f800000u, 0xff800000u, 0x7fc12345u}) {
        const f32 angle = std::bit_cast<f32>(bits);
        const f32 half = angle * 0.5f;
        std::fenv_t saved{};
        REQUIRE(std::fegetenv(&saved) == 0);
        REQUIRE(std::feclearexcept(FE_INVALID) == 0);
        (void)hx::math::sin(half);
        (void)hx::math::cos(half);
        const int expected = std::fetestexcept(FE_INVALID);
        const int cleared = std::feclearexcept(FE_INVALID);
        const Quat result = quat_from_axis_angle(Vec3{1, 0, 0}, angle);
        const int actual = std::fetestexcept(FE_INVALID);
        const int restored = std::fesetenv(&saved);
        CHECK(std::isnan(result.w));
        CHECK(cleared == 0);
        CHECK(restored == 0);
        CHECK(actual == expected);
    }
}

namespace {

f32 uniform(hx::test::MathRandom& random, f32 low, f32 high) {
    return low + (high - low) * random.next_f32_unit();
}

Vec3 random_vec3(hx::test::MathRandom& random) {
    return {.x = uniform(random, -1.0f, 1.0f),
            .y = uniform(random, -1.0f, 1.0f),
            .z = uniform(random, -1.0f, 1.0f)};
}

Quat random_unit_quat(hx::test::MathRandom& random) {
    for (;;) {
        const Quat q{.x = uniform(random, -1.0f, 1.0f),
                     .y = uniform(random, -1.0f, 1.0f),
                     .z = uniform(random, -1.0f, 1.0f),
                     .w = uniform(random, -1.0f, 1.0f)};
        if (length(q) >= 0.1f) {
            return normalize(q);
        }
    }
}

bool quat_nearly_equal(Quat a, Quat b, f32 tolerance) {
    return nearly_equal(Vec4{.x = a.x, .y = a.y, .z = a.z, .w = a.w},
                        Vec4{.x = b.x, .y = b.y, .z = b.z, .w = b.w}, tolerance);
}

Quat negated(Quat q) {
    return {.x = -q.x, .y = -q.y, .z = -q.z, .w = -q.w};
}

// Use the independent Hamilton product as the reference.
struct Quat64 {
    f64 x, y, z, w;
};

Quat64 multiply64(Quat64 a, Quat64 b) {
    return {.x = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            .y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            .z = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
            .w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}

f64 dot64(Quat64 a, Quat64 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

Quat64 scale64(Quat64 q, f64 s) {
    return {.x = q.x * s, .y = q.y * s, .z = q.z * s, .w = q.w * s};
}

Quat64 add64(Quat64 a, Quat64 b) {
    return {.x = a.x + b.x, .y = a.y + b.y, .z = a.z + b.z, .w = a.w + b.w};
}

Quat64 neg64(Quat64 q) {
    return {.x = -q.x, .y = -q.y, .z = -q.z, .w = -q.w};
}

Quat64 normalize64(Quat64 q) {
    const f64 length_value =
        std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    return {.x = q.x / length_value,
            .y = q.y / length_value,
            .z = q.z / length_value,
            .w = q.w / length_value};
}

Quat64 slerp64_reference(Quat64 unit_a, Quat64 unit_b, f64 t) {
    Quat64 b = unit_b;
    f64 cos_omega = dot64(unit_a, b);
    if (cos_omega < 0.0) {
        b = neg64(b);
        cos_omega = -cos_omega;
    }
    cos_omega = std::clamp(cos_omega, -1.0, 1.0);
    const f64 omega = hx::math::acos(cos_omega);
    const f64 sin_omega = hx::math::sin(omega);
    const f64 weight_a = hx::math::sin((1.0 - t) * omega) / sin_omega;
    const f64 weight_b = hx::math::sin(t * omega) / sin_omega;
    return normalize64(add64(scale64(unit_a, weight_a), scale64(b, weight_b)));
}

bool is_finite64(Quat64 q) {
    return std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w);
}

// Kahan, "Mangled Angles", §12: 4*atan2(||q-ref||, ||q+ref||) on sign-aligned unit quaternions.
f64 rotation_angle_rad_kahan(Quat64 q, Quat64 ref) {
    if (dot64(q, ref) < 0.0) {
        q = neg64(q);
    }
    const f64 dmx = q.x - ref.x;
    const f64 dmy = q.y - ref.y;
    const f64 dmz = q.z - ref.z;
    const f64 dmw = q.w - ref.w;
    const f64 pmx = q.x + ref.x;
    const f64 pmy = q.y + ref.y;
    const f64 pmz = q.z + ref.z;
    const f64 pmw = q.w + ref.w;
    const f64 norm_minus = std::sqrt(dmx * dmx + dmy * dmy + dmz * dmz + dmw * dmw);
    const f64 norm_plus = std::sqrt(pmx * pmx + pmy * pmy + pmz * pmz + pmw * pmw);
    return 4.0 * std::atan2(norm_minus, norm_plus);
}

Quat64 to64(Quat q) {
    return {.x = static_cast<f64>(q.x),
            .y = static_cast<f64>(q.y),
            .z = static_cast<f64>(q.z),
            .w = static_cast<f64>(q.w)};
}

void hash_word(u64& hash, u32 word) {
    hash = (hash ^ word) * 1099511628211ull;
}

bool same_or_negated(Quat a, Quat b, f32 tolerance) {
    return quat_nearly_equal(a, b, tolerance) || quat_nearly_equal(a, negated(b), tolerance);
}

Quat64 sandwich64(Quat q, Vec3 v) {
    const Quat64 q64{.x = static_cast<f64>(q.x),
                     .y = static_cast<f64>(q.y),
                     .z = static_cast<f64>(q.z),
                     .w = static_cast<f64>(q.w)};
    const Quat64 conj{.x = -q64.x, .y = -q64.y, .z = -q64.z, .w = q64.w};
    const f64 norm_squared = q64.x * q64.x + q64.y * q64.y + q64.z * q64.z + q64.w * q64.w;
    const Quat64 pure{.x = static_cast<f64>(v.x),
                      .y = static_cast<f64>(v.y),
                      .z = static_cast<f64>(v.z),
                      .w = 0.0};
    const Quat64 r = multiply64(multiply64(q64, pure), conj);
    return {.x = r.x / norm_squared, .y = r.y / norm_squared, .z = r.z / norm_squared, .w = r.w};
}

bool within_relative(Vec3 actual, const Quat64& reference, f32 v_length, f32 relative_tolerance) {
    const f64 bound = static_cast<f64>(relative_tolerance) * static_cast<f64>(v_length);
    const f64 dx = static_cast<f64>(actual.x) - reference.x;
    const f64 dy = static_cast<f64>(actual.y) - reference.y;
    const f64 dz = static_cast<f64>(actual.z) - reference.z;
    return std::fabs(dx) <= bound && std::fabs(dy) <= bound &&
           std::fabs(dz) <= bound;
}

}

TEST_CASE("axis_angle_about_up_by_half_pi_turns_right_into_minus_z") {
    const Quat q = quat_from_axis_angle(world_up, pi_f32 / 2.0f);
    CHECK(nearly_equal(rotate(q, world_right), Vec3{0.0f, 0.0f, -1.0f}, 1e-6f));
}

TEST_CASE("axis_angle_about_backward_by_half_pi_maps_x_to_y") {
    const Quat q = quat_from_axis_angle(world_backward, pi_f32 / 2.0f);
    CHECK(nearly_equal(rotate(q, world_right), world_up, 1e-6f));
    CHECK(nearly_equal(rotate(q, world_up), Vec3{-1.0f, 0.0f, 0.0f}, 1e-6f));
}

TEST_CASE("axis_angle_of_zero_is_the_identity_and_rotation_leaves_the_axis_fixed") {
    CHECK(quat_nearly_equal(quat_from_axis_angle(world_up, 0.0f), quat_identity, 1e-7f));
    const Quat q = quat_from_axis_angle(world_up, 1.0f);
    CHECK(nearly_equal(rotate(q, world_up), world_up, 1e-6f));
}

TEST_CASE("axis_angle_of_pi_gives_a_pure_quaternion_with_w_near_zero") {
    const Quat q = quat_from_axis_angle(world_right, pi_f32);
    CHECK(std::fabs(q.x - 1.0f) <= 1e-6f);
    CHECK(std::fabs(q.w) <= 1e-6f);
}

#if HX_ASSERT_LEVEL >= 1 && defined(HX_POSIX)
TEST_CASE("axis_angle_traps_when_the_axis_is_not_unit_length") {
    using hx::test::child_rejects;
    CHECK(child_rejects([] {
        const f32 two = 2.0f;
        [[maybe_unused]] const Quat q = quat_from_axis_angle(Vec3{0.0f, 0.0f, two}, 1.0f);
    }));
    CHECK(child_rejects([] {
        const f32 zero = 0.0f;
        [[maybe_unused]] const Quat q = quat_from_axis_angle(Vec3{zero, zero, zero}, 1.0f);
    }));
}
#endif

TEST_CASE("inverse_of_a_non_unit_quaternion_is_conjugate_over_squared_length") {
    CHECK(inverse(Quat{0.0f, 0.0f, 0.0f, 2.0f}) == Quat{0.0f, 0.0f, 0.0f, 0.5f});
}

TEST_CASE("identity_quaternion_rotates_a_vector_to_itself_exactly") {
    const Vec3 v{.x = 1.5f, .y = -2.0f, .z = 0.25f};
    CHECK(rotate(quat_identity, v) == v);
}

TEST_CASE("rotate_agrees_with_the_matrix_and_the_f64_sandwich_within_1e-6_relative") {
    // Allow for a dozen float roundings relative to vector length.
    hx::test::MathRandom random(0x5eed2001);
    u32 bad_matrix = 0;
    u32 bad_reference = 0;
    u32 bad_matrix_reference = 0;
    for (int i = 0; i < 100000; ++i) {
        const Quat q = random_unit_quat(random);
        const Vec3 v = random_vec3(random);
        const f32 v_length = length(v);
        const Vec3 direct = rotate(q, v);
        const Vec3 through_matrix = transform_vector(mat3x4_from_rotation(q), v);
        const Quat64 reference = sandwich64(q, v);
        if (!nearly_equal(direct, through_matrix, 1e-6f * v_length)) {
            ++bad_matrix;
        }
        if (!within_relative(direct, reference, v_length, 1e-6f)) {
            ++bad_reference;
        }
        if (!within_relative(through_matrix, reference, v_length, 1e-6f)) {
            ++bad_matrix_reference;
        }
    }
    CHECK(bad_matrix == 0);
    CHECK(bad_reference == 0);
    CHECK(bad_matrix_reference == 0);
}

TEST_CASE(
    "quaternion_times_its_conjugate_is_the_identity_within_1e-6_for_random_unit_quaternions") {
    // Float norm error of a normalised quaternion is a few 2^-24, below 1e-6.
    hx::test::MathRandom random(0x5eed2002);
    u32 bad = 0;
    for (int i = 0; i < 100000; ++i) {
        const Quat q = random_unit_quat(random);
        if (!quat_nearly_equal(q * conjugate(q), quat_identity, 1e-6f)) {
            ++bad;
        }
    }
    CHECK(bad == 0);
}

TEST_CASE("product_of_unit_quaternions_has_length_one_within_1e-6") {
    hx::test::MathRandom random(0x5eed2003);
    u32 bad = 0;
    for (int i = 0; i < 100000; ++i) {
        const Quat a = random_unit_quat(random);
        const Quat b = random_unit_quat(random);
        if (std::fabs(length(a * b) - 1.0f) > 1e-6f) {
            ++bad;
        }
    }
    CHECK(bad == 0);
}

TEST_CASE("product_applies_the_right_operand_first_within_1e-6") {
    hx::test::MathRandom random(0x5eed2004);
    u32 bad = 0;
    for (int i = 0; i < 10000; ++i) {
        const Quat a = random_unit_quat(random);
        const Quat b = random_unit_quat(random);
        const Vec3 v = random_vec3(random);
        if (!nearly_equal(rotate(a * b, v), rotate(a, rotate(b, v)), 1e-6f * length(v))) {
            ++bad;
        }
    }
    CHECK(bad == 0);
}

TEST_CASE("product_order_matters_for_rotations_about_different_axes") {
    // Quarter turns about two axes do not commute, which exposes a swapped operand order.
    const Quat about_x = quat_from_axis_angle(world_right, pi_f32 / 2.0f);
    const Quat about_z = quat_from_axis_angle(world_backward, pi_f32 / 2.0f);
    CHECK(nearly_equal(rotate(about_z * about_x, world_up), world_backward, 1e-6f));
    CHECK(nearly_equal(rotate(about_x * about_z, world_up), Vec3{-1.0f, 0.0f, 0.0f}, 1e-6f));
}

TEST_CASE("inverse_composes_to_the_identity") {
    hx::test::MathRandom random(0x5eed2005);
    const Quat q = random_unit_quat(random);
    CHECK(quat_nearly_equal(q * inverse(q), quat_identity, 1e-6f));
}

#if HX_ASSERT_LEVEL >= 1 && defined(HX_POSIX)
TEST_CASE("quat_inverse_and_normalize_trap_on_zero") {
    using hx::test::child_rejects;
    CHECK(child_rejects([] {
        const f32 zero = 0.0f;
        [[maybe_unused]] const Quat r = inverse(Quat{zero, zero, zero, zero});
    }));
    CHECK(child_rejects([] {
        const f32 zero = 0.0f;
        [[maybe_unused]] const Quat r = normalize(Quat{zero, zero, zero, zero});
    }));
}
#endif

TEST_CASE("nlerp_of_a_quaternion_and_its_negation_takes_the_short_way_and_equals_a_up_to_sign") {
    hx::test::MathRandom random(0x5eed2006);
    for (int i = 0; i < 1000; ++i) {
        const Quat a = random_unit_quat(random);
        const Quat result = nlerp(a, negated(a), 0.5f);
        const bool same = quat_nearly_equal(result, a, 1e-6f);
        const bool flipped = quat_nearly_equal(result, negated(a), 1e-6f);
        CHECK((same || flipped));
        CHECK(std::fabs(length(result) - 1.0f) <= 1e-6f);
    }
}

TEST_CASE("nlerp_flips_the_second_operand_into_the_hemisphere_of_the_first") {
    const Quat b{.x = 0.0f, .y = -0.6f, .z = 0.0f, .w = -0.8f};
    CHECK(quat_nearly_equal(nlerp(quat_identity, b, 1.0f), Quat{0.0f, 0.6f, 0.0f, 0.8f}, 1e-6f));
    CHECK(quat_nearly_equal(nlerp(quat_identity, b, 0.0f), quat_identity, 1e-6f));
}

TEST_CASE("quat_is_finite_is_false_for_nan_or_inf_in_any_component") {
    CHECK(is_finite(quat_identity));
    CHECK(!is_finite(Quat{std::numeric_limits<hx::f32>::quiet_NaN(), 0.0f, 0.0f, 1.0f}));
    CHECK(!is_finite(Quat{0.0f, 0.0f, 0.0f, std::numeric_limits<hx::f32>::infinity()}));
}

TEST_CASE("quat_dot_and_length_match_hand_values") {
    const Quat a{.x = 1.0f, .y = 2.0f, .z = 2.0f, .w = 4.0f};
    CHECK(dot(a, a) == 25.0f);
    CHECK(length(a) == 5.0f);
    CHECK(conjugate(a) == Quat{-1.0f, -2.0f, -2.0f, 4.0f});
}

TEST_CASE("slerp_at_zero_and_one_matches_endpoint_rotations") {
    const Quat a = quat_from_axis_angle(world_up, 0.25f);
    const Quat b = quat_from_axis_angle(world_right, 0.75f);
    CHECK(quat_nearly_equal(slerp(a, b, 0.0f), a, 1e-6f));
    CHECK(quat_nearly_equal(slerp(a, b, 1.0f), b, 1e-6f));
}

TEST_CASE("slerp_with_identical_inputs_returns_that_quaternion") {
    const Quat a = quat_from_axis_angle(world_backward, 0.4f);
    CHECK(slerp(a, a, 0.37f) == a);
}

TEST_CASE("slerp_with_negated_pair_follows_the_shortest_arc") {
    const Quat a = quat_from_axis_angle(world_up, 0.5f);
    for (f32 t : {0.0f, 0.25f, 0.5f, 1.0f}) {
        CHECK(quat_nearly_equal(slerp(a, negated(a), t), a, 1e-6f));
    }
}

TEST_CASE("slerp_uses_normalized_lerp_below_the_near_parallel_threshold") {
    const f32 delta_inside = 0.02f;
    const Quat a = quat_identity;
    const Quat b = quat_from_axis_angle(world_up, delta_inside);
    const f32 one_minus_dot = 1.0f - dot(a, b);
    CHECK(one_minus_dot < slerp_near_parallel_one_minus_dot);
    CHECK(quat_nearly_equal(slerp(a, b, 0.5f), nlerp(a, b, 0.5f), 1e-6f));
}

TEST_CASE("slerp_uses_the_ratio_path_above_the_near_parallel_threshold") {
    const f32 delta_outside = 1.0f;
    const Quat a = quat_identity;
    const Quat b = quat_from_axis_angle(world_up, delta_outside);
    const f32 one_minus_dot = 1.0f - dot(a, b);
    CHECK(one_minus_dot > slerp_near_parallel_one_minus_dot);
    const Quat along_slerp = slerp(a, b, 0.5f);
    CHECK(std::fabs(length(along_slerp) - 1.0f) <= 1e-6f);
    const f32 half_angle_from_start =
        2.0f * hx::math::acos(std::clamp(std::fabs(dot(a, along_slerp)), 0.0f, 1.0f));
    CHECK(half_angle_from_start >= 0.45f * delta_outside);
}

TEST_CASE("slerp_of_orthogonal_unit_quaternions_is_finite_and_unit_length") {
    const Quat a = quat_identity;
    const Quat b = quat_from_axis_angle(world_right, pi_f32);
    CHECK(std::fabs(dot(a, b)) <= 1e-6f);
    const Quat mid = slerp(a, b, 0.5f);
    CHECK(std::fabs(length(mid) - 1.0f) <= 1e-6f);
    CHECK(is_finite(mid));
}

TEST_CASE("slerp_off_midpoint_matches_f64_reference_on_both_sides_of_the_near_parallel_gate") {
    const f32 t = 0.37f;
    const Quat a = quat_identity;
    const Quat b_inside = quat_from_axis_angle(world_up, 0.02f);
    const Quat b_outside = quat_from_axis_angle(world_up, 1.0f);
    CHECK(1.0f - dot(a, b_inside) < slerp_near_parallel_one_minus_dot);
    CHECK(1.0f - dot(a, b_outside) > slerp_near_parallel_one_minus_dot);
    for (Quat b : {b_inside, b_outside}) {
        const Quat64 ref = slerp64_reference(to64(a), to64(b), static_cast<f64>(t));
        const Quat actual = slerp(a, b, t);
        CHECK(std::isfinite(rotation_angle_rad_kahan(normalize64(to64(actual)), ref)));
        CHECK(rotation_angle_rad_kahan(normalize64(to64(actual)), ref) <= 8.0e-7);
    }
}

TEST_CASE("slerp_angle_and_unit_norm_error_over_random_unit_inputs_stay_at_measured_figures") {
    hx::test::MathRandom random(0x5eed3003);
    f64 worst_angle_rad = 0.0;
    f64 worst_norm_error = 0.0;
    for (int i = 0; i < 100000; ++i) {
        const Quat a = random_unit_quat(random);
        const Quat b = random_unit_quat(random);
        const f32 t = uniform(random, 0.0f, 1.0f);
        const Quat64 ref = slerp64_reference(to64(a), to64(b), static_cast<f64>(t));
        const Quat actual = slerp(a, b, t);
        Quat64 q = normalize64(to64(actual));
        if (!is_finite64(q) || !is_finite64(ref)) {
            continue;
        }
        const f64 angle = rotation_angle_rad_kahan(q, ref);
        if (!std::isfinite(angle)) {
            continue;
        }
        worst_angle_rad = std::fmax(worst_angle_rad, angle);
        worst_norm_error =
            std::fmax(worst_norm_error, std::fabs(static_cast<f64>(length(actual)) - 1.0));
    }
    std::printf("slerp sampled worst angle %.6e rad, unit-norm error %.6e\n", worst_angle_rad,
                worst_norm_error);
    // Headroom above ~3.2e-7 rad vs always-ratio f64 reference; bounds f32 Cogitar trig + rounding.
    CHECK(worst_angle_rad <= 8.0e-7);
    CHECK(worst_norm_error <= 1.0e-6);
}

TEST_CASE("slerp_replays_the_libcogitar_digest_for_cross_machine_determinism") {
    hx::test::MathRandom random(0x5eed3001);
    u64 cogitar_hash = 14695981039346656037ull;
    for (int i = 0; i < 4096; ++i) {
        const Quat a = random_unit_quat(random);
        const Quat b = random_unit_quat(random);
        const f32 t = uniform(random, 0.0f, 1.0f);
        const Quat actual = slerp(a, b, t);
        for (u32 word : std::bit_cast<std::array<u32, 4>>(actual)) {
            hash_word(cogitar_hash, word);
        }
    }
    CHECK(cogitar_hash == 0x31fd624678667582ull);
}

TEST_CASE("quat_from_mat3x4_inverts_mat3x4_from_rotation_for_random_unit_quaternions") {
    hx::test::MathRandom random(0x5eed3004);
    u32 bad = 0;
    for (int i = 0; i < 100000; ++i) {
        const Quat q = random_unit_quat(random);
        const Quat recovered = quat_from_mat3x4(mat3x4_from_rotation(q));
        if (!same_or_negated(recovered, q, 1e-5f) ||
            !same_or_negated(quat_from_mat3(mat3_from_rotation(q)), q, 1e-5f)) {
            ++bad;
        }
    }
    CHECK(bad == 0);
}

TEST_CASE("quat_from_mat3x4_recover_rotation_column_that_prefer_each_branch") {
    const Quat about_x = quat_from_axis_angle(world_right, 1.1f);
    const Quat about_y = quat_from_axis_angle(world_up, 1.2f);
    const Quat about_z = quat_from_axis_angle(world_backward, 1.3f);
    const Quat about_w = quat_identity;
    CHECK(same_or_negated(quat_from_mat3x4(mat3x4_from_rotation(about_x)), about_x, 1e-5f));
    CHECK(same_or_negated(quat_from_mat3x4(mat3x4_from_rotation(about_y)), about_y, 1e-5f));
    CHECK(same_or_negated(quat_from_mat3x4(mat3x4_from_rotation(about_z)), about_z, 1e-5f));
    CHECK(same_or_negated(quat_from_mat3x4(mat3x4_from_rotation(about_w)), about_w, 1e-5f));
    for (const auto q : {about_x, about_y, about_z, about_w}) {
        CHECK(same_or_negated(quat_from_mat3(mat3_from_rotation(q)), q, 1e-5f));
    }
}

TEST_CASE("quat_from_mat3x4_accepts_mat3x4_from_rotation_for_near_unit_axis_at_pi") {
    // Regression for e49d7b6: column length 3.6e-5 from this quaternion tripped unit_axis_tolerance.
    const Quat q = quat_from_axis_angle(Vec3{0.999991f, 0.0f, 0.0f}, pi_f32);
    const Mat3x4 m = mat3x4_from_rotation(q);
    CHECK(same_or_negated(quat_from_mat3x4(m), q, 1e-5f));
    CHECK(same_or_negated(quat_from_mat3(mat3_from_rotation(q)), q, 1e-5f));
}

TEST_CASE("quat_from_mat3x4_recovers_hand_built_rotation_matrices_up_to_sign") {
    const Mat3x4 quarter_x{{world_right, world_backward, -world_up, Vec3{}}};
    const Quat expect_qx = quat_from_axis_angle(world_right, pi_f32 / 2.0f);
    CHECK(same_or_negated(quat_from_mat3x4(quarter_x), expect_qx, 1e-6f));

    const Mat3x4 half_x{{world_right, Vec3{0.0f, -1.0f, 0.0f}, Vec3{0.0f, 0.0f, -1.0f}, Vec3{}}};
    const Quat expect_hx = quat_from_axis_angle(world_right, pi_f32);
    CHECK(same_or_negated(quat_from_mat3x4(half_x), expect_hx, 1e-6f));

    const Mat3x4 half_y{{Vec3{-1.0f, 0.0f, 0.0f}, world_up, Vec3{0.0f, 0.0f, -1.0f}, Vec3{}}};
    const Quat expect_hy = quat_from_axis_angle(world_up, pi_f32);
    CHECK(same_or_negated(quat_from_mat3x4(half_y), expect_hy, 1e-6f));

    const Mat3x4 half_z{{Vec3{-1.0f, 0.0f, 0.0f}, Vec3{0.0f, -1.0f, 0.0f}, world_backward, Vec3{}}};
    const Quat expect_hz = quat_from_axis_angle(world_backward, pi_f32);
    CHECK(same_or_negated(quat_from_mat3x4(half_z), expect_hz, 1e-6f));
    CHECK(same_or_negated(quat_from_mat3(linear(quarter_x)), expect_qx, 1e-6f));
    CHECK(same_or_negated(quat_from_mat3(linear(half_x)), expect_hx, 1e-6f));
    CHECK(same_or_negated(quat_from_mat3(linear(half_y)), expect_hy, 1e-6f));
    CHECK(same_or_negated(quat_from_mat3(linear(half_z)), expect_hz, 1e-6f));

    const Vec3 mixed_axis = normalize(Vec3{1.0f, 1.0f, 1.0f});
    const Quat expect_mixed = quat_from_axis_angle(mixed_axis, pi_f32);
    CHECK(same_or_negated(quat_from_mat3(mat3_from_rotation(expect_mixed)), expect_mixed, 1e-5f));
    CHECK(same_or_negated(quat_from_mat3x4(mat3x4_from_rotation(expect_mixed)), expect_mixed,
                          1e-5f));
}

#if HX_ASSERT_LEVEL >= 1 && defined(HX_POSIX)
TEST_CASE("slerp_traps_on_non_unit_inputs") {
    using hx::test::child_rejects;
    CHECK(child_rejects([] {
        const Quat a = quat_from_axis_angle(world_up, 0.1f);
        const f32 two = 2.0f;
        [[maybe_unused]] const Quat r = slerp(a, Quat{two, 0.0f, 0.0f, 0.0f}, 0.5f);
    }));
}

TEST_CASE("slerp_traps_on_t_outside_the_unit_interval") {
    using hx::test::child_rejects;
    CHECK(child_rejects([] {
        const Quat a = quat_identity;
        const Quat b = quat_from_axis_angle(world_up, 0.5f);
        const f32 bad = std::numeric_limits<f32>::max();
        [[maybe_unused]] const Quat r = slerp(a, b, bad);
    }));
}
#endif
