#include "cogitar/base/types.hpp"
#include "cogitar/math/conventions.hpp"
#include "cogitar/math/mat3x4.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/quat.hpp"
#include "cogitar/math/vec.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"
#include "sample_random.hpp"

#include <cmath>
#include <limits>

#include <array>
#include <bit>

using namespace hx;
using namespace hx::math;

namespace {

f32 uniform(hx::test::MathRandom& random, f32 low, f32 high) {
    return low + (high - low) * random.next_f32_unit();
}

f32 abs_f32(f32 value) {
    return std::fabs(value);
}

f32 component(Vec3 v, u32 index) {
    return index == 0 ? v.x : (index == 1 ? v.y : v.z);
}

void set_component(Vec4& v, u32 index, f32 value) {
    const std::array<f32*, 4> parts = {&v.x, &v.y, &v.z, &v.w};
    *parts[index] = value;
}

Vec3 random_vec3(hx::test::MathRandom& random, f32 half_range) {
    return {.x = uniform(random, -half_range, half_range),
            .y = uniform(random, -half_range, half_range),
            .z = uniform(random, -half_range, half_range)};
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

Mat3x4 random_trs(hx::test::MathRandom& random) {
    const Vec3 scale{.x = uniform(random, 0.5f, 2.0f),
                     .y = uniform(random, 0.5f, 2.0f),
                     .z = uniform(random, 0.5f, 2.0f)};
    return mat3x4_from_trs(random_vec3(random, 10.0f), random_unit_quat(random), scale);
}

Mat4x4 random_diagonally_dominant(hx::test::MathRandom& random) {
    Mat4x4 m{};
    for (u32 row = 0; row < 4; ++row) {
        f32 off_diagonal_sum = 0.0f;
        for (u32 column = 0; column < 4; ++column) {
            if (column == row) {
                continue;
            }
            const f32 value = uniform(random, -1.0f, 1.0f);
            set_component(m.columns[column], row, value);
            off_diagonal_sum += abs_f32(value);
        }
        const f32 sign = (random.next_u32() & 1u) != 0 ? 1.0f : -1.0f;
        set_component(m.columns[row], row,
                      sign * (2.0f * off_diagonal_sum + 0.5f + random.next_f32_unit()));
    }
    return m;
}

f32 largest_element(const Mat3x4& m) {
    f32 largest = 0.0f;
    for (const Vec3& column : m.columns) {
        for (u32 row = 0; row < 3; ++row) {
            const f32 value = abs_f32(component(column, row));
            largest = value > largest ? value : largest;
        }
    }
    return largest;
}

f32 largest_element(const Mat4x4& m) {
    f32 largest = 0.0f;
    for (u32 row = 0; row < 4; ++row) {
        for (u32 column = 0; column < 4; ++column) {
            const f32 value = abs_f32(element(m, row, column));
            largest = value > largest ? value : largest;
        }
    }
    return largest;
}

using Words = std::array<u32, 16>;

[[nodiscard]] constexpr Mat4x4 transpose_expected_from_elements(const Mat4x4& input) noexcept {
    Mat4x4 out{};
    for (u32 column = 0; column < 4; ++column) {
        out.columns[column] = Vec4{element(input, column, 0), element(input, column, 1),
                                   element(input, column, 2), element(input, column, 3)};
    }
    return out;
}

using Vec4Words = std::array<u32, 4>;

[[nodiscard]] constexpr Vec4 mat4_times_vec4_expected_from_elements(const Mat4x4& m,
                                                                     Vec4 v) noexcept {
    return Vec4{element(m, 0, 0) * v.x + element(m, 0, 1) * v.y + element(m, 0, 2) * v.z +
                    element(m, 0, 3) * v.w,
                element(m, 1, 0) * v.x + element(m, 1, 1) * v.y + element(m, 1, 2) * v.z +
                    element(m, 1, 3) * v.w,
                element(m, 2, 0) * v.x + element(m, 2, 1) * v.y + element(m, 2, 2) * v.z +
                    element(m, 2, 3) * v.w,
                element(m, 3, 0) * v.x + element(m, 3, 1) * v.y + element(m, 3, 2) * v.z +
                    element(m, 3, 3) * v.w};
}

static_assert((mat4x4_identity * Vec4{1.0f, 2.0f, 3.0f, 4.0f}) ==
              Vec4{1.0f, 2.0f, 3.0f, 4.0f});
static_assert((Mat4x4{{{.x = 1, .y = 0, .z = 0, .w = 0},
                       {.x = 0, .y = 1, .z = 0, .w = 0},
                       {.x = 0, .y = 0, .z = 1, .w = 0},
                       {.x = 1, .y = 2, .z = 3, .w = 1}}} *
               Vec4{0.0f, 0.0f, 0.0f, 1.0f}) == Vec4{1.0f, 2.0f, 3.0f, 1.0f});


Mat4x4 sequential_matrix() {
    return Mat4x4{{{.x = 1, .y = 2, .z = 3, .w = 4},
                   {.x = 5, .y = 6, .z = 7, .w = 8},
                   {.x = 9, .y = 10, .z = 11, .w = 12},
                   {.x = 13, .y = 14, .z = 15, .w = 16}}};
}

}

TEST_CASE("element_reads_row_r_of_column_c_in_column_major_storage") {
    const Mat4x4 m = sequential_matrix();
    CHECK(element(m, 0, 0) == 1.0f);
    CHECK(element(m, 3, 0) == 4.0f);
    CHECK(element(m, 0, 1) == 5.0f);
    CHECK(element(m, 1, 2) == 10.0f);
    CHECK(element(m, 3, 3) == 16.0f);
}

#if HX_ASSERT_LEVEL >= 1 && defined(HX_POSIX)
TEST_CASE("element_traps_when_row_or_column_is_four_or_more") {
    using hx::test::child_rejects;
    CHECK(child_rejects([] {
        const u32 four = 4;
        [[maybe_unused]] const f32 v = element(sequential_matrix(), four, 0);
    }));
    CHECK(child_rejects([] {
        const u32 four = 4;
        [[maybe_unused]] const f32 v = element(sequential_matrix(), 0, four);
    }));
}
#endif

TEST_CASE("transpose_swaps_rows_and_columns_and_is_an_exact_involution") {
    const Mat4x4 m = sequential_matrix();
    const Mat4x4 t = transpose(m);
    const Mat4x4 tt = transpose(t);
    u32 bad_swap = 0;
    u32 bad_involution = 0;
    for (u32 row = 0; row < 4; ++row) {
        for (u32 column = 0; column < 4; ++column) {
            bad_swap += element(t, row, column) == element(m, column, row) ? 0u : 1u;
            bad_involution += element(tt, row, column) == element(m, row, column) ? 0u : 1u;
        }
    }
    CHECK(bad_swap == 0);
    CHECK(bad_involution == 0);
}

TEST_CASE("transpose_of_transpose_is_exact_for_random_matrices") {
    hx::test::MathRandom random(0x5eed3001);
    u32 bad = 0;
    for (int i = 0; i < 1000; ++i) {
        const Mat4x4 m = random_diagonally_dominant(random);
        const Mat4x4 tt = transpose(transpose(m));
        for (u32 row = 0; row < 4; ++row) {
            for (u32 column = 0; column < 4; ++column) {
                bad += element(tt, row, column) == element(m, row, column) ? 0u : 1u;
            }
        }
    }
    CHECK(bad == 0);
}

TEST_CASE("transpose_matches_element_formula_reference_for_random_matrices") {
    hx::test::MathRandom random(0x6eed4002);
    for (int i = 0; i < 2048; ++i) {
        const Mat4x4 m = random_diagonally_dominant(random);
        const Mat4x4 expected = transpose_expected_from_elements(m);
        CHECK(std::bit_cast<Words>(transpose(m)) == std::bit_cast<Words>(expected));
    }
}

TEST_CASE("transpose_keeps_signed_zero_subnormal_and_cancellation_bits") {
    constexpr f32 tiny = std::numeric_limits<f32>::denorm_min();
    constexpr Mat4x4 input{{{tiny, -tiny, 0.0f, -0.0f},
                            {0.0f, -0.0f, -0.0f, tiny},
                            {-0.0f, 0.0f, tiny, -tiny},
                            {0.0f, tiny, -tiny, -0.0f}}};
    constexpr Mat4x4 expected = transpose_expected_from_elements(input);
    CHECK(std::bit_cast<Words>(transpose(input)) == std::bit_cast<Words>(expected));
    constexpr Mat4x4 cancel{{{1.0f, 0.0f, 2.0f, -1.0f},
                             {2.0f, -1.0f, 1.0f, 0.0f},
                             {3.0f, 2.0f, 0.0f, 1.0f},
                             {4.0f, 1.0f, -2.0f, 2.0f}}};
    constexpr Mat4x4 cancel_expected = transpose_expected_from_elements(cancel);
    CHECK(std::bit_cast<Words>(transpose(cancel)) == std::bit_cast<Words>(cancel_expected));
}

TEST_CASE("mat4_times_vec4_matches_element_formula_reference_for_random_inputs") {
    hx::test::MathRandom random(0x7eed5003);
    for (int i = 0; i < 2048; ++i) {
        const Mat4x4 m = random_diagonally_dominant(random);
        const Vec4 v = Vec4{.x = uniform(random, -1.0f, 1.0f),
                            .y = uniform(random, -1.0f, 1.0f),
                            .z = uniform(random, -1.0f, 1.0f),
                            .w = uniform(random, -1.0f, 1.0f)};
        const Vec4 expected = mat4_times_vec4_expected_from_elements(m, v);
        CHECK(std::bit_cast<Vec4Words>(m * v) == std::bit_cast<Vec4Words>(expected));
    }
}

TEST_CASE("mat4_times_vec4_keeps_signed_zero_bits") {
    constexpr Mat4x4 m{{{1.0f, 0.0f, 0.0f, -0.0f},
                       {0.0f, -0.0f, 0.0f, 0.0f},
                       {0.0f, 0.0f, 1.0f, -0.0f},
                       {0.0f, 0.0f, 0.0f, 1.0f}}};
    constexpr Vec4 v{0.0f, -0.0f, 1.0f, -0.0f};
    constexpr Vec4 expected = mat4_times_vec4_expected_from_elements(m, v);
    CHECK(std::bit_cast<Vec4Words>(m * v) == std::bit_cast<Vec4Words>(expected));
}

TEST_CASE("extend_puts_0_0_0_1_in_the_last_row_and_keeps_the_rest") {
    const Mat3x4 m{{{.x = 1, .y = 2, .z = 3},
                    {.x = 4, .y = 5, .z = 6},
                    {.x = 7, .y = 8, .z = 9},
                    {.x = 10, .y = 11, .z = 12}}};
    const Mat4x4 e = extend(m);
    for (u32 column = 0; column < 3; ++column) {
        CHECK(element(e, 3, column) == 0.0f);
    }
    CHECK(element(e, 3, 3) == 1.0f);
    CHECK(element(e, 0, 0) == 1.0f);
    CHECK(element(e, 1, 2) == 8.0f);
    CHECK(element(e, 2, 3) == 12.0f);
}

TEST_CASE("mat4x4_times_vec4_and_identity_give_exact_results") {
    const Mat4x4 m = sequential_matrix();
    CHECK(m * Vec4{1.0f, 0.0f, -1.0f, 2.0f} ==
          Vec4{1 - 9 + 26, 2 - 10 + 28, 3 - 11 + 30, 4 - 12 + 32});
    const Vec4 v{.x = 1.5f, .y = -2.0f, .z = 0.25f, .w = 4.0f};
    CHECK(mat4x4_identity * v == v);
}

TEST_CASE("mat4x4_product_applies_the_right_matrix_first") {
    const Mat4x4 scale = Mat4x4{{{.x = 2, .y = 0, .z = 0, .w = 0},
                                 {.x = 0, .y = 2, .z = 0, .w = 0},
                                 {.x = 0, .y = 0, .z = 2, .w = 0},
                                 {.x = 0, .y = 0, .z = 0, .w = 1}}};
    const Mat4x4 translate = Mat4x4{{{.x = 1, .y = 0, .z = 0, .w = 0},
                                     {.x = 0, .y = 1, .z = 0, .w = 0},
                                     {.x = 0, .y = 0, .z = 1, .w = 0},
                                     {.x = 1, .y = 2, .z = 3, .w = 1}}};
    const Vec4 origin{.x = 0.0f, .y = 0.0f, .z = 0.0f, .w = 1.0f};
    CHECK(scale * translate * origin == Vec4{2.0f, 4.0f, 6.0f, 1.0f});
    CHECK(translate * scale * origin == Vec4{1.0f, 2.0f, 3.0f, 1.0f});
}

TEST_CASE("transform_point_adds_translation_and_transform_vector_does_not") {
    const Mat3x4 m{{{.x = 1, .y = 0, .z = 0},
                    {.x = 0, .y = 1, .z = 0},
                    {.x = 0, .y = 0, .z = 1},
                    {.x = 1, .y = 2, .z = 3}}};
    CHECK(transform_point(m, Vec3{4.0f, 5.0f, 6.0f}) == Vec3{5.0f, 7.0f, 9.0f});
    CHECK(transform_vector(m, Vec3{4.0f, 5.0f, 6.0f}) == Vec3{4.0f, 5.0f, 6.0f});
}

TEST_CASE("mat3x4_from_trs_with_identity_rotation_scales_then_translates_exactly") {
    const Mat3x4 m = mat3x4_from_trs(Vec3{.x = 1.0f, .y = 1.0f, .z = 1.0f}, quat_identity,
                                     Vec3{.x = 2.0f, .y = 3.0f, .z = 4.0f});
    CHECK(transform_point(m, Vec3{1.0f, 1.0f, 1.0f}) == Vec3{3.0f, 4.0f, 5.0f});
    CHECK(m.columns[3] == Vec3{1.0f, 1.0f, 1.0f});
}

TEST_CASE("mat3x4_from_trs_applies_scale_before_rotation_within_1e-6") {
    const Quat quarter_turn = quat_from_axis_angle(world_up, pi_f32 / 2.0f);
    const Mat3x4 m = mat3x4_from_trs(Vec3{.x = 0.0f, .y = 0.0f, .z = 0.0f}, quarter_turn,
                                     Vec3{.x = 2.0f, .y = 1.0f, .z = 1.0f});
    CHECK(nearly_equal(transform_point(m, world_right), Vec3{0.0f, 0.0f, -2.0f}, 1e-6f));
    CHECK(nearly_equal(transform_point(m, world_backward), Vec3{1.0f, 0.0f, 0.0f}, 1e-6f));
}

TEST_CASE("mat3x4_from_rotation_about_up_by_half_pi_maps_right_to_minus_z_within_1e-6") {
    const Mat3x4 m = mat3x4_from_rotation(quat_from_axis_angle(world_up, pi_f32 / 2.0f));
    CHECK(nearly_equal(transform_vector(m, world_right), Vec3{0.0f, 0.0f, -1.0f}, 1e-6f));
    CHECK(m.columns[3] == Vec3{0.0f, 0.0f, 0.0f});
}

TEST_CASE("determinant_of_a_power_of_two_diagonal_equals_the_product_exactly") {
    const Mat3x4 m3{{{.x = 2, .y = 0, .z = 0},
                     {.x = 0, .y = 4, .z = 0},
                     {.x = 0, .y = 0, .z = 0.5f},
                     {.x = 7, .y = 8, .z = 9}}};
    CHECK(determinant(m3) == 4.0f);
    const Mat4x4 m4{{{.x = 2, .y = 0, .z = 0, .w = 0},
                     {.x = 0, .y = -4, .z = 0, .w = 0},
                     {.x = 0, .y = 0, .z = 0.5f, .w = 0},
                     {.x = 0, .y = 0, .z = 0, .w = 8}}};
    CHECK(determinant(m4) == -32.0f);
    CHECK(determinant(mat4x4_identity) == 1.0f);
}

TEST_CASE("inverse_of_a_power_of_two_scale_and_translate_is_exact") {
    const Mat3x4 m{{{.x = 2, .y = 0, .z = 0},
                    {.x = 0, .y = 4, .z = 0},
                    {.x = 0, .y = 0, .z = 0.5f},
                    {.x = 1, .y = 2, .z = 3}}};
    const Mat3x4 inv = inverse(m);
    CHECK(inv.columns[0] == Vec3{0.5f, 0.0f, 0.0f});
    CHECK(inv.columns[1] == Vec3{0.0f, 0.25f, 0.0f});
    CHECK(inv.columns[2] == Vec3{0.0f, 0.0f, 2.0f});
    CHECK(inv.columns[3] == Vec3{-0.5f, -0.5f, -6.0f});

    const Mat4x4 m4{{{.x = 2, .y = 0, .z = 0, .w = 0},
                     {.x = 0, .y = 4, .z = 0, .w = 0},
                     {.x = 0, .y = 0, .z = 0.5f, .w = 0},
                     {.x = 0, .y = 0, .z = 0, .w = 8}}};
    const Mat4x4 inv4 = inverse(m4);
    CHECK(element(inv4, 0, 0) == 0.5f);
    CHECK(element(inv4, 1, 1) == 0.25f);
    CHECK(element(inv4, 2, 2) == 2.0f);
    CHECK(element(inv4, 3, 3) == 0.125f);
    CHECK(element(inv4, 0, 1) == 0.0f);
}

TEST_CASE("inverse_accepts_a_zero_translation_column") {
    const Mat3x4 inv = inverse(mat3x4_identity);
    CHECK(inv.columns[0] == Vec3{1.0f, 0.0f, 0.0f});
    CHECK(inv.columns[3] == Vec3{0.0f, 0.0f, 0.0f});
}

TEST_CASE("mat3x4_times_its_inverse_is_identity_within_1e-6_of_the_largest_element") {
    // Well-conditioned inputs bound rounding error in the adjugate.
    hx::test::MathRandom random(0x5eed3002);
    u32 bad = 0;
    for (int i = 0; i < 100000; ++i) {
        const Mat3x4 m = random_trs(random);
        const Mat3x4 product = m * inverse(m);
        const f32 bound = 1e-6f * largest_element(m);
        for (u32 column = 0; column < 4; ++column) {
            const Vec3 want = mat3x4_identity.columns[column];
            const Vec3 got = product.columns[column];
            if (!nearly_equal(got, want, bound)) {
                ++bad;
            }
        }
    }
    CHECK(bad == 0);
}

TEST_CASE("mat4x4_times_its_inverse_is_identity_within_1e-6_of_the_largest_element") {
    // Diagonal dominance bounds the cofactor calculation's error.
    hx::test::MathRandom random(0x5eed3003);
    u32 bad = 0;
    for (int i = 0; i < 100000; ++i) {
        const Mat4x4 m = random_diagonally_dominant(random);
        const Mat4x4 product = m * inverse(m);
        const f32 bound = 1e-6f * largest_element(m);
        for (u32 row = 0; row < 4; ++row) {
            for (u32 column = 0; column < 4; ++column) {
                const f32 want = row == column ? 1.0f : 0.0f;
                if (abs_f32(element(product, row, column) - want) > bound) {
                    ++bad;
                }
            }
        }
    }
    CHECK(bad == 0);
}

TEST_CASE(
    "affine_product_applied_to_a_point_equals_applying_each_matrix_in_turn_within_1e-5_relative") {
    // Each composition has about a dozen roundings, so use a relative bound.
    hx::test::MathRandom random(0x5eed3004);
    u32 bad = 0;
    for (int i = 0; i < 100000; ++i) {
        const Mat3x4 a = random_trs(random);
        const Mat3x4 b = random_trs(random);
        const Vec3 p = random_vec3(random, 10.0f);
        const Vec3 composed = transform_point(a * b, p);
        const Vec3 stepwise = transform_point(a, transform_point(b, p));
        const f32 scale = length(stepwise) > 1.0f ? length(stepwise) : 1.0f;
        if (!nearly_equal(composed, stepwise, 1e-5f * scale)) {
            ++bad;
        }
    }
    CHECK(bad == 0);
}

TEST_CASE("extend_of_an_affine_product_equals_the_product_of_the_extensions_within_1e-5_relative") {
    hx::test::MathRandom random(0x5eed3005);
    u32 bad = 0;
    for (int i = 0; i < 10000; ++i) {
        const Mat3x4 a = random_trs(random);
        const Mat3x4 b = random_trs(random);
        const Mat4x4 left = extend(a * b);
        const Mat4x4 right = extend(a) * extend(b);
        const f32 bound = 1e-5f * largest_element(left);
        for (u32 row = 0; row < 4; ++row) {
            for (u32 column = 0; column < 4; ++column) {
                if (abs_f32(element(left, row, column) - element(right, row, column)) > bound) {
                    ++bad;
                }
            }
        }
    }
    CHECK(bad == 0);
}

TEST_CASE("mat4x4_inverse_of_a_uniform_scale_halves_the_diagonal") {
    const Mat4x4 valid{{{.x = 2, .y = 0, .z = 0, .w = 0},
                        {.x = 0, .y = 2, .z = 0, .w = 0},
                        {.x = 0, .y = 0, .z = 2, .w = 0},
                        {.x = 0, .y = 0, .z = 0, .w = 2}}};
    CHECK(element(inverse(valid), 0, 0) == 0.5f);
}

#if HX_ASSERT_LEVEL >= 1 && defined(HX_POSIX)
TEST_CASE("inverse_traps_when_a_basis_column_is_zero") {
    using hx::test::child_rejects;
    CHECK(child_rejects([] {
        const Mat3x4 flat{{{1, 0, 0}, {0, 0, 0}, {0, 0, 1}, {1, 2, 3}}};
        [[maybe_unused]] const Mat3x4 r = inverse(flat);
    }));
    CHECK(child_rejects([] {
        const Mat3x4 flat_first{{{0, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0}}};
        [[maybe_unused]] const Mat3x4 r = inverse(flat_first);
    }));
}

TEST_CASE("mat4x4_inverse_traps_when_a_column_is_zero") {
    using hx::test::child_rejects;
    CHECK(child_rejects([] {
        const Mat4x4 singular{{{2, 0, 0, 0}, {0, 2, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 2}}};
        [[maybe_unused]] const Mat4x4 r = inverse(singular);
    }));
}
#endif
