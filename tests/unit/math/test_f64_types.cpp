#include "cogitar/base/config.hpp"
#include "cogitar/math/conventions.hpp"
#include "cogitar/math/mat4x4d.hpp"
#include "cogitar/math/quatd.hpp"
#include "cogitar/math/transcendental.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>

using namespace hx;
using namespace hx::math;

TEST_CASE("f64_vectors_use_ordered_dot_division_and_oriented_cross_products") {
    CHECK(dot(Vec2d{2, -3}, Vec2d{4, 5}) == -7.0);
    CHECK(dot(Vec3d{0x1p54, 1, -0x1p54}, Vec3d{1, 1, 1}) == 0.0);
    CHECK(dot(Vec4d{0x1p54, 1, -0x1p54, 2}, Vec4d{1, 1, 1, 1}) == 2.0);
    CHECK(length(Vec2d{3, 4}) == 5.0);
    CHECK(length(Vec3d{1, 2, 2}) == 3.0);
    CHECK(length(Vec4d{1, 1, 1, 1}) == 2.0);
    CHECK(normalize(Vec2d{0, 4}) == Vec2d{0, 1});
    CHECK(normalize(Vec3d{3, 4, 12}) ==
          Vec3d{0x1.d89d89d89d89ep-3, 0x1.3b13b13b13b14p-2, 0x1.d89d89d89d89ep-1});
    CHECK(normalize(Vec4d{1, 1, 1, 1}) == Vec4d{0.5, 0.5, 0.5, 0.5});
    // The x lane of 3 * (1 / 5) rounds one ULP above 3 / 5.
    constexpr f64 three_fifths = 0x1.3333333333333p-1;
    CHECK(normalize(Vec2d{3, 4}).x == three_fifths);
    CHECK(normalize(Vec3d{3, 4, 0}).x == three_fifths);
    CHECK(normalize(Vec4d{3, 4, 0, 0}).x == three_fifths);
    CHECK(cross(Vec3d{1, 2, 3}, Vec3d{-1, 2, 1}) == Vec3d{-4, -4, 4});
    CHECK(cross(Vec4d{2, 0, 0, 1}, Vec4d{0, 3, 0, 0}, Vec4d{0, 0, 4, 0}) ==
          Vec4d{12, 0, 0, -24});
    CHECK(tan(Vec2d{0, -0.0}) == Vec2d{0, 0});
}

TEST_CASE("f64_conversions_round_ties_to_even_and_preserve_signed_zero") {
    const Vec4 narrowed = to_f32(Vec4d{0x1.000001p0, 0x1.000003p0, -0x1p-150, 0x1p-149});
    CHECK(std::bit_cast<std::array<u32, 4>>(narrowed) ==
          std::array<u32, 4>{0x3f800000u, 0x3f800002u, 0x80000000u, 1u});
    CHECK(to_f64(Vec2{-2.5f, 0.25f}) == Vec2d{-2.5, 0.25});
    CHECK(to_f32(to_f64(Vec3{2, -1, 0.5f})) == Vec3{2, -1, 0.5f});
    CHECK(to_f32(to_f64(Quat{0.5f, 0.5f, -0.5f, 0.5f})) == Quat{0.5f, 0.5f, -0.5f, 0.5f});
    CHECK(to_f32(to_f64(mat4x4_identity)).columns[2] == Vec4{0, 0, 1, 0});
    constexpr f32 limit = std::numeric_limits<f32>::max();
    CHECK(to_f32(to_f64(Vec2{limit, -limit})) == Vec2{limit, -limit});
}

TEST_CASE("f64_mat4_transform_is_column_major_and_preserves_multiply_order") {
    constexpr Mat4x4d a{{{2, 0, 0, 0}, {1, 4, 0, 0}, {0, 0, 0.5, 0}, {3, -2, 6, 1}}};
    constexpr Mat4x4d b{{{1, 0, 0, 0}, {0, 2, 0, 0}, {0, 0, 4, 0}, {1, 2, 3, 1}}};
    const Mat4x4d product = a * b;
    CHECK(product.columns[0] == Vec4d{2, 0, 0, 0});
    CHECK(product.columns[1] == Vec4d{2, 8, 0, 0});
    CHECK(product.columns[2] == Vec4d{0, 0, 2, 0});
    CHECK(product.columns[3] == Vec4d{7, 6, 7.5, 1});
    CHECK(transform_point(a, {1, 2, 3}) == Vec3d{7, 6, 7.5});
    CHECK(transpose(a).columns[0] == Vec4d{2, 1, 0, 3});
    CHECK(determinant(a) == 4.0);
    const Mat4x4d inv = inverse(a);
    CHECK(inv.columns[0] == Vec4d{0.5, 0, 0, 0});
    CHECK(inv.columns[1] == Vec4d{-0.125, 0.25, 0, 0});
    CHECK(inv.columns[2] == Vec4d{0, 0, 2, 0});
    CHECK(inv.columns[3] == Vec4d{-1.75, 0.5, -12, 1});

    constexpr Mat4x4d cancellation{{{0x1p54, 0, 0, 0}, {1, 0, 0, 0},
                                    {-0x1p54, 0, 0, 0}, {2, 0, 0, 0}}};
    constexpr Mat4x4d weights{{{1, 1, 1, 1}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}};
    CHECK((cancellation * weights).columns[0] == Vec4d{2, 0, 0, 0});
    constexpr Mat4x4d rounding{{{-1, 0, 0, 0}, {0x1.0000002p0, 0, 0, 0}, {}, {}}};
    constexpr Mat4x4d multipliers{{{1, 0x1.ffffffcp-1, 0, 0}, {}, {}, {}}};
    CHECK((rounding * multipliers).columns[0].x == 0.0);
}

TEST_CASE("f64_quaternions_compose_and_interpolate_shortest_arc_rotations") {
    constexpr Quatd x_half_turn{1, 0, 0, 0};
    constexpr Quatd y_half_turn{0, 1, 0, 0};
    CHECK(x_half_turn * y_half_turn == Quatd{0, 0, 1, 0});
    CHECK(y_half_turn * x_half_turn == Quatd{0, 0, -1, 0});
    CHECK(rotate(Quatd{0.5, 0.5, 0.5, 0.5}, {1, 2, 3}) == Vec3d{3, 1, 2});
    CHECK(normalize(Quatd{2, -2, 2, -2}) == Quatd{0.5, -0.5, 0.5, -0.5});
    CHECK(nlerp(quatd_identity, Quatd{0, 0, 0, -1}, 0.5) == quatd_identity);
    CHECK(slerp(quatd_identity, Quatd{0, 0, 0, -1}, 0.5) == quatd_identity);
    const long double half_turn_midpoint = 1.0L / std::sqrt(2.0L);
    const Quatd linear = nlerp(quatd_identity, x_half_turn, 0.5);
    CHECK(std::fabs(static_cast<long double>(linear.x) - half_turn_midpoint) <= 0x1p-52L);
    CHECK(std::fabs(static_cast<long double>(linear.w) - half_turn_midpoint) <= 0x1p-52L);

    // A quarter of a half turn has theta/2=pi/8; these are rounded radical values.
    constexpr f64 sine = 0x1.87de2a6aea963p-2;
    constexpr f64 cosine = 0x1.d906bcf328d46p-1;
    constexpr f64 slop = 0x1p-51;
    const Quatd blend = slerp(quatd_identity, x_half_turn, 0.25);
    const Quatd axis_angle = quat_from_axis_angle(Vec3d{1, 0, 0}, pi_f64 / 4.0);
    CHECK(std::fabs(blend.x - sine) <= slop);
    CHECK(std::fabs(blend.w - cosine) <= slop);
    CHECK(std::fabs(axis_angle.x - sine) <= slop);
    CHECK(std::fabs(axis_angle.w - cosine) <= slop);
}

TEST_CASE("f64_slerp_flips_on_the_trigonometric_branch_and_preserves_endpoint_rotations") {
    constexpr f64 root_half = 0x1.6a09e667f3bcdp-1;
    constexpr Quatd negative_quarter_turn{-root_half, 0, 0, -root_half};
    constexpr f64 slop = 0x1p-50;
    const Quatd first = slerp(quatd_identity, negative_quarter_turn, 0.0);
    const Quatd last = slerp(quatd_identity, negative_quarter_turn, 1.0);
    const Quatd quarter = slerp(quatd_identity, negative_quarter_turn, 0.25);
    CHECK(std::fabs(first.x) <= slop);
    CHECK(std::fabs(first.w - 1.0) <= slop);
    CHECK(std::fabs(last.x - root_half) <= slop);
    CHECK(std::fabs(last.w - root_half) <= slop);
    CHECK(std::fabs(quarter.x - 0x1.8f8b83c69a60bp-3) <= slop);
    CHECK(std::fabs(quarter.w - 0x1.f6297cff75cb0p-1) <= slop);
}

TEST_CASE("f64_slerp_switches_from_normalized_blend_to_arc_at_the_gate") {
    constexpr f64 gate = static_cast<f64>(slerp_near_parallel_one_minus_dot);
    constexpr f64 t = 0.25;
    constexpr long double slop = 0x1p-46L;
    const auto sample = [](f64 delta) {
        const f64 w = 1.0 - delta;
        return Quatd{std::sqrt((1.0 - w) * (1.0 + w)), 0, 0, w};
    };
    const Quatd inside = sample(gate * 0.999);
    const Quatd outside = sample(gate * 1.001);
    const long double x = 0.25L * static_cast<long double>(inside.x);
    const long double w = 0.75L + 0.25L * static_cast<long double>(inside.w);
    const long double chord_norm = std::sqrt(x * x + w * w);
    const long double angle =
        std::atan2(static_cast<long double>(outside.x), static_cast<long double>(outside.w));
    const Quatd chord = slerp(quatd_identity, inside, t);
    const Quatd arc = slerp(quatd_identity, outside, t);
    CHECK(std::fabs(static_cast<long double>(chord.x) - x / chord_norm) <= slop);
    CHECK(std::fabs(static_cast<long double>(chord.w) - w / chord_norm) <= slop);
    CHECK(std::fabs(static_cast<long double>(arc.x) - std::sin(0.25L * angle)) <= slop);
    CHECK(std::fabs(static_cast<long double>(arc.w) - std::cos(0.25L * angle)) <= slop);
}

TEST_CASE("f64_slerp_accepts_unit_quaternions_widened_from_f32") {
    constexpr Quat unit_f32{0x1.0000ap-1f, 0.5f, 0.5f, 0.5f};
    static_assert(dot(unit_f32, unit_f32) - 1.0f <= unit_quat_tolerance);
    constexpr Quatd wide = to_f64(unit_f32);
    static_assert(dot(wide, wide) - 1.0 > vec3d_unit_tolerance);
    const Quatd half = slerp(wide, quatd_identity, 0.5);
    CHECK(std::fabs(half.x - 0.28868) < 1e-5);
    CHECK(std::fabs(half.w - 0.86603) < 1e-5);
}

#if HX_ASSERT_LEVEL >= 1 && defined(HX_POSIX)
TEST_CASE("f64_slerp_traps_on_out_of_range_t_and_nonfinite_inputs") {
    CHECK(test::child_traps([] { (void)slerp(quatd_identity, quatd_identity, -0.01); }));
    CHECK(test::child_traps([] { (void)slerp(quatd_identity, quatd_identity, 1.01); }));
    CHECK(test::child_traps([] {
        (void)slerp(quatd_identity, quatd_identity, std::numeric_limits<f64>::infinity());
    }));
    CHECK(test::child_traps([] {
        const Quatd bad{std::numeric_limits<f64>::quiet_NaN(), 0, 0, 1};
        (void)slerp(bad, quatd_identity, 0.5);
    }));
    CHECK(test::child_traps([] {
        const Quatd bad{0, 0, 0, -std::numeric_limits<f64>::infinity()};
        (void)slerp(quatd_identity, bad, 0.5);
    }));
}
#endif

namespace {

using IntegerRows = std::array<std::array<i64, 4>, 4>;

i64 exact_determinant(const IntegerRows& m) {
    std::array<usize, 4> order{0, 1, 2, 3};
    i64 determinant = 0;
    do {
        u32 inversions = 0;
        for (usize i = 0; i < order.size(); ++i) {
            for (usize j = 0; j < i; ++j) inversions += order[j] > order[i];
        }
        const i64 product = m[0][order[0]] * m[1][order[1]] * m[2][order[2]] * m[3][order[3]];
        determinant += inversions % 2 == 0 ? product : -product;
    } while (std::ranges::next_permutation(order).found);
    return determinant;
}

i64 inverse_numerator(IntegerRows m, usize row, usize column) {
    for (usize i = 0; i < m.size(); ++i) {
        m[i][row] = i == column ? 1 : 0;
    }
    return exact_determinant(m);
}

constexpr void hash_word(u64& digest, f64 value) {
    const u64 word = std::bit_cast<u64>(value == 0.0 ? 0.0 : value);
    for (u32 bit = 0; bit < 64; bit += 8) {
        digest = (digest ^ ((word >> bit) & 0xffu)) * 1099511628211ull;
    }
}

}

TEST_CASE("f64_inverse_reports_error_against_exact_integer_systems") {
    test::MathRandom random(0x926f15bdu);
    f64 worst_u = 0.0;
    constexpr usize sample_count = 4096;
    for (usize i = 0; i < sample_count; ++i) {
        IntegerRows rows{};
        for (usize row = 0; row < rows.size(); ++row) {
            i64 off_diagonal_sum = 0;
            for (usize col = 0; col < rows.size(); ++col) {
                if (col == row) continue;
                rows[row][col] = static_cast<i64>(random.next_u32() % 17u) - 8;
                off_diagonal_sum += std::abs(rows[row][col]);
            }
            rows[row][row] = (2 * off_diagonal_sum + 1) * ((random.next_u32() & 1u) ? 1 : -1);
        }
        Mat4x4d matrix{};
        for (usize c = 0; c < rows.size(); ++c) {
            matrix.columns[c] = {static_cast<f64>(rows[0][c]), static_cast<f64>(rows[1][c]),
                                 static_cast<f64>(rows[2][c]), static_cast<f64>(rows[3][c])};
        }
        const f64 denominator = static_cast<f64>(exact_determinant(rows));
        REQUIRE(denominator != 0.0);
        CHECK(determinant(matrix) == denominator);
        const Mat4x4d inverted = inverse(matrix);
        f64 max_num = 0.0;
        f64 max_error_num = 0.0;
        for (u32 row = 0; row < rows.size(); ++row) {
            for (u32 col = 0; col < rows.size(); ++col) {
                const f64 num = static_cast<f64>(inverse_numerator(rows, row, col));
                max_num = std::max(max_num, std::fabs(num));
                // One correctly rounded residual measures error against the exact rational
                // on Apple arm64 too, where long double offers no extra precision.
                const f64 error_num = std::fma(element(inverted, row, col), denominator, -num);
                max_error_num = std::max(max_error_num, std::fabs(error_num));
            }
        }
        worst_u = std::max(worst_u, max_error_num / max_num * 0x1p53);
    }
    std::printf("f64 inverse: worst relative element error %.4f * 2^-53 (%zu systems)\n",
                worst_u, sample_count);
    // Well-conditioned inputs; cofactor sums, reciprocal and scaling each contribute rounding.
    CHECK(worst_u < 4.0);
}

TEST_CASE("f64_replay_matches_independent_dyadic_matrix_and_vector_words") {
    test::MathRandom random(0x651108f6u);
    u64 observed = 14695981039346656037ull;
    u64 expected = observed;
    for (usize i = 0; i < 4096; ++i) {
        const auto sample = [&] { return static_cast<i64>(random.next_u32() % 257u) - 128; };
        IntegerRows a{};
        IntegerRows b{};
        Mat4x4d m{};
        Mat4x4d n{};
        for (usize c = 0; c < a.size(); ++c) {
            for (usize r = 0; r < a.size(); ++r) {
                a[r][c] = sample();
                b[r][c] = sample();
            }
            m.columns[c] = {static_cast<f64>(a[0][c]), static_cast<f64>(a[1][c]),
                            static_cast<f64>(a[2][c]), static_cast<f64>(a[3][c])};
            n.columns[c] = {static_cast<f64>(b[0][c]), static_cast<f64>(b[1][c]),
                            static_cast<f64>(b[2][c]), static_cast<f64>(b[3][c])};
        }
        const Mat4x4d product = m * n;
        for (u32 c = 0; c < a.size(); ++c) {
            for (u32 r = 0; r < a.size(); ++r) {
                i64 lane = 0;
                for (usize k = 0; k < a.size(); ++k) lane += a[r][k] * b[k][c];
                const f64 value = static_cast<f64>(lane);
                CHECK(element(product, r, c) == value);
                hash_word(expected, value);
                hash_word(observed, element(product, r, c));
            }
        }
        const f64 x = static_cast<f64>(sample());
        const f64 y = static_cast<f64>(sample());
        const f64 z = static_cast<f64>(sample());
        const Vec3d rotated = rotate(Quatd{0.5, 0.5, 0.5, 0.5}, {x, y, z});
        for (const f64 lane : {rotated.x, rotated.y, rotated.z}) hash_word(observed, lane);
        for (const f64 lane : {z, x, y}) hash_word(expected, lane);
    }
    constexpr u64 replay_digest = 12361963887437080531ull;
    CHECK(observed == expected);
    CHECK(expected == replay_digest);
}

// This same-compiler scalar oracle checks the finite-input operation order, not the matrix spec.
TEST_CASE("f64_mat4_multiply_matches_the_same_compiler_unfused_scalar_oracle") {
    test::MathRandom random(0x91bd2cafu);
    const auto sample = [&] {
        const u64 word = (static_cast<u64>(random.next_u32()) << 32u) | random.next_u32();
        const u64 exponent = ((word >> 52u) & 0x7ffu) % 1500u;
        return std::bit_cast<f64>((word & 0x800fffffffffffffull) | (exponent << 52u));
    };
    const auto matrix = [&] {
        Mat4x4d m{};
        for (Vec4d& col : m.columns) col = {sample(), sample(), sample(), sample()};
        return m;
    };
    const auto check_product = [](const Mat4x4d& a, const Mat4x4d& b) {
        const Mat4x4d got = a * b;
        for (u32 col = 0; col < 4; ++col) {
            for (u32 row = 0; row < 4; ++row) {
                f64 value = element(a, row, 0) * element(b, 0, col);
                for (u32 k = 1; k < 4; ++k) value += element(a, row, k) * element(b, k, col);
                CHECK(std::bit_cast<u64>(element(got, row, col)) == std::bit_cast<u64>(value));
            }
        }
    };
    for (usize i = 0; i < 4096; ++i) {
        const Mat4x4d a = matrix();
        const Mat4x4d b = matrix();
        check_product(a, b);
    }
    constexpr Mat4x4d zero_columns{{{-0.0, -0.0, 0, 0}, {-0.0, -0.0, 0, 0},
                                     {-0.0, -0.0, 0, 0}, {-0.0, -0.0, 0, 0}}};
    check_product(zero_columns, mat4x4d_identity);
}

#if HX_ASSERT_LEVEL >= 1 && defined(HX_POSIX)
TEST_CASE("f64_inverse_traps_on_unrepresentable_inputs") {
    CHECK(test::child_traps([] { (void)inverse(Mat4x4d{}); }));
    CHECK(test::child_traps([] {
        Mat4x4d m = mat4x4d_identity;
        m.columns[1] = m.columns[0];
        (void)inverse(m);
    }));
    CHECK(test::child_traps([] {
        Mat4x4d m = mat4x4d_identity;
        m.columns[1].y = std::numeric_limits<f64>::denorm_min();
        (void)inverse(m);
    }));
}

TEST_CASE("f64_narrowing_checks_input_range_before_rounding_each_lane") {
    constexpr f64 limit = static_cast<f64>(std::numeric_limits<f32>::max());
    constexpr f64 overflow_midpoint = limit + 0x1p103;
    CHECK(test::child_traps([] {
        const f64 next = std::nextafter(limit, overflow_midpoint);
        (void)to_f32(Vec2d{next, 0});
    }));
    CHECK(test::child_traps([] {
        (void)to_f32(Vec2d{std::nextafter(overflow_midpoint, limit), 0});
    }));
    CHECK(test::child_traps([] { (void)to_f32(Vec2d{0, -overflow_midpoint}); }));
    CHECK(test::child_traps([] {
        (void)to_f32(Vec3d{0, 0, std::numeric_limits<f64>::quiet_NaN()});
    }));
    CHECK(test::child_traps([] {
        (void)to_f32(Vec4d{0, 0, 0, std::numeric_limits<f64>::infinity()});
    }));
    CHECK(test::child_traps([] {
        (void)to_f32(Quatd{0, 0, std::numeric_limits<f64>::infinity(), 1});
    }));
    CHECK(test::child_traps([] {
        Mat4x4d m = mat4x4d_identity;
        m.columns[3].z = std::numeric_limits<f64>::quiet_NaN();
        (void)to_f32(m);
    }));
}
#endif
