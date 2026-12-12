#include "cogitar/base/types.hpp"
#include "cogitar/math/mat3x4.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/mat4x4d.hpp"
#include "cogitar/math/quat.hpp"
#include "cogitar/math/vec.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"
#include "inverse_oracle.hpp"
#include "sample_random.hpp"

#include <cmath>

#include <array>
#include <bit>
#include <cstdio>
#include <limits>
#include <utility>

using namespace hx;
using namespace hx::math;

namespace {

using Exact = std::array<std::array<f64, 4>, 4>;

f32 uniform(test::MathRandom& random, f32 low, f32 high) {
    return low + (high - low) * random.next_f32_unit();
}

Vec4 random_vec4(test::MathRandom& random) {
    return {.x = uniform(random, -1.0f, 1.0f),
            .y = uniform(random, -1.0f, 1.0f),
            .z = uniform(random, -1.0f, 1.0f),
            .w = uniform(random, -1.0f, 1.0f)};
}

// Each diagonal element is at least twice its row's off-diagonal sum, which bounds the condition
// number; the signs vary so the cofactors cancel.
Mat4x4 random_dominant(test::MathRandom& random) {
    Mat4x4 m{{random_vec4(random), random_vec4(random), random_vec4(random), random_vec4(random)}};
    const std::array<f32*, 4> diagonal{&m.columns[0].x, &m.columns[1].y, &m.columns[2].z,
                                       &m.columns[3].w};
    for (u32 row = 0; row < 4; ++row) {
        f32 off_diagonal_sum = 0.0f;
        for (u32 column = 0; column < 4; ++column) {
            off_diagonal_sum += column == row ? 0.0f : std::fabs(element(m, row, column));
        }
        const f32 sign = (random.next_u32() & 1u) != 0 ? 1.0f : -1.0f;
        *diagonal[row] = sign * (2.0f * off_diagonal_sum + 0.5f + random.next_f32_unit());
    }
    return m;
}

Mat4x4 random_trs(test::MathRandom& random) {
    Quat q{};
    while (length(q) < 0.1f) {
        q = {.x = uniform(random, -1.0f, 1.0f),
             .y = uniform(random, -1.0f, 1.0f),
             .z = uniform(random, -1.0f, 1.0f),
             .w = uniform(random, -1.0f, 1.0f)};
    }
    const Vec3 translation_m{uniform(random, -10.0f, 10.0f), uniform(random, -10.0f, 10.0f),
                             uniform(random, -10.0f, 10.0f)};
    const Vec3 scale{uniform(random, 0.5f, 2.0f), uniform(random, 0.5f, 2.0f),
                     uniform(random, 0.5f, 2.0f)};
    return extend(mat3x4_from_trs(translation_m, normalize(q), scale));
}

Mat3x4 affine_part(const Mat4x4& m) {
    return Mat3x4{{truncate(m.columns[0]), truncate(m.columns[1]), truncate(m.columns[2]),
                   truncate(m.columns[3])}};
}

Mat4x4 scaled(const Mat4x4& m, f32 factor) {
    return Mat4x4{{m.columns[0] * factor, m.columns[1] * factor, m.columns[2] * factor,
                   m.columns[3] * factor}};
}

bool same_bits(const Mat4x4& a, const Mat4x4& b) {
    return std::bit_cast<std::array<u32, 16>>(a) == std::bit_cast<std::array<u32, 16>>(b);
}

// Gauss-Jordan with partial pivoting in binary64 carries about 2^-50 relative error on these
// inputs, far below the binary32 result's 2^-24.
Exact exact_inverse(const Mat4x4& m) {
    Exact a{};
    Exact inverse_rows{};
    for (u32 row = 0; row < 4; ++row) {
        for (u32 column = 0; column < 4; ++column) {
            a[row][column] = static_cast<f64>(element(m, row, column));
        }
        inverse_rows[row][row] = 1.0;
    }
    for (usize pivot = 0; pivot < 4; ++pivot) {
        usize best = pivot;
        // A fixed loop bound keeps GCC's Release analysis from inferring an out-of-range row.
        for (usize row = 0; row < a.size(); ++row) {
            if (row <= pivot) continue;
            best = std::fabs(a[row][pivot]) > std::fabs(a[best][pivot]) ? row : best;
        }
        std::swap(a[best], a[pivot]);
        std::swap(inverse_rows[best], inverse_rows[pivot]);
        const f64 divisor = a[pivot][pivot];
        for (usize column = 0; column < 4; ++column) {
            a[pivot][column] /= divisor;
            inverse_rows[pivot][column] /= divisor;
        }
        for (usize row = 0; row < 4; ++row) {
            const f64 factor = row == pivot ? 0.0 : a[row][pivot];
            for (usize column = 0; column < 4; ++column) {
                a[row][column] -= factor * a[pivot][column];
                inverse_rows[row][column] -= factor * inverse_rows[pivot][column];
            }
        }
    }
    return inverse_rows;
}

// The largest element error over the largest exact element, in units of 2^-24, over the first
// row_count rows.
f64 normwise_error_u(const Mat4x4& got, const Exact& want, u32 row_count) {
    f64 largest = 0.0;
    f64 error = 0.0;
    for (u32 row = 0; row < row_count; ++row) {
        for (u32 column = 0; column < 4; ++column) {
            const f64 value = want[row][column];
            largest = std::fmax(largest, std::fabs(value));
            error = std::fmax(error,
                              std::fabs(static_cast<f64>(element(got, row, column)) - value));
        }
    }
    return error / largest * 0x1p24;
}

#if HX_ASSERT_LEVEL >= 1 && defined(HX_POSIX)
using Rows = std::array<std::array<f32, 4>, 4>;

Mat4x4 from_rows(const Rows& rows) {
    Mat4x4 m{};
    for (usize column = 0; column < 4; ++column) {
        m.columns[column] = {.x = rows[0][column],
                             .y = rows[1][column],
                             .z = rows[2][column],
                             .w = rows[3][column]};
    }
    return m;
}

Rows with_row_sum(Rows rows, usize target, usize first, usize second) {
    for (usize column = 0; column < 4; ++column) {
        rows[target][column] = rows[first][column] + rows[second][column];
    }
    return rows;
}

// Rank-deficient rows of inexact decimals: determinant(m) cancels to exactly zero, while the SIMD
// cofactor order leaves a rounding residue, so these catch a check on the wrong determinant.
Mat4x4 cancelling_singular(usize index) {
    const std::array<Mat4x4, 5> fixtures{
        from_rows({{{0.2f, 0.4f, 0.4f, 0.5f},
                    {0.1f, 0.0f, 0.5f, 0.3f},
                    {0.4f, 0.1f, 0.3f, 0.5f},
                    {0.4f, 0.1f, 0.3f, 0.5f}}}),
        from_rows({{{0.7f, 0.6f, 0.0f, 0.6f},
                    {0.7f, 0.6f, 0.0f, 0.6f},
                    {0.4f, 0.1f, 0.4f, 0.8f},
                    {0.6f, 0.2f, 0.7f, 0.6f}}}),
        from_rows({{{0.6f, 0.9f, 0.8f, 0.1f},
                    {0.4f, 0.1f, 0.1f, 0.9f},
                    {0.4f, 0.1f, 0.1f, 0.9f},
                    {0.2f, 0.8f, 0.0f, 0.4f}}}),
        from_rows(with_row_sum({{{0.0f, 0.0f, 0.3f, 0.2f},
                                 {},
                                 {0.9f, 0.6f, 0.9f, 0.7f},
                                 {0.1f, 0.7f, 0.2f, 0.6f}}},
                               1, 0, 3)),
        from_rows(with_row_sum({{{0.4f, 0.0f, 0.3f, 0.9f},
                                 {},
                                 {0.4f, 0.3f, 0.3f, 0.8f},
                                 {0.8f, 0.6f, 0.0f, 0.1f}}},
                               1, 0, 2)),
    };
    return fixtures[index];
}

template <usize index>
void invert_cancelling_singular() {
    [[maybe_unused]] const Mat4x4 r = inverse(cancelling_singular(index));
}
#endif

void hash_word(u64& hash, u64 word) {
    hash = (hash ^ word) * 1099511628211ull;
}

}

TEST_CASE("mat4x4_inverse_matches_the_scalar_oracle_bit_for_bit") {
    test::MathRandom random(0x1a7e0001);
    u32 mismatches = 0;
    for (int i = 0; i < 20000; ++i) {
        const Mat4x4 dominant = random_dominant(random);
        const Mat4x4 trs = random_trs(random);
        // Powers of two keep the determinant normal while moving every exponent far from zero.
        for (const Mat4x4& m : {dominant, trs, scaled(dominant, 0x1p24f),
                                scaled(dominant, 0x1p-24f), transpose(trs)}) {
            mismatches += same_bits(inverse(m), detail::inverse_scalar(m)) ? 0u : 1u;
        }
    }
    CHECK(mismatches == 0);
}

TEST_CASE("mat4x4_inverse_keeps_signed_zero_and_permutations_exact") {
    const Mat4x4 swap{{{.x = 0, .y = 1, .z = 0, .w = 0},
                       {.x = 1, .y = 0, .z = 0, .w = 0},
                       {.x = 0, .y = 0, .z = -0.0f, .w = 1},
                       {.x = 0, .y = 0, .z = 1, .w = -0.0f}}};
    const Mat4x4 inv = inverse(swap);
    CHECK(same_bits(inv, detail::inverse_scalar(swap)));
    // A permutation matrix is orthogonal, so its inverse is its transpose.
    for (u32 row = 0; row < 4; ++row) {
        for (u32 column = 0; column < 4; ++column) {
            CHECK(element(inv, row, column) == element(swap, column, row));
        }
    }
}

TEST_CASE("mat4x4d_inverse_matches_scalar_cofactors_bit_for_bit") {
    const auto check = [](const Mat4x4d& m) {
        using Bits = std::array<u64, 16>;
        REQUIRE(std::bit_cast<Bits>(inverse(m)) == std::bit_cast<Bits>(detail::inverse_scalar(m)));
    };
    check(Mat4x4d{{{0.0, 1.0, 0.0, -0.0}, {1.0, 0.0, -0.0, 0.0},
                   {0.0, -0.0, 0.0, 1.0}, {-0.0, 0.0, 1.0, 0.0}}});
    test::MathRandom random(0x1a7e0001);
    for (int i = 0; i < 20000; ++i) {
        Mat4x4d m = to_f64(random_dominant(random));
        for (Vec4d& column : m.columns) {
            column.x += static_cast<f64>(random.next_u32()) * 0x1p-53;
            column.y += static_cast<f64>(random.next_u32()) * 0x1p-53;
            column.z += static_cast<f64>(random.next_u32()) * 0x1p-53;
            column.w += static_cast<f64>(random.next_u32()) * 0x1p-53;
            column = column * (i % 2 == 0 ? 0x1p125 : 0x1p-125);
        }
        check(m);
        check(to_f64(random_trs(random)));
    }
}

TEST_CASE("mat4x4_inverse_error_on_the_sampled_dominant_inputs_stays_at_its_measured_figure") {
    // A measurement, not a bound on the class: the header quotes this sample's worst case, and the
    // results are bit-identical across machines, so any rise means the rounding changed.
    test::MathRandom random(0x1a7e0002);
    f64 worst_u = 0.0;
    for (int i = 0; i < 100000; ++i) {
        const Mat4x4 m = random_dominant(random);
        worst_u = std::fmax(worst_u, normwise_error_u(inverse(m), exact_inverse(m), 4));
    }
    std::printf("mat4x4 inverse sampled worst %.4f u\n", worst_u);
    CHECK(worst_u <= 6.87);
    CHECK(worst_u > 0.0);
}

TEST_CASE("mat3x4_inverse_error_on_the_sampled_trs_inputs_stays_at_its_measured_figure") {
    // A measurement over the twelve returned elements, quoted in the header.
    test::MathRandom random(0x1a7e0004);
    f64 worst_u = 0.0;
    for (int i = 0; i < 100000; ++i) {
        const Mat4x4 m = random_trs(random);
        const Mat3x4 affine = affine_part(m);
        worst_u = std::fmax(worst_u, normwise_error_u(extend(inverse(affine)), exact_inverse(m), 3));
    }
    std::printf("mat3x4 inverse sampled worst %.4f u\n", worst_u);
    CHECK(worst_u <= 6.59);
    CHECK(worst_u > 0.0);
}

TEST_CASE("mat4x4_inverse_replays_the_committed_cross_machine_digest") {
    // Both reference machines produced this digest; any change of operation order changes it.
    test::MathRandom random(0x1a7e0003);
    u64 hash = 14695981039346656037ull;
    for (int i = 0; i < 4096; ++i) {
        const Mat4x4 inv = inverse(i % 2 == 0 ? random_dominant(random) : random_trs(random));
        for (u32 word : std::bit_cast<std::array<u32, 16>>(inv)) {
            hash_word(hash, word);
        }
    }
    CHECK(hash == 0x5a18eab776da0a5cull);
}

TEST_CASE("mat3x4_inverse_replays_the_committed_cross_machine_digest") {
    test::MathRandom random(0x1a7e0005);
    u64 hash = 14695981039346656037ull;
    for (int i = 0; i < 4096; ++i) {
        const Mat4x4 m = random_trs(random);
        const Mat3x4 affine = affine_part(m);
        for (u32 word : std::bit_cast<std::array<u32, 12>>(inverse(affine))) {
            hash_word(hash, word);
        }
    }
    CHECK(hash == 0x206e497d279d5121ull);
}

#if HX_ASSERT_LEVEL >= 1 && defined(HX_POSIX)
TEST_CASE("mat4x4_inverse_traps_on_a_non_finite_element") {
    using test::child_rejects;
    CHECK(child_rejects([] {
        Mat4x4 m = mat4x4_identity;
        m.columns[3].z = std::numeric_limits<f32>::quiet_NaN();
        [[maybe_unused]] const Mat4x4 r = inverse(m);
    }));
    CHECK(child_rejects([] {
        Mat4x4 m = mat4x4_identity;
        m.columns[1].w = std::numeric_limits<f32>::infinity();
        [[maybe_unused]] const Mat4x4 r = inverse(m);
    }));
}

TEST_CASE("mat4x4_inverse_traps_when_rank_deficient_rows_cancel_to_a_zero_determinant") {
    using test::child_rejects;
    for (usize index = 0; index < 5; ++index) {
        CHECK(determinant(cancelling_singular(index)) == 0.0f);
    }
    CHECK(child_rejects(invert_cancelling_singular<0>));
    CHECK(child_rejects(invert_cancelling_singular<1>));
    CHECK(child_rejects(invert_cancelling_singular<2>));
    CHECK(child_rejects(invert_cancelling_singular<3>));
    CHECK(child_rejects(invert_cancelling_singular<4>));
}

TEST_CASE("mat4x4d_inverse_traps_when_rank_deficient_rows_cancel_to_a_zero_determinant") {
    // The last two rows coincide, but the cofactor expansion leaves a -2^-61 residue.
    static constexpr Mat4x4d singular{{{0.2, 0.1, 0.4, 0.4},
                                      {0.4, 0.0, 0.1, 0.1},
                                      {0.4, 0.5, 0.3, 0.3},
                                      {0.5, 0.3, 0.5, 0.5}}};
    REQUIRE(determinant(singular) == 0.0);
    CHECK(test::child_rejects([] { (void)inverse(singular); }));
}

TEST_CASE("mat4x4d_inverse_traps_when_the_reciprocal_determinant_overflows") {
    // The nonzero determinant passes the singularity check, but its reciprocal overflows.
    constexpr f64 s = 0x1p-262;
    static constexpr Mat4x4d tiny{{{s, 0, 0, 0}, {0, s, 0, 0}, {0, 0, s, 0}, {0, 0, 0, s}}};
    REQUIRE(determinant(tiny) == 0x1p-1048);
    CHECK(test::child_rejects([] { (void)inverse(tiny); }));
}

TEST_CASE("mat4x4_inverse_traps_when_the_reciprocal_determinant_overflows") {
    using test::child_rejects;
    // det = 2^-148 is subnormal but non-zero, so only the result check can catch 1/det = Inf.
    CHECK(child_rejects([] {
        [[maybe_unused]] const Mat4x4 r = inverse(scaled(mat4x4_identity, 0x1p-37f));
    }));
}

TEST_CASE("mat3x4_inverse_traps_when_the_reciprocal_determinant_overflows") {
    using test::child_rejects;
    // det = 2^-149, the smallest subnormal; the zero translation turns 1/det = Inf into NaN.
    CHECK(child_rejects([] {
        const Mat3x4 tiny{{{0x1p-49f, 0, 0}, {0, 0x1p-50f, 0}, {0, 0, 0x1p-50f}, {0, 0, 0}}};
        [[maybe_unused]] const Mat3x4 r = inverse(tiny);
    }));
}

TEST_CASE("mat3x4_inverse_traps_on_a_non_finite_translation") {
    using test::child_rejects;
    CHECK(child_rejects([] {
        Mat3x4 m = mat3x4_identity;
        m.columns[3].y = std::numeric_limits<f32>::infinity();
        [[maybe_unused]] const Mat3x4 r = inverse(m);
    }));
}
#endif
