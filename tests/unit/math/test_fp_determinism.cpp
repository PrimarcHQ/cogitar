#include "fp_oracle.hpp"
#include "fp_test_kernel.hpp"
#include "cogitar/base/assert.hpp"
#include "cogitar/base/cpu.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/vec.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"
#include "sample_random.hpp"

#include <array>
#include <bit>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>

namespace {

using namespace hx;
using math::Vec4;
using test::fp::has_packed_fma;
using test::fp::Lanes;
using test::fp::packed;
using test::fp::packed_fused;
using test::fp::Results;

constexpr u64 hash_begin = 14695981039346656037ull;
constexpr u64 hash_prime = 1099511628211ull;

struct Digest {
    u64 numeric = hash_begin;
    u64 nan_class = hash_begin;
    u64 nan_bits = hash_begin;
    u64 nan_count = 0;
    u64 mismatches = 0;

    void compare(Vec4 expected, Vec4 actual) noexcept {
        const auto expected_lanes = std::bit_cast<Lanes>(expected);
        const auto actual_lanes = std::bit_cast<Lanes>(actual);
        for (usize lane = 0; lane < expected_lanes.size(); ++lane) {
            const auto expected_word = std::bit_cast<u32>(expected_lanes[lane]);
            const auto actual_word = std::bit_cast<u32>(actual_lanes[lane]);
            mismatches += expected_word != actual_word;
            if (std::isnan(expected_lanes[lane])) {
                ++nan_count;
                nan_class =
                    (nan_class ^ static_cast<u64>(std::isnan(actual_lanes[lane]))) * hash_prime;
                nan_bits = (nan_bits ^ actual_word) * hash_prime;
            } else {
                numeric = (numeric ^ actual_word) * hash_prime;
            }
        }
    }
};

void assert_no_nan(Vec4 value) noexcept {
    for (const f32 lane : std::bit_cast<Lanes>(value)) {
        HX_ASSERT_MSG(!std::isnan(lane), "finite simulation inputs produced NaN");
    }
}

Results simulation(Vec4 a, Vec4 b, Vec4 c) noexcept {
    const Results result = packed(a, b, c);
    for (const Vec4 value : result) {
        assert_no_nan(value);
    }
    return result;
}

void compare_sample(Digest& digest, Vec4 a, Vec4 b, Vec4 c, bool finite, bool fused) noexcept {
    const Results expected = test::fp::scalar(a, b, c);
    const Results actual = finite ? simulation(a, b, c) : packed(a, b, c);
    for (usize op = 0; op < expected.size(); ++op) {
        digest.compare(expected[op], actual[op]);
    }
    if (fused) {
        digest.compare(test::fp::scalar_fused(a, b, c), packed_fused(a, b, c));
    }
}

constexpr Vec4 vector(f32 x, f32 y, f32 z, f32 w) noexcept {
    return {.x = x, .y = y, .z = z, .w = w};
}

constexpr Vec4 splat(f32 v) noexcept {
    return vector(v, v, v, v);
}

f32 finite_number(test::MathRandom& random) {
    // A bounded exponent keeps products and quotients finite; no input is zero.
    const u32 word = random.next_u32();
    const u32 exponent = 80 + ((word >> 23u) & 63u);
    return std::bit_cast<f32>((word & 0x807FFFFFu) | (exponent << 23u));
}

Vec4 sample(test::MathRandom& random) {
    return {.x = finite_number(random),
            .y = finite_number(random),
            .z = finite_number(random),
            .w = finite_number(random)};
}

TEST_CASE("ten_million_finite_inputs_match_scalar_bits_with_and_without_fma") {
    const bool fused = has_packed_fma();
    constexpr u32 sample_count = 10'000'000;
    constexpr u32 lane_count = 4;
    test::MathRandom random(0xF5u);
    Digest digest;
    for (u32 batch = 0; batch < sample_count / lane_count; ++batch) {
        const Vec4 a = sample(random);
        const Vec4 b = sample(random);
        const Vec4 c = sample(random);
        compare_sample(digest, a, b, c, true, fused);
    }
    constexpr f32 subnormal = std::numeric_limits<f32>::denorm_min();
    constexpr f32 normal_min = std::numeric_limits<f32>::min();
    compare_sample(digest, vector(subnormal, -subnormal, normal_min, -0.0f),
                   vector(2.0f, -2.0f, 0.5f, 1.0f), vector(0.0f, -0.0f, subnormal, -0.0f), true,
                   fused);
    compare_sample(digest, vector(1.0f, -1.0f, 0x1.0008p0f, 0.0f),
                   vector(0x1p-24f, -0x1p-24f, 0x1.fffp-1f, -1.0f),
                   vector(0.0f, 0.0f, -1.0f, -0.0f), true, fused);
    std::printf("FP finite: %016" PRIx64 " (%" PRIu32 " random lanes; packed FMA %s)\n",
                digest.numeric, sample_count, fused ? "yes" : "no");
    CHECK(digest.mismatches == 0);
    CHECK(digest.nan_count == 0);
}

TEST_CASE("min_max_add_subtract_keep_the_specified_zero_bits") {
    const Vec4 a = vector(0.0f, -0.0f, 1.0f, -1.0f);
    const Vec4 b = vector(-0.0f, 0.0f, -1.0f, 1.0f);
    const Vec4 c = splat(0.0f);
    for (const Results& result : {test::fp::scalar(a, b, c), packed(a, b, c)}) {
        using Words = std::array<u32, 4>;
        constexpr u32 negative_zero = 0x80000000;
        CHECK(std::bit_cast<Words>(result[0]) == Words{});
        CHECK(std::bit_cast<u32>(result[1].x) == 0);
        CHECK(std::bit_cast<u32>(result[1].y) == negative_zero);
        CHECK(std::bit_cast<u32>(result[4].x) == 0);
        CHECK(std::bit_cast<u32>(result[4].y) == negative_zero);
        CHECK(std::bit_cast<u32>(result[5].x) == 0);
        CHECK(std::bit_cast<u32>(result[5].y) == negative_zero);
    }
}

TEST_CASE("infinities_and_signed_zero_match_bits_and_invalid_operations_make_nan") {
    const cpu::ScopedFpExceptionMask exceptions;
    const bool fused = has_packed_fma();
    constexpr f32 infinity = std::numeric_limits<f32>::infinity();
    constexpr f32 nan = std::bit_cast<f32>(u32{0x7FC00123});
    constexpr f32 other_nan = std::bit_cast<f32>(u32{0xFFC00456});
    constexpr std::array edges{infinity, -infinity, 0.0f, -0.0f, 1.0f, -1.0f};
    Digest digest;
    for (const f32 a : edges) {
        for (const f32 b : edges) {
            compare_sample(digest, splat(a), splat(b), splat(-0.0f), false, fused);
        }
    }
    std::printf("FP infinities/signed-zero: %016" PRIx64 "\n", digest.numeric);
    compare_sample(digest, vector(nan, 1.0f, other_nan, 1.0f), vector(1.0f, other_nan, -1.0f, nan),
                   splat(1.0f), false, fused);
    compare_sample(digest, splat(1.0f), splat(1.0f), vector(nan, other_nan, nan, other_nan), false,
                   fused);
    const Results invalid = packed(vector(infinity, 0.0f, 0.0f, nan),
                                   vector(infinity, infinity, 0.0f, 1.0f), splat(0.0f));
    CHECK(std::isnan(invalid[1].x));
    CHECK(std::isnan(invalid[2].y));
    CHECK(std::isnan(invalid[3].z));
    CHECK(std::isnan(invalid[0].w));
    CHECK(digest.mismatches == 0);
    std::printf("FP NaN results: classification %016" PRIx64 "; local bits %016" PRIx64
                "; %" PRIu64 " lanes\n", digest.nan_class, digest.nan_bits, digest.nan_count);
}

#if HX_ASSERT_LEVEL >= 1 && defined(HX_POSIX)
TEST_CASE("finite_simulation_inputs_assert_on_nan_output") {
    constexpr int nan_assert_exit_code = 77;
    const hx::test::ChildResult result = hx::test::run_in_child([] {
        core::set_assert_reporter([](const core::AssertSite&, const char* message) noexcept {
            const bool matches = message != nullptr && std::string_view(message) ==
                                                           "finite simulation inputs produced NaN";
            std::_Exit(matches ? nan_assert_exit_code : 79);
        });
        const cpu::ScopedFpExceptionMask exceptions;
        static_cast<void>(simulation(splat(0.0f), splat(0.0f), splat(1.0f)));
    });
    CHECK(result.exit_code == nan_assert_exit_code);
}
#endif

}
