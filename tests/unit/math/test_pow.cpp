#include "cogitar/base/types.hpp"
#include "cogitar/math/pow_batch.hpp"
#include "cogitar/math/transcendental.hpp"
#include "cogitar/math/vec.hpp"
#include "hx/test/test.hpp"
#include "hx/test/child.hpp"
#include "oracle_pow_cases.hpp"
#include "pow_kernel.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

// Lane-batch instantiations are checked against scalar below.
template hx::math::pow_detail::f64xN<4> hx::math::pow_detail::pow_lanes<4>(
    hx::math::pow_detail::f64xN<4>, hx::math::pow_detail::f64xN<4>) noexcept;
template hx::math::pow_detail::f64xN<8> hx::math::pow_detail::pow_lanes<8>(
    hx::math::pow_detail::f64xN<8>, hx::math::pow_detail::f64xN<8>) noexcept;
template hx::math::pow_detail::f32xN<8> hx::math::pow_detail::pow_lanes<8>(
    hx::math::pow_detail::f32xN<8>, hx::math::pow_detail::f32xN<8>) noexcept;

namespace {

using namespace hx;
using namespace hx::test;

constexpr f64 inf = std::numeric_limits<f64>::infinity();
constexpr f64 nan = std::numeric_limits<f64>::quiet_NaN();
constexpr u32 canonical_nan_32 = 0x7fc00000u;
constexpr u64 canonical_nan_64 = 0x7ff8000000000000ull;

template <class Float>
struct Word;

template <>
struct Word<f32> {
    using Type = u32;
};

template <>
struct Word<f64> {
    using Type = u64;
};

template <class Float>
[[nodiscard]] typename Word<Float>::Type bits(Float value) {
    return std::bit_cast<typename Word<Float>::Type>(value);
}

struct SpecialRow {
    f64 x;
    f64 y;
    f64 expected; // NaN stands for the canonical quiet NaN
};

// Each row is one line of C23 F.10.4.5, or the archive's largest-finite-exponent saturation; every
// value is exact in f32 as well, except the largest finite double, which the f32 rows replace.
constexpr auto special_rows = std::to_array<SpecialRow>({
    // pow(+-0, y) for y an odd integer < 0 is +-inf.
    {0.0, -3.0, inf}, {-0.0, -3.0, -inf}, {0.0, -1.0, inf}, {-0.0, -1.0, -inf},
    // pow(+-0, -inf) is +inf.
    {0.0, -inf, inf}, {-0.0, -inf, inf},
    // pow(+-0, y) for y < 0 and not an odd integer is +inf.
    {0.0, -2.0, inf}, {-0.0, -2.0, inf}, {-0.0, -0.5, inf}, {-0.0, -0x1p60, inf},
    // pow(+-0, y) for y an odd integer > 0 is +-0.
    {0.0, 3.0, 0.0}, {-0.0, 3.0, -0.0}, {-0.0, 1.0, -0.0},
    // pow(+-0, y) for y > 0 and not an odd integer is +0.
    {-0.0, 2.0, 0.0}, {-0.0, 0.5, 0.0}, {0.0, inf, 0.0}, {-0.0, inf, 0.0}, {-0.0, 0x1p60, 0.0},
    // pow(-1, +-inf) is 1.
    {-1.0, inf, 1.0}, {-1.0, -inf, 1.0},
    // pow(+1, y) is 1 for any y, even a NaN.
    {1.0, nan, 1.0}, {1.0, inf, 1.0}, {1.0, -inf, 1.0}, {1.0, -3.0, 1.0}, {1.0, 0.5, 1.0},
    // pow(x, +-0) is 1 for any x, even a NaN.
    {nan, 0.0, 1.0}, {nan, -0.0, 1.0}, {-inf, 0.0, 1.0}, {0.0, -0.0, 1.0}, {-3.0, 0.0, 1.0},
    // pow(x, y) is a NaN for finite x < 0 and finite non-integer y.
    {-8.0, 0.25, nan}, {-0.5, 0.5, nan}, {-3.0, -2.5, nan},
    // pow(x, -inf) is +inf for |x| < 1 and +0 for |x| > 1.
    {0.5, -inf, inf}, {-0.5, -inf, inf}, {2.0, -inf, 0.0}, {-2.0, -inf, 0.0},
    // pow(x, +inf) is +0 for |x| < 1 and +inf for |x| > 1.
    {0.5, inf, 0.0}, {-0.5, inf, 0.0}, {2.0, inf, inf}, {-2.0, inf, inf},
    // pow(-inf, y): -0, +0, -inf, +inf for y < 0 odd, y < 0 other, y > 0 odd, y > 0 other.
    {-inf, -3.0, -0.0}, {-inf, -2.0, 0.0}, {-inf, -0.5, 0.0},
    {-inf, 3.0, -inf}, {-inf, 2.0, inf}, {-inf, 0.5, inf},
    // pow(+inf, y) is +0 for y < 0 and +inf for y > 0.
    {inf, -1.0, 0.0}, {inf, -0.5, 0.0}, {inf, 0.5, inf}, {inf, 3.0, inf},
    // A NaN argument otherwise gives a NaN.
    {nan, 1.0, nan}, {2.0, nan, nan}, {nan, nan, nan}, {-1.0, nan, nan}, {0.0, nan, nan},
    // |x| == 1 with an integer exponent keeps rule 8's sign without the general path.
    {-1.0, 3.0, -1.0}, {-1.0, -2.0, 1.0}, {-1.0, 0x1p60, 1.0}, {-1.0, 0x1.fffffep23, -1.0},
    // The largest finite exponent is an even integer, so y ln |x| saturates by sign alone.
    {2.0, 0x1p127, inf}, {-2.0, 0x1p127, inf}, {0.5, 0x1p127, 0.0}, {-0.5, 0x1p127, 0.0},
    {2.0, -0x1p127, 0.0}, {0.5, -0x1p127, inf},
    // Exponents past 2^53 are even, so a negative base gives a positive magnitude.
    {-2.0, 0x1p60, inf}, {-2.0, -0x1p60, 0.0}, {-0.5, 0x1p60, 0.0}, {-0.5, -0x1p60, inf},
    {-inf, 0x1p60, inf},
});

template <class Float>
[[nodiscard]] typename Word<Float>::Type canonical_nan() {
    if constexpr (sizeof(Float) == 4) {
        return canonical_nan_32;
    } else {
        return canonical_nan_64;
    }
}

template <class Float>
void check_special_rows() {
    for (const SpecialRow& row : special_rows) {
        const auto x = static_cast<Float>(row.x);
        const auto y = static_cast<Float>(row.y);
        const Float got = math::pow(x, y);
        CAPTURE(row.x);
        CAPTURE(row.y);
        if (std::isnan(row.expected)) {
            CHECK(bits(got) == canonical_nan<Float>());
        } else {
            CHECK(bits(got) == bits(static_cast<Float>(row.expected)));
        }
    }
}

TEST_CASE("pow_special_values_follow_c23_f_10_4_5_in_f64") {
    check_special_rows<f64>();
    // The largest finite double as the exponent, which the shared table cannot hold in f32.
    constexpr f64 largest = std::numeric_limits<f64>::max();
    CHECK(math::pow(2.0, largest) == inf);
    CHECK(math::pow(-2.0, largest) == inf);
    CHECK(math::pow(0.5, largest) == 0.0);
    CHECK(math::pow(2.0, -largest) == 0.0);
    CHECK(bits(math::pow(-0.0, largest)) == bits(0.0));
}

TEST_CASE("pow_special_values_follow_c23_f_10_4_5_in_f32") {
    check_special_rows<f32>();
}

template <class Float, class Word, usize Count>
void check_pow_oracle(const std::array<PowOracleCase<Word>, Count>& cases, Word ulp_max) {
    Word worst = 0;
    for (const auto& entry : cases) {
        const auto x = std::bit_cast<Float>(entry.x);
        const auto y = std::bit_cast<Float>(entry.y);
        const Float actual = math::pow(x, y);
        const Word got = std::bit_cast<Word>(actual);
        const Word want = entry.expected;
        CAPTURE(x);
        CAPTURE(y);
        if (!std::isfinite(std::bit_cast<Float>(want)) || !std::isfinite(actual) || actual == 0 ||
            std::bit_cast<Float>(want) == 0) {
            CHECK(got == want);
        } else {
            const Word distance = got > want ? got - want : want - got;
            worst = distance > worst ? distance : worst;
            CHECK(distance <= ulp_max);
        }
    }
    MESSAGE("worst ulp against MPFR: " << static_cast<u64>(worst));
}

TEST_CASE("pow_f32_matches_mpfr_exactly") {
    check_pow_oracle<f32>(oracle_pow_32, u32{0});
}

TEST_CASE("pow_f64_matches_mpfr_exactly") {
    check_pow_oracle<f64>(oracle_pow_64, u64{0});
}

template <class Float, class Word, usize Count>
void check_batch_on_oracle(const std::array<PowOracleCase<Word>, Count>& cases) {
    std::vector<Float> xs(Count);
    std::vector<Float> ys(Count);
    std::vector<Float> out(Count);
    for (usize index = 0; index < Count; ++index) {
        xs[index] = std::bit_cast<Float>(cases[index].x);
        ys[index] = std::bit_cast<Float>(cases[index].y);
    }
    math::pow(std::span<const Float>(xs), std::span<const Float>(ys), std::span<Float>(out));
    for (usize index = 0; index < Count; ++index) {
        CAPTURE(xs[index]);
        CAPTURE(ys[index]);
        CHECK(bits(out[index]) == bits(math::pow(xs[index], ys[index])));
    }
}

TEST_CASE("pow_batch_matches_scalar_bit_for_bit_on_the_oracle_cases") {
    check_batch_on_oracle<f32>(oracle_pow_32);
    check_batch_on_oracle<f64>(oracle_pow_64);
}

// Random words reach every class (NaN payloads, subnormals, infinities); in-range pairs reach the
// general path, which random words mostly saturate.
template <class Float>
void check_batch_on_random(u32 seed) {
    using W = typename Word<Float>::Type;
    constexpr usize count = 1u << 14;
    std::mt19937_64 engine(seed);
    std::uniform_real_distribution<f64> unit(0.0, 1.0);
    const f64 exponent_max = sizeof(Float) == 4 ? 126.0 : 1022.0;
    const f64 log_max = sizeof(Float) == 4 ? 88.0 : 709.0;
    std::vector<Float> xs(count);
    std::vector<Float> ys(count);
    std::vector<Float> out(count);
    for (usize index = 0; index < count; ++index) {
        if (index % 2 == 0) {
            xs[index] = std::bit_cast<Float>(static_cast<W>(engine()));
            ys[index] = std::bit_cast<Float>(static_cast<W>(engine()));
        } else {
            const f64 x = std::exp2(exponent_max * (2.0 * unit(engine) - 1.0));
            const f64 t = log_max * (2.0 * unit(engine) - 1.0);
            xs[index] = static_cast<Float>(index % 6 == 1 ? -x : x);
            ys[index] = static_cast<Float>(index % 6 == 1 ? std::round(t / std::log(x))
                                                          : t / std::log(x));
        }
    }
    math::pow(std::span<const Float>(xs), std::span<const Float>(ys), std::span<Float>(out));
    usize mismatch_count = 0;
    for (usize index = 0; index < count; ++index) {
        mismatch_count += bits(out[index]) != bits(math::pow(xs[index], ys[index])) ? 1 : 0;
    }
    CHECK(mismatch_count == 0);
}

TEST_CASE("pow_batch_matches_scalar_bit_for_bit_on_random_inputs") {
    check_batch_on_random<f32>(0x5eed1u);
    check_batch_on_random<f64>(0x5eed2u);
}

// Word-wise FNV folding, as test_golden.cpp does, so byte order and padding never enter the digest.
template <class Float, class Word, usize Count>
void hash_pow(u64& hash, const std::array<PowOracleCase<Word>, Count>& cases) {
    for (const auto& entry : cases) {
        const Float got = math::pow(std::bit_cast<Float>(entry.x), std::bit_cast<Float>(entry.y));
        hash = (hash ^ static_cast<u64>(bits(got))) * 1099511628211ull;
    }
}

// MPFR oracle digest: bit-identical replay across machines.
TEST_CASE("pow_matches_the_committed_cross_platform_hash") {
    u64 hash = 14695981039346656037ull;
    hash_pow<f32>(hash, oracle_pow_32);
    hash_pow<f64>(hash, oracle_pow_64);
    CHECK(hash == 0x3db8a0e3387ef102ull);
}

TEST_CASE("pow_batch_handles_odd_lengths_and_the_vec4_form") {
    const std::array<f64, 3> xs = {2.0, -2.0, 0.5};
    const std::array<f64, 3> ys = {0.5, 3.0, -inf};
    std::array<f64, 3> out{};
    math::pow(std::span<const f64>(xs), std::span<const f64>(ys), std::span<f64>(out));
    for (usize index = 0; index < xs.size(); ++index) {
        CHECK(bits(out[index]) == bits(math::pow(xs[index], ys[index])));
    }
    const math::Vec4 x{.x = 2.0f, .y = -0.0f, .z = 10.0f, .w = -8.0f};
    const math::Vec4 y{.x = 0.5f, .y = -1.0f, .z = 38.5f, .w = 0.25f};
    const math::Vec4 got = math::pow(x, y);
    CHECK(bits(got.x) == bits(math::pow(x.x, y.x)));
    CHECK(bits(got.y) == bits(math::pow(x.y, y.y)));
    CHECK(bits(got.z) == bits(math::pow(x.z, y.z)));
    CHECK(bits(got.w) == canonical_nan_32);
}

// Runs every f64 fixture case through the N-lane kernel, each lane a different case.
template <usize N>
void check_lanes_match_scalar() {
    using Lanes = math::pow_detail::f64xN<N>;
    for (usize first = 0; first < oracle_pow_64.size(); ++first) {
        Lanes x{};
        Lanes y{};
        for (usize lane = 0; lane < N; ++lane) {
            const auto& entry = oracle_pow_64[(first + lane) % oracle_pow_64.size()];
            x[lane] = std::bit_cast<f64>(entry.x);
            y[lane] = std::bit_cast<f64>(entry.y);
        }
        const Lanes got = math::pow_detail::pow_lanes<N>(x, y);
        for (usize lane = 0; lane < N; ++lane) {
            CAPTURE(x[lane]);
            CAPTURE(y[lane]);
            CHECK(bits(static_cast<f64>(got[lane])) ==
                  bits(math::pow(static_cast<f64>(x[lane]), static_cast<f64>(y[lane]))));
        }
    }
}

TEST_CASE("pow_lanes_match_scalar_bit_for_bit_at_2_4_and_8_lanes") {
    check_lanes_match_scalar<2>();
    check_lanes_match_scalar<4>();
    check_lanes_match_scalar<8>();
}

TEST_CASE("pow_batch_writes_in_place_when_out_is_an_input") {
    std::vector<f64> xs(oracle_pow_64.size());
    std::vector<f64> ys(oracle_pow_64.size());
    for (usize index = 0; index < xs.size(); ++index) {
        xs[index] = std::bit_cast<f64>(oracle_pow_64[index].x);
        ys[index] = std::bit_cast<f64>(oracle_pow_64[index].y);
    }
    const std::vector<f64> inputs = xs;
    math::pow(std::span<const f64>(xs), std::span<const f64>(ys), std::span<f64>(xs));
    for (usize index = 0; index < xs.size(); ++index) {
        CHECK(bits(xs[index]) == bits(math::pow(inputs[index], ys[index])));
    }
}


// First lines from CORE-MATH powf.wc and pow.wc at 50eb354; expected bits from MPFR pow.
constexpr auto powf_worst_sample = std::to_array<std::array<u32, 3>>({
    {0x3f882c00u, 0x5fd00000u, 0x7f800000u},
    {0x3f882c00u, 0xdfd00000u, 0x00000000u},
    {0xbfa00000u, 0x49634c90u, 0xff800000u},
    {0x80000000u, 0xc99b0008u, 0xff800000u},
    {0x803fc1ffu, 0xc9283990u, 0xff800000u},
    {0xbfa003feu, 0x48fd4b80u, 0x7f800000u},
});

constexpr auto pow_worst_sample = std::to_array<std::array<u64, 3>>({
    {0x431c4269c893fd34ull, 0x3fd4000000000000ull, 0x40ed79ca618b9632ull},
    {0x3feffffffffffffcull, 0x3fdfffffffffffffull, 0x3feffffffffffffeull},
    {0x3feae37ed1670326ull, 0x3fef967df66a2020ull, 0x3feaf2f1054bc4b4ull},
});

TEST_CASE("pow_matches_mpfr_on_core_math_worst_case_samples") {
    for (const auto& row : powf_worst_sample) {
        const f32 x = std::bit_cast<f32>(row[0]);
        const f32 y = std::bit_cast<f32>(row[1]);
        CHECK(bits(math::pow(x, y)) == row[2]);
    }
    for (const auto& row : pow_worst_sample) {
        const f64 x = std::bit_cast<f64>(row[0]);
        const f64 y = std::bit_cast<f64>(row[1]);
        CHECK(bits(math::pow(x, y)) == row[2]);
    }
}


#if defined(HX_POSIX)
TEST_CASE("pow_batch_traps_on_an_output_that_partly_overlaps_an_input") {
    CHECK(test::child_rejects([] {
        std::array<f64, 5> values = {2.0, 3.0, 4.0, 5.0, 6.0};
        math::pow(std::span<const f64>(values.data(), 4), std::span<const f64>(values.data(), 4),
                  std::span<f64>(values.data() + 1, 4));
    }));
}
#endif

}
