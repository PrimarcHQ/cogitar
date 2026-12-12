#include "cogitar/base/cpu.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/simd_vectors.hpp"
#include "cogitar/math/transcendental.hpp"
#include "cogitar/math/vec.hpp"
#include "hx/test/test.hpp"
#include "oracle_cases.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ostream>
#include <string_view>

namespace {

using namespace hx;
using namespace hx::test;

constexpr std::array names{"asin", "acos", "atan", "atan2"};
constexpr u64 hash_begin = 14695981039346656037ull;

struct ReplayDigests {
    u64 combined = hash_begin;
    std::array<u64, names.size()> functions{hash_begin, hash_begin, hash_begin, hash_begin};

    void add(usize op, u64 bits) {
        combined = (combined ^ bits) * 1099511628211ull;
        functions[op] = (functions[op] ^ bits) * 1099511628211ull;
    }
};

template <class Word>
struct HardCase {
    const char* label;
    usize op;
    Word y, x, expected;
};

#include "inverse_trig_replay.inc"

template <class T>
T call(usize op, T y, T x) {
    using math::acos;
    using math::asin;
    using math::atan;
    using math::atan2;
    using simd::acos;
    using simd::asin;
    using simd::atan;
    using simd::atan2;
    switch (op) {
    case 0:
        return asin(y);
    case 1:
        return acos(y);
    case 2:
        return atan(y);
    default:
        return atan2(y, x);
    }
}

template <class Float, class Word>
u64 oracle_error(usize op, Word y_word, Word x_word, Word expected) {
    const auto y = std::bit_cast<Float>(y_word);
    const auto x = std::bit_cast<Float>(x_word);
    const Float result = call(op, y, x);
    const auto bits = std::bit_cast<Word>(result);
    CAPTURE(std::string_view(names[op]));
    CAPTURE(y_word);
    CAPTURE(x_word);
    CAPTURE(expected);
    CHECK(bits == expected);
    return bits > expected ? bits - expected : expected - bits;
}

template <class Float, class Word, usize UnaryCount, usize PairCount>
void check_oracle(const std::array<std::array<Word, 4>, UnaryCount>& unary,
                  const std::array<std::array<Word, 3>, PairCount>& pairs) {
    std::array<u64, names.size()> worst{};
    for (const auto& [arg, asin_word, acos_word, atan_word] : unary) {
        const std::array expected{asin_word, acos_word, atan_word};
        for (usize op = 0; op < expected.size(); ++op) {
            worst[op] = std::max(worst[op], oracle_error<Float>(op, arg, Word{}, expected[op]));
        }
    }
    for (const auto& [y_word, x_word, expected] : pairs) {
        worst[3] = std::max(worst[3], oracle_error<Float>(3, y_word, x_word, expected));
    }
    for (usize op = 0; op < worst.size(); ++op) {
        std::printf("inverse trig f%zu %s: worst %" PRIu64 " ulp to rounded MPFR\n",
                    sizeof(Float) * 8, names[op], worst[op]);
    }
}

template <class Vec, class Word, usize Lanes>
void compare_batch(usize op, const std::array<Word, Lanes>& words_y,
                   const std::array<Word, Lanes>& words_x, ReplayDigests& digest, bool dump) {
    using Float = decltype(Vec::x);
    using Floats = std::array<Float, Lanes>;
    const auto actual = std::bit_cast<std::array<Word, Lanes>>(
        call(op, std::bit_cast<Vec>(words_y), std::bit_cast<Vec>(words_x)));
    const Floats y = std::bit_cast<Floats>(words_y);
    const Floats x = std::bit_cast<Floats>(words_x);
    for (usize lane = 0; lane < Lanes; ++lane) {
        const Word want = std::bit_cast<Word>(call(op, y[lane], x[lane]));
        if (actual[lane] != want) {
            CAPTURE(names[op]);
            CAPTURE(lane);
            CAPTURE(words_y[lane]);
            CAPTURE(words_x[lane]);
            CHECK(actual[lane] == want);
        }
        digest.add(op, actual[lane]);
        if (dump) {
            constexpr int digits = 2 * sizeof(Word);
            std::printf("inverse-trig-bits f%zu.%s %0*" PRIx64 " %0*" PRIx64 " %0*" PRIx64 "\n",
                        sizeof(Word) * 8, names[op], digits, static_cast<u64>(words_y[lane]),
                        digits, static_cast<u64>(words_x[lane]), digits,
                        static_cast<u64>(actual[lane]));
        }
    }
}

template <class Vec, class Word, usize UnaryCount, usize PairCount>
ReplayDigests check_batch(const std::array<std::array<Word, 4>, UnaryCount>& unary,
                          const std::array<std::array<Word, 3>, PairCount>& pairs) {
    using Float = decltype(Vec::x);
    constexpr usize lanes = sizeof(Vec) / sizeof(Float);
    constexpr std::string_view width = sizeof(Word) == sizeof(u32) ? "f32." : "f64.";
    const char* setting = std::getenv("COGITAR_INVERSE_TRIG_DUMP");
    const std::string_view filter = setting ? setting : "";
    const auto dump = [filter, width](usize op) {
        return filter.starts_with(width) && filter.substr(width.size()) == names[op];
    };
    std::array<Word, lanes> y{}, x{};
    ReplayDigests digest;
    for (usize index = 0; index < unary.size(); index += lanes) {
        for (usize lane = 0; lane < lanes; ++lane) {
            y[lane] = unary[(index + lane) % unary.size()][0];
        }
        for (usize op = 0; op < 3; ++op) {
            compare_batch<Vec>(op, y, x, digest, dump(op));
        }
    }
    for (usize index = 0; index < pairs.size(); index += lanes) {
        for (usize lane = 0; lane < lanes; ++lane) {
            const auto& pair = pairs[(index + lane) % pairs.size()];
            y[lane] = pair[0];
            x[lane] = pair[1];
        }
        compare_batch<Vec>(3, y, x, digest, dump(3));
    }

    MathRandom random(0x8b27u);
    auto random_bits = [&] {
        if constexpr (sizeof(Word) == sizeof(u64)) {
            const u64 high = random.next_u32();
            return (high << 32u) | random.next_u32();
        } else {
            return random.next_u32();
        }
    };
    constexpr Word sign = Word{1} << (8 * sizeof(Word) - 1);
    constexpr Word one = std::bit_cast<Word>(Float{1});
    constexpr Word fraction = std::bit_cast<Word>(Float{2}) - one - 1;
    constexpr Word half = std::bit_cast<Word>(Float{0.5});
    constexpr usize random_lanes = 64 * 1024;
    for (usize index = 0; index < random_lanes / lanes; ++index) {
        for (usize lane = 0; lane < lanes; ++lane) {
            y[lane] = random_bits();
            x[lane] = random_bits();
            // Keep some random lanes in-domain and mix them with arbitrary bit patterns.
            if (lane % 2 == 0) {
                y[lane] = (y[lane] & (sign | fraction)) | half;
                x[lane] = (x[lane] & (sign | fraction)) | one;
            }
        }
        for (usize op = 0; op < names.size(); ++op) {
            compare_batch<Vec>(op, y, x, digest, dump(op));
        }
    }
    return digest;
}

TEST_CASE("inverse_trig_matches_mpfr_in_both_precisions") {
    const cpu::ScopedFpExceptionMask exceptions;
    check_oracle<f32>(oracle_inverse_trig_32, oracle_atan2_32);
    check_oracle<f64>(oracle_inverse_trig_64, oracle_atan2_64);
}

template <class Float, class Word, usize Count>
void check_hard_cases(const std::array<HardCase<Word>, Count>& cases) {
    for (const auto& row : cases) {
        CAPTURE(std::string_view(row.label));
        oracle_error<Float>(row.op, row.y, row.x, row.expected);
    }
}

TEST_CASE("inverse_trig_hard_rounding_cases_match_mpfr") {
    const cpu::ScopedFpExceptionMask exceptions;
    check_hard_cases<f32>(hard_mpfr_32);
    check_hard_cases<f64>(hard_mpfr_64);
}

TEST_CASE("inverse_trig_rounds_windows_fma_regressions_like_mpfr") {
    const cpu::ScopedFpExceptionMask exceptions;
    check_hard_cases<f32>(windows_fma_mpfr_32);
    check_hard_cases<f64>(windows_fma_mpfr_64);
}

TEST_CASE("inverse_trig_batch_matches_scalar_and_cross_platform_digest") {
    const cpu::ScopedFpExceptionMask exceptions;
    const ReplayDigests hash32 = check_batch<math::Vec4>(oracle_inverse_trig_32, oracle_atan2_32);
    const ReplayDigests hash64 = check_batch<simd::Vec2d>(oracle_inverse_trig_64, oracle_atan2_64);
    std::printf("inverse trig replay: f32 %016" PRIx64 ", f64 %016" PRIx64 "\n",
                hash32.combined, hash64.combined);
    CHECK(hash32.combined == replay_mpfr_32.combined);
    CHECK(hash64.combined == replay_mpfr_64.combined);
    for (usize op = 0; op < names.size(); ++op) {
        CAPTURE(std::string_view(names[op]));
        std::printf("inverse trig replay %s: f32 %016" PRIx64 ", f64 %016" PRIx64 "\n",
                    names[op], hash32.functions[op], hash64.functions[op]);
        CHECK(hash32.functions[op] == replay_mpfr_32.functions[op]);
        CHECK(hash64.functions[op] == replay_mpfr_64.functions[op]);
    }
}

TEST_CASE("inverse_trig_preserves_odd_symmetry_and_complementary_angles") {
    constexpr f64 half_pi = 0x1.921fb54442d18p+0;
    constexpr f64 error = 6.0 * 0x1p-52;
    for (const auto& row : oracle_inverse_trig_64) {
        const f64 x = std::bit_cast<f64>(row[0]);
        if (std::isnan(x)) {
            continue;
        }
        CHECK(std::bit_cast<u64>(math::atan(-x)) == std::bit_cast<u64>(-math::atan(x)));
        if (std::fabs(x) <= 1) {
            CHECK(std::bit_cast<u64>(math::asin(-x)) == std::bit_cast<u64>(-math::asin(x)));
            CHECK(std::fabs((math::asin(x) + math::acos(x)) - half_pi) <= error);
        }
    }
}

}
