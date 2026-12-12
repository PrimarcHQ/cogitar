#include "cogitar/base/types.hpp"
#include "hx/test/test.hpp"
#include "oracle_cases.hpp"

#include <array>
#include <bit>
#include <cmath>

namespace {

using namespace hx;
using namespace hx::test;

template <class Float, class Word, usize Count>
void check_ulp(const std::array<OracleCase<Word>, Count>& cases, Word ulp_max) {
    for (const auto& entry : cases) {
        const auto input = std::bit_cast<Float>(entry.arg);
        for (usize op = 0; op < 4; ++op) {
            const Word expected = entry.expected[op];
            const Float actual = transcendental_functions<Float>[op](input);
            const Word bits = std::bit_cast<Word>(actual);
            CAPTURE(op);
            CAPTURE(input);
            if (!std::isfinite(std::bit_cast<Float>(expected)) || !std::isfinite(actual) ||
                actual == 0) {
                CHECK(bits == expected);
            } else {
                CHECK((bits > expected ? bits - expected : expected - bits) <= ulp_max);
            }
        }
    }
}

TEST_CASE("binary32_transcendentals_are_within_one_ulp_of_mpfr") {
    check_ulp<f32>(oracle_32, u32{1});
}

TEST_CASE("binary64_transcendentals_are_within_two_ulp_of_mpfr") {
    check_ulp<f64>(oracle_64, u64{2});
}

}
