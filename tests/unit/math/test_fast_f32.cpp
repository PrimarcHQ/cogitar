#include "cogitar/base/cpu.hpp"
#include "fast_f32_cases.hpp"
#include "hx/test/test.hpp"

#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <limits>
#include <ostream>
#include <string_view>
#include <utility>

using namespace hx;
namespace cases = hx::test::fast_f32;

namespace {

u32 bits(f32 x) { return std::bit_cast<u32>(x); }

u32 ulps(f32 a, f32 b) {
    const auto ordered = [](f32 x) {
        const u32 word = bits(x);
        return word >> 31 ? ~word : word | 0x80000000u;
    };
    if (!std::isfinite(a) || !std::isfinite(b)) return std::numeric_limits<u32>::max();
    const u32 x = ordered(a), y = ordered(b);
    return x > y ? x - y : y - x;
}

// Sweep exponent strata independently of the uniform value sample.
std::vector<f32> word_sample() {
    std::vector<f32> out;
    for (u32 exponent = 0; exponent < 255; ++exponent) {
        for (u32 mantissa = 0; mantissa < 0x800000; mantissa += 0x203) {
            const f32 x = std::bit_cast<f32>((exponent << 23) | mantissa);
            out.push_back(x);
            out.push_back(-x);
        }
    }
    return out;
}

void neighbours(std::vector<f32>& out, f32 centre) {
    f32 x = centre, y = centre;
    for (int i = 0; i < 32; ++i) {
        out.push_back(x);
        out.push_back(y);
        x = std::nextafter(x, -std::numeric_limits<f32>::infinity());
        y = std::nextafter(y, std::numeric_limits<f32>::infinity());
    }
}

constexpr usize dense_count = (1 << 20) + 3;
constexpr f32 inf = std::numeric_limits<f32>::infinity();
constexpr f32 nan_value = std::numeric_limits<f32>::quiet_NaN();

}

TEST_CASE("fast f32 unary scalar and selected batch stay within four ulps") {
    const auto words = word_sample();
    for (const auto& fn : cases::unary) {
        const std::string_view name(fn.name);
        auto a = cases::samples(dense_count, fn.low, fn.high, 0x4da1u);
        if (name == "sin" || name == "cos" || name == "tan") {
            for (int q = -40; q <= 40; ++q) {
                neighbours(a, static_cast<f32>(q * 0x1.921fb54442d18p-1));
            }
        }
        for (const f32 x : {fn.low, fn.high, -0.5f, -0.0f, 0.0f, 0.5f, 1.0f}) neighbours(a, x);
        for (const f32 x : words) {
            if (name == "atan" || (name == "log" ? x >= std::numeric_limits<f32>::min() :
                                   x >= fn.low && x <= fn.high)) a.push_back(x);
        }
        auto out = std::vector<f32>(a.size());
        fn.fast_batch(a, out);
        u32 scalar_max = 0, batch_max = 0;
        for (usize i = 0; i < a.size(); ++i) {
            const f32 exact = fn.oracle(a[i]);
            if (!std::isfinite(exact)) continue;
            scalar_max = std::max(scalar_max, ulps(fn.approximation(a[i]), exact));
            batch_max = std::max(batch_max, ulps(out[i], exact));
        }
        CAPTURE(name);
        MESSAGE(name, " scalar/batch max ULP: ", scalar_max, "/", batch_max);
        CHECK(scalar_max <= 4);
        CHECK(batch_max <= 4);
    }
}

TEST_CASE("fast f32 binary scalar and selected batch stay within four ulps") {
    for (const auto& fn : cases::binary) {
        const std::string_view name(fn.name);
        auto a = cases::samples(dense_count, fn.low, fn.high, 0x8533u);
        auto b = cases::samples(dense_count, fn.rhs_low, fn.rhs_high, 0x5c19u);
        if (name == "atan2") {
            test::MathRandom random(0x7854u);
            const auto normal = [&] {
                const u32 word = random.next_u32();
                return std::bit_cast<f32>((word & 0x807fffffu) | (((word >> 23) % 254 + 1) << 23));
            };
            for (usize i = 0; i < dense_count; ++i) {
                a.push_back(normal());
                b.push_back(normal());
            }
        } else {
            auto bases = cases::samples(dense_count, 0.4f, 2.5f, 0x631eu);
            auto exponents = cases::samples(dense_count, -2, 2, 0x937cu);
            a.insert(a.end(), bases.begin(), bases.end());
            b.insert(b.end(), exponents.begin(), exponents.end());
        }
        auto out = std::vector<f32>(a.size());
        fn.fast_batch(a, b, out);
        u32 scalar_max = 0, batch_max = 0;
        for (usize i = 0; i < a.size(); ++i) {
            const f32 exact = fn.oracle(a[i], b[i]);
            scalar_max = std::max(scalar_max, ulps(fn.approximation(a[i], b[i]), exact));
            batch_max = std::max(batch_max, ulps(out[i], exact));
        }
        CAPTURE(name);
        MESSAGE(name, " scalar/batch max ULP: ", scalar_max, "/", batch_max);
        CHECK(scalar_max <= 4);
        CHECK(batch_max <= 4);
    }
}

TEST_CASE("fast f32 preserves special values and exact aliasing") {
    constexpr f32 subnormal_max = 0x0.fffffep-126f;
    const std::array special{-inf, inf, nan_value, -0.0f, 0.0f, -100.0f, 100.0f, -1.01f, 1.01f,
                             -FLT_TRUE_MIN, FLT_TRUE_MIN, -subnormal_max, subnormal_max};
    for (const auto& fn : cases::unary) {
        CAPTURE(fn.name);
        std::array<f32, 35> zeros{}, results{};
        for (usize i = 0; i < zeros.size(); ++i) zeros[i] = i % 2 ? -0.0f : 0.0f;
        fn.fast_batch(zeros, results);
        for (usize i = 0; i < zeros.size(); ++i) {
            CHECK(bits(results[i]) == bits(fn.oracle(zeros[i])));
        }
        auto inout = cases::samples(35, fn.low, fn.high, 45);
        std::copy(special.begin(), special.end(), inout.begin() + 13);
        const auto input = inout;
        fn.fast_batch(inout, inout);
        for (usize i = 0; i < input.size(); ++i) {
            const f32 x = input[i], exact = fn.oracle(x);
            const std::string_view name(fn.name);
            if (!std::isfinite(x) || !std::isfinite(exact) || x == 0 ||
                ((name == "sin" || name == "cos" || name == "tan") && std::abs(x) > 32) ||
                (name == "exp" && std::abs(x) > 80)) {
                CHECK(bits(fn.approximation(x)) == bits(exact));
                CHECK(bits(inout[i]) == bits(exact));
            } else {
                CHECK(ulps(inout[i], exact) <= 4);
            }
        }
    }
    for (const auto& fn : cases::binary) {
        CAPTURE(fn.name);
        for (const bool alias_rhs : {false, true}) {
            for (const f32 x : special) {
                auto a = cases::samples(35, fn.low, fn.high, 45);
                auto b = cases::samples(35, fn.rhs_low, fn.rhs_high, 90);
                std::fill_n(a.begin() + 16, special.size(), x);
                std::copy(special.begin(), special.end(), b.begin() + 16);
                const auto input_a = a, input_b = b;
                auto& out = alias_rhs ? b : a;
                fn.fast_batch(a, b, out);
                for (usize i = 16; i < 16 + special.size(); ++i) {
                    const f32 y = input_b[i];
                    const f32 exact = fn.oracle(x, y);
                    const bool fallback = std::string_view(fn.name) == "pow" ?
                        !(x >= 0.4f && x <= 2.5f && std::abs(y) <= 2) :
                        !(std::isnormal(x) && std::isnormal(y));
                    if (fallback) {
                        CHECK(bits(fn.approximation(x, y)) == bits(exact));
                        CHECK(bits(out[i]) == bits(exact));
                    } else {
                        CHECK(ulps(out[i], exact) <= 4);
                    }
                }
            }
        }
    }
}

TEST_CASE("fast f32 pow uses the ordinary result immediately outside the fast domain") {
    const std::array outside{
        std::pair{std::nextafter(0.4f, 0.0f), 1.875f},
        std::pair{std::nextafter(2.5f, inf), -1.875f},
        std::pair{0.4f, std::nextafter(-2.0f, -inf)},
        std::pair{2.5f, std::nextafter(2.0f, inf)},
    };
    for (const auto [x, y] : outside) {
        CAPTURE(x);
        CAPTURE(y);
        std::array<f32, 17> bases, exponents, out;
        bases.fill(x);
        exponents.fill(y);
        math::fast::pow(bases, exponents, out);
        const u32 expected = bits(math::pow(x, y));
        CHECK(bits(math::fast::pow(x, y)) == expected);
        for (const f32 result : out) CHECK(bits(result) == expected);
    }
}

TEST_CASE("fast f32 spans handle empty input, short spans and vector tails") {
    const auto check = [](const auto& fn, const auto& a, const auto&... b) {
        CAPTURE(fn.name);
        std::vector<f32> out(a.size(), nan_value);
        for (const usize count : std::array<usize, 8>{0, 1, 3, 5, 7, 9, 15, 17}) {
            const auto input = [count](const auto& v) { return cases::Input(v).first(count); };
            fn.fast_batch(input(a), input(b)..., cases::Output(out).first(count));
            for (usize i = 0; i < count; ++i) CHECK(ulps(out[i], fn.oracle(a[i], b[i]...)) <= 4);
            CHECK(std::isnan(out[count]));
        }
    };
    for (const auto& fn : cases::unary) check(fn, cases::samples(19, fn.low, fn.high, 45));
    for (const auto& fn : cases::binary) {
        check(fn, cases::samples(19, fn.low, fn.high, 45),
              cases::samples(19, fn.rhs_low, fn.rhs_high, 90));
    }
}

TEST_CASE("ordinary f32 batches retain simulation results even when fast batch differs") {
    CHECK(math::fast::batch_kernel_tier() == math::batch_kernel_tier());
    bool witnessed_difference = false;
    const auto verify = [&](const auto& fn, const auto& a, const auto&... b) {
        CAPTURE(fn.name);
        std::vector<f32> ordinary(a.size()), approximate(a.size());
        fn.fast_batch(a, b..., approximate);
        fn.ordinary_batch(a, b..., ordinary);
        bool exact = true;
        for (usize i = 0; i < a.size(); ++i) {
            exact &= bits(ordinary[i]) == bits(fn.oracle(a[i], b[i]...));
            witnessed_difference |= bits(ordinary[i]) != bits(approximate[i]);
        }
        CHECK(exact);
    };
    for (const auto& fn : cases::unary) verify(fn, cases::samples(1027, fn.low, fn.high, 45));
    for (const auto& fn : cases::binary) {
        verify(fn, cases::samples(1027, fn.low, fn.high, 45),
               cases::samples(1027, fn.rhs_low, fn.rhs_high, 90));
    }
    CHECK(witnessed_difference);
}

TEST_CASE("fast f32 inline scalar paths canonicalize NaNs and preserve infinities, zeros and subnormals") {
    const cpu::ScopedFpExceptionMask exceptions;
    constexpr u32 canonical_nan = 0x7fc00000u;
    constexpr std::array<u32, 12> words{
        0x7fc01234u,  // +qNaN with payload
        0xffc05678u,  // -qNaN with payload
        0x7fa01234u,  // +sNaN
        0xffa05678u,  // -sNaN
        0x7f800000u,  // +inf
        0xff800000u,  // -inf
        0x00000000u,  // +0
        0x80000000u,  // -0
        0x00000001u,  // +min subnormal
        0x80000001u,  // -min subnormal
        0x007fffffu,  // +max subnormal
        0x807fffffu,  // -max subnormal
    };
    const auto expect_unary = [&](const char* name, auto fast_fn, auto exact_fn) {
        CAPTURE(name);
        for (const u32 word : words) {
            const volatile f32 vx = std::bit_cast<f32>(word);
            const f32 x = vx;
            const f32 actual = fast_fn(x);
            const f32 exact = exact_fn(x);
            CAPTURE(word);
            if (std::isnan(exact)) {
                CHECK(bits(actual) == canonical_nan);
            } else if (std::string_view(name) == "log" && word > 0u && word < 0x00800000u) {
                // Positive subnormals use the inline scaled polynomial within 4 ULP.
                CHECK(ulps(actual, exact) <= 4);
            } else if (!std::isfinite(x) || !std::isfinite(exact) || x == 0.0f) {
                CHECK(bits(actual) == bits(exact));
            } else {
                CHECK(ulps(actual, exact) <= 4);
            }
        }
    };
    expect_unary("sin", [](f32 x) { return math::fast::sin(x); },
                 [](f32 x) { return math::sin(x); });
    expect_unary("cos", [](f32 x) { return math::fast::cos(x); },
                 [](f32 x) { return math::cos(x); });
    expect_unary("tan", [](f32 x) { return math::fast::tan(x); },
                 [](f32 x) { return math::tan(x); });
    expect_unary("asin", [](f32 x) { return math::fast::asin(x); },
                 [](f32 x) { return math::asin(x); });
    expect_unary("acos", [](f32 x) { return math::fast::acos(x); },
                 [](f32 x) { return math::acos(x); });
    expect_unary("atan", [](f32 x) { return math::fast::atan(x); },
                 [](f32 x) { return math::atan(x); });
    expect_unary("exp", [](f32 x) { return math::fast::exp(x); },
                 [](f32 x) { return math::exp(x); });
    expect_unary("log", [](f32 x) { return math::fast::log(x); },
                 [](f32 x) { return math::log(x); });

    const auto expect_binary = [&](const char* name, auto fast_fn, auto exact_fn) {
        CAPTURE(name);
        for (const u32 lhs_word : words) {
            for (const u32 rhs_word : {0x3f800000u, 0xbf800000u, 0x00000000u, 0x80000000u,
                                       0x7fc01234u, 0xffc05678u, 0x7fa01234u, 0x7f800000u}) {
                const volatile f32 va = std::bit_cast<f32>(lhs_word);
                const volatile f32 vb = std::bit_cast<f32>(rhs_word);
                const f32 a = va, b = vb;
                const f32 actual = fast_fn(a, b);
                const f32 exact = exact_fn(a, b);
                CAPTURE(lhs_word);
                CAPTURE(rhs_word);
                if (std::isnan(exact)) {
                    CHECK(bits(actual) == canonical_nan);
                } else {
                    CHECK(bits(actual) == bits(exact));
                }
            }
        }
    };
    expect_binary("atan2", [](f32 y, f32 x) { return math::fast::atan2(y, x); },
                  [](f32 y, f32 x) { return math::atan2(y, x); });
    expect_binary("pow", [](f32 x, f32 y) { return math::fast::pow(x, y); },
                  [](f32 x, f32 y) { return math::pow(x, y); });
}
