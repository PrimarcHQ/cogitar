#include "fast_f64_cases.hpp"
#include "hx/test/test.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <ostream>
#include <string_view>
#include <vector>

using namespace hx;
namespace cases = hx::test::fast_f64;

namespace {

constexpr usize dense_count = (1 << 17) + 3;
constexpr f64 nan_value = std::numeric_limits<f64>::quiet_NaN();
constexpr f64 nan_payload = std::bit_cast<f64>(u64{0x7ff8000000000137});
constexpr f64 tiny = std::numeric_limits<f64>::denorm_min();
constexpr std::array special{-cases::inf, cases::inf, nan_payload, -0.0, 0.0, -tiny, tiny,
    -0x0.fffffffffffffp-1022, 0x0.fffffffffffffp-1022, -1000.0, 1000.0,
    -709.0, cases::exp_high, 0x1.62e42fefa39f0p+9, -32.01, 32.01, -1.01, 1.01,
    cases::normal_min, cases::max};

void check_accuracy(const auto& fn, const auto& a, const auto&... b) {
    const std::string_view name(fn.name);
    CAPTURE(name);
    std::vector<f64> out(a.size());
    fn.fast_batch(a, b..., out);
    u64 scalar_max = 0, batch_max = 0;
    for (usize i = 0; i < a.size(); ++i) {
        const f64 exact = fn.oracle(a[i], b[i]...);
        scalar_max = std::max(scalar_max, cases::ulps(fn.approximation(a[i], b[i]...), exact));
        batch_max = std::max(batch_max, cases::ulps(out[i], exact));
    }
    MESSAGE(name, " scalar/batch max ULP: ", scalar_max, "/", batch_max);
    CHECK(scalar_max <= 4);
    CHECK(batch_max <= 4);
}

void check_value(const auto& fn, f64 actual, f64 a, auto... b) {
    const f64 exact = fn.oracle(a, b...);
    const bool pow_identity = fn.kind == cases::Kind::pow && (a == 1 || ((b == 0) || ...));
    if (!cases::in_domain(fn.kind, a, b...) || exact == 0 || a == 0 || pow_identity) {
        CHECK(cases::bits(actual) == cases::bits(exact));
    } else {
        CHECK(cases::ulps(actual, exact) <= 4);
    }
}

}

TEST_CASE("fast f64 unary scalar and selected batch agree with the oracle within four ulps") {
    for (const auto& fn : cases::unary) {
        std::vector<f64> a(dense_count);
        for (usize i = 0; i < a.size(); ++i) a[i] = cases::stratified(fn, i);
        cases::hard_cases(fn, [&](f64 x) { a.push_back(x); });
        check_accuracy(fn, a);
    }
}

TEST_CASE("fast f64 binary scalar and selected batch agree with the oracle within four ulps") {
    for (const auto& fn : cases::binary) {
        std::vector<f64> a(dense_count), b(dense_count);
        for (usize i = 0; i < a.size(); ++i) {
            const auto [x, y] = cases::stratified(fn, i);
            a[i] = x;
            b[i] = y;
        }
        cases::hard_cases(fn, [&](f64 x, f64 y) { a.push_back(x); b.push_back(y); });
        check_accuracy(fn, a, b);
    }
}

TEST_CASE("fast f64 unary spans preserve special values and the aliased input") {
    for (const auto& fn : cases::unary) {
        CAPTURE(fn.name);
        auto in = cases::samples(53, fn.low, fn.high, 45);
        std::copy(special.begin(), special.end(), in.begin() + 13);
        std::fill_n(in.begin() + 33, 8, -0.0);
        std::fill_n(in.begin() + 41, 8, 0.0);
        auto out = in;
        fn.fast_batch(out, out);
        for (usize i = 0; i < in.size(); ++i) {
            check_value(fn, fn.approximation(in[i]), in[i]);
            check_value(fn, out[i], in[i]);
        }
    }
}

TEST_CASE("fast f64 binary spans preserve special values and may alias either input") {
    for (const auto& fn : cases::binary) {
        CAPTURE(fn.name);
        for (const bool alias_rhs : {false, true}) {
            for (const f64 x : special) {
                auto a = cases::samples(35, fn.low, fn.high, 45);
                auto b = cases::samples(35, fn.rhs_low, fn.rhs_high, 90);
                std::fill_n(a.begin() + 8, special.size(), x);
                std::copy(special.begin(), special.end(), b.begin() + 8);
                const auto input_a = a, input_b = b;
                auto& out = alias_rhs ? b : a;
                fn.fast_batch(a, b, out);
                for (usize i = 0; i < out.size(); ++i) {
                    const f64 lhs = input_a[i], rhs = input_b[i];
                    check_value(fn, fn.approximation(lhs, rhs), lhs, rhs);
                    check_value(fn, out[i], lhs, rhs);
                }
            }
        }
        const auto input = cases::samples(35, 0.5, 1, 106);
        auto out = input;
        fn.fast_batch(out, out, out);
        for (usize i = 0; i < out.size(); ++i) check_value(fn, out[i], input[i], input[i]);
    }
}

TEST_CASE("fast f64 spans write exactly the requested length including vector tails") {
    const auto check = [](const auto& fn, const auto& a, const auto&... b) {
        CAPTURE(fn.name);
        for (usize count = 0; count <= 17; ++count) {
            std::array<f64, 19> out;
            out.fill(nan_value);
            const auto input = [count](const auto& v) { return cases::Input(v).first(count); };
            fn.fast_batch(input(a), input(b)..., cases::Output(out).first(count));
            for (usize i = 0; i < count; ++i) check_value(fn, out[i], a[i], b[i]...);
            CHECK(std::isnan(out[count]));
        }
    };
    for (const auto& fn : cases::unary) check(fn, cases::samples(19, fn.low, fn.high, 45));
    for (const auto& fn : cases::binary) {
        check(fn, cases::samples(19, fn.low, fn.high, 45),
              cases::samples(19, fn.rhs_low, fn.rhs_high, 90));
    }
}

TEST_CASE("ordinary f64 batches retain scalar oracle bits even when fast batch differs") {
    CHECK(math::fast::batch_kernel_tier() == math::batch_kernel_tier());
    bool witnessed_difference = false;
    const auto verify = [&](const auto& fn, const auto& a, const auto&... b) {
        CAPTURE(fn.name);
        std::vector<f64> ordinary(a.size()), approximate(a.size());
        fn.fast_batch(a, b..., approximate);
        fn.ordinary_batch(a, b..., ordinary);
        bool exact = true;
        for (usize i = 0; i < a.size(); ++i) {
            exact &= cases::bits(ordinary[i]) == cases::bits(fn.oracle(a[i], b[i]...));
            witnessed_difference |= cases::bits(ordinary[i]) != cases::bits(approximate[i]);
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
