#include "fast_f64_cases.hpp"

#include <cstdio>
#include <cstdlib>

#if (defined(__clang__) && defined(HX_CPU_X86)) || __has_builtin(__builtin_assoc_barrier)
extern "C" {
double unfused_leading(double);
double unfused_exp(double);
double unfused_log(double);
double unfused_pow(double, double);
}

namespace {
namespace cases = hx::test::fast_f64;
namespace kernel = hx::math::fast::f64_detail;

struct Comparisons {
    unsigned total = 0, different = 0;

    void check(double actual, double expected) {
        ++total;
        different += cases::bits(actual) != cases::bits(expected);
    }

    void report(const char* name) const {
        std::printf("%s: %u/%u bit mismatches\n", name, different, total);
    }
};

// Reuse of the square in the full polynomial can discourage contraction, and
// the lower terms can absorb a one-ulp change. Observe the leading sum alone too.
HX_NOINLINE double leading(double r) {
    return kernel::exp_pade_start(r).leading;
}
}

int main() {
    constexpr unsigned count = 1u << 20;
    Comparisons lead, exponential, logarithm, power;
    // The rounded square lands on a tie after adding 840; the exact square is just above it.
    for (double r : {-0x1.0000000000800p-2, 0x1.0000000000800p-2}) {
        lead.check(leading(r), unfused_leading(r));
    }
    for (unsigned i = 0; i < count; ++i) {
        const double r = cases::uniform(-0.34657, 0.34657, i);
        lead.check(leading(r), unfused_leading(r));
    }
    for (const auto& fn : cases::unary) {
        if (fn.kind != cases::Kind::exp && fn.kind != cases::Kind::log) continue;
        const auto compare = [&](double x) {
            if (fn.kind == cases::Kind::exp)
                exponential.check(kernel::eval_exp(x), unfused_exp(x));
            else
                logarithm.check(kernel::eval_log(x), unfused_log(x));
        };
        for (unsigned i = 0; i < count; ++i)
            compare(cases::stratified(fn, i));
        cases::hard_cases(fn, compare);
    }
    for (const auto& fn : cases::binary) {
        if (fn.kind != cases::Kind::pow) continue;
        const auto compare = [&](double x, double y) {
            power.check(kernel::eval_pow(x, y), unfused_pow(x, y));
        };
        for (unsigned i = 0; i < count; ++i) {
            const auto [x, y] = cases::stratified(fn, i);
            compare(x, y);
        }
        cases::hard_cases(fn, compare);
    }
    lead.report("Pade leading sum");
    exponential.report("exp");
    logarithm.report("log");
    power.report("pow");
    return lead.different || exponential.different || logarithm.different || power.different
               ? EXIT_FAILURE
               : EXIT_SUCCESS;
}
#else
int main() {
    std::puts("SKIP: no inline contraction barrier; consumers use the out-of-line kernels.");
    return 77;
}
#endif
