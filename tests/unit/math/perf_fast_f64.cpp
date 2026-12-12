#include "fast_f64_cases.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <string_view>
#include <vector>

namespace {

using namespace hx;
namespace cases = hx::test::fast_f64;

constexpr usize count = 4096;
constexpr usize repeats = 200;
constexpr usize trials = 7;

template <class Function, class... Inputs>
void measure(const Function& fn, f64& checksum, const Inputs&... in) {
    using Clock = std::chrono::steady_clock;
    std::vector<f64> out(count);
    std::array<f64, trials> fast{}, ordinary{};
    const auto time = [&](auto kernel, usize trial) {
        const auto start = Clock::now();
        for (usize i = 0; i < repeats; ++i) kernel(in..., out);
        const f64 elapsed = std::chrono::duration<f64, std::nano>(Clock::now() - start).count();
        checksum += out[trial * 17];
        return elapsed / static_cast<f64>(count * repeats);
    };
    for (usize i = 0; i < trials; ++i) {
        if (i % 2 == 0) {
            fast[i] = time(fn.fast_batch, i);
            ordinary[i] = time(fn.ordinary_batch, i);
        } else {
            ordinary[i] = time(fn.ordinary_batch, i);
            fast[i] = time(fn.fast_batch, i);
        }
    }
    std::sort(fast.begin(), fast.end());
    std::sort(ordinary.begin(), ordinary.end());
    std::printf("%-5s %8.3f %8.3f\n", fn.name, fast[trials / 2], ordinary[trials / 2]);
}

}

int main(int argc, char** argv) {
    const std::string_view filter = argc > 1 ? argv[1] : "";
    std::printf("tier %d, median ns/element, %zu lanes, %zu trials\n",
                static_cast<int>(hx::math::fast::batch_kernel_tier()), count, trials);
    std::printf("%-5s %8s %8s\n", "fn", "fast", "ordinary");
    f64 checksum = 0;
    for (const auto& fn : cases::unary) {
        if (filter.empty() || filter == fn.name) {
            measure(fn, checksum, cases::samples(count, fn.low, fn.high, 45));
        }
    }
    for (const auto& fn : cases::binary) {
        if (filter.empty() || filter == fn.name) {
            measure(fn, checksum, cases::samples(count, fn.low, fn.high, 45),
                    cases::samples(count, fn.rhs_low, fn.rhs_high, 90));
        }
    }
    std::printf("checksum %.17g\n", checksum);
}
