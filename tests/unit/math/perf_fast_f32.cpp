#include "fast_f32_cases.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace {

using namespace hx;
namespace cases = hx::test::fast_f32;

constexpr usize count = 4096;
constexpr usize repeats = 200;
constexpr usize trials = 7;

template <auto kernel, class... Inputs>
void measure_scalar(const Inputs&... in) {
    using Clock = std::chrono::steady_clock;
    std::array<f64, trials> times{};
    f64 checksum = 0;
    // Longer trials let a sampling profiler isolate one public scalar overload.
    const usize passes = std::getenv("COGITAR_PROFILE") ? 100000 : repeats;
    for (f64& time : times) {
        // The volatile sink keeps every result observable without a loop-carried FP sum.
        volatile f32 out[count];
        const auto start = Clock::now();
        for (usize pass = 0; pass < passes; ++pass) {
            for (usize i = 0; i < count; ++i) out[i] = kernel(in[i]...);
        }
        time = std::chrono::duration<f64, std::nano>(Clock::now() - start).count() /
               static_cast<f64>(count * passes);
        checksum += static_cast<f64>(out[0]);
    }
    std::sort(times.begin(), times.end());
    std::printf("scalar median %.3f ns/element, checksum %.17g\n", times[trials / 2], checksum);
}

template <class Function, class... Inputs>
void measure(const Function& fn, f64& checksum, const Inputs&... in) {
    using Clock = std::chrono::steady_clock;
    std::vector<f32> out(count);
    std::array<f64, trials> fast{}, ordinary{};
    const auto time = [&](auto kernel, usize trial) {
        const auto start = Clock::now();
        for (usize i = 0; i < repeats; ++i) kernel(in..., out);
        const f64 elapsed = std::chrono::duration<f64, std::nano>(Clock::now() - start).count();
        checksum += static_cast<f64>(out[trial * 17]);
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
    if (filter == "pow" && argc == 3 && std::string_view(argv[2]) == "wide") {
        using Binary = f32 (*)(f32, f32) noexcept;
        const auto bases = cases::samples(count, 0.4f, 2.5f, 45);
        const auto powers = cases::samples(count, -2, 2, 90);
        std::printf("wide pow fast ");
        measure_scalar<static_cast<Binary>(math::fast::pow)>(bases, powers);
        std::printf("wide pow ordinary ");
        measure_scalar<static_cast<Binary>(math::pow)>(bases, powers);
        f64 checksum = 0;
        std::puts("           fast ordinary (span ns/element)");
        measure(cases::binary[1], checksum, bases, powers);
        std::printf("checksum %.17g\n", checksum);
        return EXIT_SUCCESS;
    }
    if (argc == 3 && std::string_view(argv[2]) == "scalar") {
        using Unary = f32 (*)(f32) noexcept;
        if (filter == "sin") {
            measure_scalar<static_cast<Unary>(math::fast::sin)>(cases::samples(count, -32, 32, 45));
        } else if (filter == "cos") {
            measure_scalar<static_cast<Unary>(math::fast::cos)>(cases::samples(count, -32, 32, 45));
        } else if (filter == "tan") {
            measure_scalar<static_cast<Unary>(math::fast::tan)>(cases::samples(count, -32, 32, 45));
        } else if (filter == "pow") {
            measure_scalar<static_cast<f32 (*)(f32, f32) noexcept>(math::fast::pow)>(
                cases::samples(count, 0.5f, 2, 45), cases::samples(count, -2, 2, 90));
        } else {
            return EXIT_FAILURE;
        }
        return EXIT_SUCCESS;
    }
    std::printf("tier %d, median ns/element, %zu lanes, %zu trials\n",
                static_cast<int>(math::fast::batch_kernel_tier()), count, trials);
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
