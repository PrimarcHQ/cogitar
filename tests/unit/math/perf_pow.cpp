// Reports scalar against batch pow throughput. It reports only: speed never fails a build.

#include "cogitar/base/types.hpp"
#include "cogitar/math/pow_batch.hpp"
#include "cogitar/math/transcendental.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <span>
#include <vector>

namespace {

using namespace hx;

constexpr usize element_count = 4096;
constexpr u32 repeat_count = 64;
constexpr u32 sample_count = 15;

template <class Float>
struct Inputs {
    std::vector<Float> xs = std::vector<Float>(element_count);
    std::vector<Float> ys = std::vector<Float>(element_count);
    std::vector<Float> out = std::vector<Float>(element_count);
};

// Every pair takes the general path, as a typical caller's does: x positive, y ln x in range.
template <class Float>
Inputs<Float> make_inputs(u32 seed) {
    Inputs<Float> inputs;
    std::mt19937_64 engine(seed);
    std::uniform_real_distribution<f64> unit(0.0, 1.0);
    const f64 log_max = sizeof(Float) == 4 ? 80.0 : 700.0;
    for (usize index = 0; index < element_count; ++index) {
        const f64 x = std::exp2(60.0 * (2.0 * unit(engine) - 1.0));
        inputs.xs[index] = static_cast<Float>(x);
        inputs.ys[index] = static_cast<Float>(log_max * (2.0 * unit(engine) - 1.0) / std::log(x));
    }
    return inputs;
}

template <class Fn>
f64 best_ns_per_element(Fn&& run) {
    f64 best = 1e30;
    for (u32 sample = 0; sample < sample_count; ++sample) {
        const auto begin = std::chrono::steady_clock::now();
        for (u32 repeat = 0; repeat < repeat_count; ++repeat) run();
        const auto end = std::chrono::steady_clock::now();
        const f64 ns = std::chrono::duration<f64, std::nano>(end - begin).count();
        best = std::min(best, ns / static_cast<f64>(repeat_count * element_count));
    }
    return best;
}

// pow lives in the library, so the compiler cannot drop the calls; the printed checksum keeps the
// outputs live without inline assembly, which MSVC x64 lacks.
template <class Float>
void report(const char* name, u32 seed) {
    Inputs<Float> inputs = make_inputs<Float>(seed);
    f64 checksum = 0.0;
    const f64 scalar_ns = best_ns_per_element([&] {
        for (usize index = 0; index < element_count; ++index) {
            inputs.out[index] = math::pow(inputs.xs[index], inputs.ys[index]);
        }
        checksum += static_cast<f64>(inputs.out[0]);
    });
    const f64 batch_ns = best_ns_per_element([&] {
        math::pow(std::span<const Float>(inputs.xs), std::span<const Float>(inputs.ys),
                  std::span<Float>(inputs.out));
        checksum += static_cast<f64>(inputs.out[0]);
    });
    std::printf("pow %s: scalar %.2f ns/element, batch %.2f ns/element, batch speedup %.2fx "
                "(checksum %g)\n",
                name, scalar_ns, batch_ns, scalar_ns / batch_ns, checksum);
}

}

int main() {
    report<f32>("f32", 0x9e37u);
    report<f64>("f64", 0x79b9u);
    return 0;
}
