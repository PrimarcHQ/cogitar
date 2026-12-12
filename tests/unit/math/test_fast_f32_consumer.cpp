#include "fast_f32_cases.hpp"

#include <bit>
#include <cstdio>
#include <cstdlib>

namespace {

using namespace hx;
namespace cases = hx::test::fast_f32;

constexpr usize count = 8192;

template <class Function, class... Inputs>
u32 mismatches(const Function& fn, const Inputs&... in) {
    std::vector<f32> span(count);
    fn.fast_batch(in..., span);
    u32 different = 0;
    for (usize i = 0; i < count; ++i) {
        different += std::bit_cast<u32>(fn.approximation(in[i]...)) !=
                     std::bit_cast<u32>(span[i]);
    }
    std::printf("%s: %u/%zu bit mismatches\n", fn.name, different, count);
    return different;
}

}

int main() {
    if (hx::math::fast::batch_kernel_tier() != hx::cpu::KernelTier::scalar) {
        std::fputs("Consumer test requires the unfused scalar span tier.\n", stderr);
        return EXIT_FAILURE;
    }
    hx::u32 different = 0;
    for (const auto& fn : cases::unary) {
        auto in = cases::samples(count, fn.low, fn.high, 45);
        in[0] = -0.0f;
        if (fn.low > 0) in[0] = fn.low;
        different += mismatches(fn, in);
    }
    for (const auto& fn : cases::binary) {
        different += mismatches(fn, cases::samples(count, fn.low, fn.high, 45),
                                cases::samples(count, fn.rhs_low, fn.rhs_high, 90));
    }
    std::printf("total: %u bit mismatches\n", different);
    return different == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
