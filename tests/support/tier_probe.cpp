#include "base/cpu/tier.hpp"
#include "cogitar/base/cpu.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

constexpr int skip_exit_code = 77;

const char* tier_label(hx::cpu::KernelTier tier) noexcept {
    using enum hx::cpu::KernelTier;
    switch (tier) {
    case scalar:
        return "scalar";
    case sse4_2:
        return "sse42";
    case avx2:
        return "avx2";
    case avx512:
        return "avx512";
    case neon:
        return "neon";
    }
    return "unknown";
}

}

int main(int argc, char** argv) {
    if (argc != 2) return EXIT_FAILURE;
    const auto tier = hx::cpu::parse_kernel_tier_name(argv[1]);
    if (!tier) {
        std::fprintf(stderr, "SKIP: unknown kernel tier name %s\n", argv[1]);
        return skip_exit_code;
    }
    if (!hx::cpu::kernel_tier_supported_on_host(*tier)) {
        std::fprintf(stderr, "SKIP: host CPU does not support forced tier %s\n",
                     tier_label(*tier));
        return skip_exit_code;
    }
    return EXIT_SUCCESS;
}
