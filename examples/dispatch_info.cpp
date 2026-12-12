#include <cogitar/math/dispatch.hpp>

#include <cstdio>

int main() {
    using enum hx::cpu::KernelTier;
    const char* name = "unknown";
    switch (hx::math::matrix_kernel_tier()) {
    case scalar: name = "scalar"; break;
    case sse4_2: name = "SSE4.2"; break;
    case avx2: name = "AVX2"; break;
    case avx512: name = "AVX-512"; break;
    case neon: name = "NEON"; break;
    }
    std::printf("Selected matrix kernel: %s\n", name);
}
