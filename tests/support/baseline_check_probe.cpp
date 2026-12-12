// Calls nothing but a kernel, so only the library's forced link can bring in the CPU check that
// must refuse a CPU below the build's x86-64 level before any kernel runs.

#include "cogitar/base/types.hpp"
#include "cogitar/math/transcendental.hpp"

#include <cstdio>
#include <cstdlib>

#if defined(_WIN32)
extern "C" bool cogitar_x86_baseline_checked;
#else
// Weak, so this probe's own reference cannot pull the check into the link.
extern "C" [[gnu::weak]] bool cogitar_x86_baseline_checked;
#endif

int main() {
#if !defined(_WIN32)
    if (&cogitar_x86_baseline_checked == nullptr) {
        std::fputs("the CPU check is not linked\n", stderr);
        return EXIT_FAILURE;
    }
#endif
    if (!cogitar_x86_baseline_checked) {
        std::fputs("the CPU check did not run before main\n", stderr);
        return EXIT_FAILURE;
    }
    volatile hx::f32 x = 0.5f;
    return hx::math::sin(static_cast<hx::f32>(x)) > 0.0f ? EXIT_SUCCESS : EXIT_FAILURE;
}
