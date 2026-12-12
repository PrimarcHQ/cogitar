#include <cogitar/base/assert.hpp>
#include <cogitar/base/cpu.hpp>

int main() {
    hx::core::set_assert_reporter(nullptr);
    HX_ASSERT(sizeof(hx::u32) == 4);
    hx::cpu::ScopedFpExceptionMask mask;
}
