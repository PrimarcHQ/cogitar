#include "cogitar/base/assert.hpp"
#include "cogitar/base/cpu.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"

#include <cstdlib>
#include <string_view>

TEST_CASE("the detected CPU covers the build baseline") {
    const auto live = hx::cpu::detect_features();
    const auto cached = hx::cpu::features();
    const auto baseline = hx::cpu::build_baseline();
    CHECK(cached.bits == live.bits);
    CHECK((cached.bits & baseline.bits) == baseline.bits);
}

#if defined(HX_POSIX)
TEST_CASE("an assertion delivers its site and message to the replacement reporter") {
    constexpr int reported_exit = 41;
    const auto child = hx::test::run_in_child([] {
        hx::core::set_assert_reporter([](const hx::core::AssertSite& site,
                                         const char* message) noexcept {
            const bool matches = std::string_view(site.expression) == "false" &&
                                 message != nullptr && std::string_view(message) == "base probe";
            std::_Exit(matches ? reported_exit : 1);
        });
        HX_CHECK_MSG(false, "base probe");
    });
    CHECK(child.outcome == hx::test::ChildOutcome::exited_nonzero);
    CHECK(child.exit_code == reported_exit);
}
#endif
