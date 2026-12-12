#pragma once

#include <cogitar/base/assert.hpp>
#include <cogitar/base/config.hpp>

#if defined(HX_POSIX)
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <cstdlib>

namespace hx::test {

enum class ChildOutcome { exited_zero, exited_nonzero, failed };

struct ChildResult {
    ChildOutcome outcome;
    int exit_code;
};

template <class Body>
ChildResult run_in_child(Body body) noexcept {
    const auto pid = fork();
    if (pid == 0) {
        body();
        std::_Exit(0);
    }
    if (pid < 0) return {ChildOutcome::failed, -1};
    int status = 0;
    pid_t result;
    do {
        result = waitpid(pid, &status, 0);
    } while (result < 0 && errno == EINTR);
    if (result != pid || !WIFEXITED(status)) return {ChildOutcome::failed, -1};
    const int code = WEXITSTATUS(status);
    return {code == 0 ? ChildOutcome::exited_zero : ChildOutcome::exited_nonzero, code};
}

inline bool child_rejects(void (*body)()) noexcept {
    constexpr int assertion_exit = 41;
    // Exit normally after reporting so the test does not generate a core dump.
    const auto result = run_in_child([body] {
        core::set_assert_reporter([](const core::AssertSite&, const char*) noexcept {
            std::_Exit(assertion_exit);
        });
        body();
    });
    return result.outcome == ChildOutcome::exited_nonzero && result.exit_code == assertion_exit;
}

inline bool child_traps(void (*body)()) noexcept {
    constexpr int trap_exit = 42;
    constexpr int setup_failure_exit = 43;
    const auto result = run_in_child([body] {
        // Observe the trap itself without generating a core dump or running a crash reporter.
        const auto report_trap = [](int) { std::_Exit(trap_exit); };
        if (std::signal(SIGILL, report_trap) == SIG_ERR ||
            std::signal(SIGTRAP, report_trap) == SIG_ERR) {
            std::_Exit(setup_failure_exit);
        }
        body();
    });
    return result.outcome == ChildOutcome::exited_nonzero && result.exit_code == trap_exit;
}

}
#endif
