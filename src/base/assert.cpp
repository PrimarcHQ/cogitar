#include "cogitar/base/assert.hpp"

#include "cogitar/base/config.hpp"
#include "cogitar/base/types.hpp"

#include "write_stderr.hpp"

#include <array>
#include <atomic>
#include <cstdio>

namespace hx::core {

namespace {

constexpr usize message_buffer_size_bytes = 1024;

alignas(HX_CACHE_LINE_BYTES) constinit std::atomic<AssertReporter> g_reporter{nullptr};

// A process-wide claim prevents recursion without Darwin's first-use TLV allocation.
alignas(HX_CACHE_LINE_BYTES) constinit std::atomic<bool> g_reporting{false};
static_assert(decltype(g_reporting)::is_always_lock_free);

void emit_fallback_record(const AssertSite& site, const char* message) noexcept {
    std::array<char, message_buffer_size_bytes> buffer{};
    const int written = std::snprintf(
        buffer.data(), buffer.size(), "assertion failed: %s at %s:%u in %s: %s\n", site.expression,
        site.file, site.line, site.function, message != nullptr ? message : "");
    if (written > 0) {
        const usize length_bytes = static_cast<usize>(written) < buffer.size()
                                       ? static_cast<usize>(written)
                                       : buffer.size() - 1;
        base_detail::write_stderr(buffer.data(), length_bytes);
    }
}

}

void set_assert_reporter(AssertReporter reporter) noexcept {
    g_reporter.store(reporter, std::memory_order_release);
}

void assert_failed(const AssertSite& site, const char* message) noexcept {
    const AssertReporter reporter = g_reporter.load(std::memory_order_acquire);
    const bool already_reporting = g_reporting.exchange(true, std::memory_order_acq_rel);
    if (!already_reporting && reporter != nullptr) {
        reporter(site, message);
    } else {
        emit_fallback_record(site, message);
    }
    HX_TRAP();
}

}
