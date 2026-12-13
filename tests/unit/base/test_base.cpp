#include "cogitar/base/assert.hpp"
#include "cogitar/base/cpu.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"

#if defined(HX_PLATFORM_LINUX) && defined(HX_CPU_ARM)
#include "base/cpu/arm64.hpp"
#include <sys/auxv.h>
#include <unistd.h>
#endif

#include <cstdlib>
#include <string_view>

TEST_CASE("the detected CPU covers the build baseline") {
    const auto live = hx::cpu::detect_features();
    const auto cached = hx::cpu::features();
    const auto baseline = hx::cpu::build_baseline();
    CHECK(cached.bits == live.bits);
    CHECK((cached.bits & baseline.bits) == baseline.bits);
}

#if defined(HX_PLATFORM_LINUX) && defined(HX_CPU_ARM)
namespace {

// Linux arm64 UAPI bit positions, independent of the build host's header version.
template <unsigned long first, unsigned long second>
hx::cpu::FeatureSet from_auxv() {
    return hx::cpu::detail::detect_features_with([](unsigned long key) {
        return key == AT_HWCAP ? first : key == AT_HWCAP2 ? second : 0UL;
    });
}

}

TEST_CASE("Linux arm64 falls back to build padding when the cache line is unavailable") {
    long reported = 0;
#ifdef _SC_LEVEL1_DCACHE_LINESIZE
    reported = sysconf(_SC_LEVEL1_DCACHE_LINESIZE);
#endif
    const auto expected = reported > 0 ? static_cast<hx::usize>(reported) : HX_CACHE_LINE_BYTES;
    CHECK(hx::cpu::detail::cache_line_bytes() == expected);
}

TEST_CASE("Linux arm64 does not infer optional features from absent or partial capabilities") {
    using hx::cpu::Feature;
    constexpr auto ticks = hx::cpu::FeatureSet{}.with(Feature::invariant_ticks);
    CHECK((from_auxv<0, 0>() == ticks));
    CHECK((from_auxv<1UL << 9, 0>() == ticks));
    CHECK((from_auxv<1UL << 10, 0>() == ticks));
    CHECK((from_auxv<1, 1>() == ticks));
}

TEST_CASE("Linux arm64 distinguishes individual capabilities across both auxiliary words") {
    using hx::cpu::Feature;
    constexpr auto ticks = hx::cpu::FeatureSet{}.with(Feature::invariant_ticks);
    CHECK((from_auxv<1UL << 1, 0>() == ticks.with(Feature::neon)));
    CHECK((from_auxv<3UL << 9, 0>() == ticks.with(Feature::fp16)));
    CHECK((from_auxv<1UL << 20, 0>() == ticks.with(Feature::dotprod)));
    CHECK((from_auxv<1UL << 23, 0>() == ticks.with(Feature::fhm)));
    CHECK((from_auxv<1UL << 12, 0>() == ticks.with(Feature::rdm)));
    CHECK((from_auxv<1UL << 7, 0>() == ticks.with(Feature::crc32)));
    CHECK((from_auxv<1UL << 3, 0>() == ticks.with(Feature::aes)));
    CHECK((from_auxv<1UL << 5, 0>() == ticks.with(Feature::sha1)));
    CHECK((from_auxv<1UL << 6, 0>() == ticks.with(Feature::sha256)));
    CHECK((from_auxv<1UL << 21, 0>() == ticks.with(Feature::sha512)));
    CHECK((from_auxv<1UL << 17, 0>() == ticks.with(Feature::sha3)));
    CHECK((from_auxv<1UL << 22, 0>() == ticks.with(Feature::sve)));
    CHECK((from_auxv<0, 1UL << 1>() == ticks.with(Feature::sve2)));
    CHECK((from_auxv<0, 1UL << 13>() == ticks.with(Feature::i8mm)));
    CHECK((from_auxv<0, 1UL << 14>() == ticks.with(Feature::bf16)));
    CHECK((from_auxv<0, 1UL << 23>() == ticks.with(Feature::sme)));
    CHECK((from_auxv<0, 1UL << 37>() == ticks.with(Feature::sme2)));
}
#endif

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
