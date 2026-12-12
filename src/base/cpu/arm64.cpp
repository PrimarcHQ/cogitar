#include "arm64.hpp"

#include "cogitar/base/assert.hpp"
#include "cogitar/base/config.hpp"
#include "cogitar/base/cpu.hpp"
#include "cogitar/base/types.hpp"

#include <arm_acle.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <optional>
#include <string_view>

#if defined(HX_PLATFORM_MACOS)
#else
#error "The ARM64 CPU layer reads macOS sysctl keys; no other ARM64 platform is built yet."
#endif

namespace hx::cpu {

namespace detail {

alignas(HX_CACHE_LINE_BYTES) constinit std::atomic<u64> g_feature_bits{0};

}

namespace {

constinit u64 g_startup_check_ticks = 0;
constinit bool g_startup_baseline_check_ran = false;

struct FeatureKey {
    Feature feature;
    const char* key;
    std::string_view name;
};

// An unknown sysctl key means the optional feature is unavailable.
constexpr std::array<FeatureKey, feature_count - 1> feature_keys{{
    {.feature = Feature::neon, .key = "hw.optional.arm.AdvSIMD", .name = "neon"},
    {.feature = Feature::fp16, .key = "hw.optional.arm.FEAT_FP16", .name = "fp16"},
    {.feature = Feature::dotprod, .key = "hw.optional.arm.FEAT_DotProd", .name = "dotprod"},
    {.feature = Feature::i8mm, .key = "hw.optional.arm.FEAT_I8MM", .name = "i8mm"},
    {.feature = Feature::bf16, .key = "hw.optional.arm.FEAT_BF16", .name = "bf16"},
    {.feature = Feature::fhm, .key = "hw.optional.arm.FEAT_FHM", .name = "fhm"},
    {.feature = Feature::rdm, .key = "hw.optional.arm.FEAT_RDM", .name = "rdm"},
    {.feature = Feature::crc32, .key = "hw.optional.arm.FEAT_CRC32", .name = "crc32"},
    {.feature = Feature::aes, .key = "hw.optional.arm.FEAT_AES", .name = "aes"},
    {.feature = Feature::sha1, .key = "hw.optional.arm.FEAT_SHA1", .name = "sha1"},
    {.feature = Feature::sha256, .key = "hw.optional.arm.FEAT_SHA256", .name = "sha256"},
    {.feature = Feature::sha512, .key = "hw.optional.arm.FEAT_SHA512", .name = "sha512"},
    {.feature = Feature::sha3, .key = "hw.optional.arm.FEAT_SHA3", .name = "sha3"},
    {.feature = Feature::sve, .key = "hw.optional.arm.FEAT_SVE", .name = "sve"},
    {.feature = Feature::sve2, .key = "hw.optional.arm.FEAT_SVE2", .name = "sve2"},
    {.feature = Feature::sme, .key = "hw.optional.arm.FEAT_SME", .name = "sme"},
    {.feature = Feature::sme2, .key = "hw.optional.arm.FEAT_SME2", .name = "sme2"},
}};

constexpr u64 bit(Feature feature) noexcept {
    return u64{1} << static_cast<u32>(feature);
}

consteval bool is_each_feature_keyed_once() {
    u64 keyed_bits = bit(Feature::invariant_ticks);
    for (const FeatureKey& entry : feature_keys) {
        if ((keyed_bits & bit(entry.feature)) != 0) {
            return false;
        }
        keyed_bits |= bit(entry.feature);
    }
    return keyed_bits == (u64{1} << feature_count) - 1;
}

static_assert(is_each_feature_keyed_once(), "every feature but invariant_ticks has one key");

// The fixed system-counter frequency makes ticks invariant.
constexpr u64 always_present_bits = bit(Feature::invariant_ticks);
constexpr u64 baseline_bits = bit(Feature::neon);
// Only the low 32 bits of CNTFRQ_EL0 are defined.
constexpr u64 ticks_per_s_max = (u64{1} << 32u) - 1;

// FPCR trap bits have the opposite polarity to MXCSR masks.
constexpr FpControl exception_mask = FpControl{7} << 8u;
constexpr FpControl trap_enable_bits = (FpControl{31} << 8u) | (FpControl{1} << 15u);
constexpr FpControl flush_mask = fpcr_flush_to_zero | fpcr_flush_to_zero_f16;
constexpr FpControl non_ieee_bits =
    trap_enable_bits | flush_mask | fpcr_default_nan | fpcr_rounding_mask;

std::optional<i32> read_sysctl_key(const char* key) noexcept {
    i32 value = 0;
    usize size_bytes = sizeof(value);
    if (sysctlbyname(key, &value, &size_bytes, nullptr, 0) != 0) {
        return std::nullopt;
    }
    if (size_bytes != sizeof(value)) {
        return std::nullopt;
    }
    return value;
}

u64 detect_bits(detail::FeatureKeyReader reader) noexcept {
    HX_CHECK(reader != nullptr);
    u64 bits = always_present_bits;
    for (const FeatureKey& entry : feature_keys) {
        if (reader(entry.key) == 1) {
            bits |= bit(entry.feature);
        }
    }
    HX_ASSERT((bits & always_present_bits) == always_present_bits);
    HX_ASSERT((bits & detail::detected_bit) == 0);
    return bits;
}

void write_stderr(std::string_view message) noexcept {
    usize written_bytes = 0;
    constexpr u32 attempt_count_max = 64;
    for (u32 attempt = 0; attempt < attempt_count_max && written_bytes < message.size();
         ++attempt) {
        // Use the public header for ssize_t on macOS.
        const ssize_t result =
            write(STDERR_FILENO, message.data() + written_bytes, message.size() - written_bytes);
        if (result <= 0) {
            return;
        }
        written_bytes += static_cast<usize>(result);
    }
}

[[noreturn]] void refuse(u64 missing_bits) noexcept {
    HX_ASSERT(missing_bits != 0);
    write_stderr("cogitar: this CPU lacks instruction sets the build needs:");
    if ((missing_bits & bit(Feature::invariant_ticks)) != 0) {
        write_stderr(" invariant_ticks");
    }
    for (const FeatureKey& entry : feature_keys) {
        if ((missing_bits & bit(entry.feature)) != 0) {
            write_stderr(" ");
            write_stderr(entry.name);
        }
    }
    write_stderr(". The ARM64 build needs Advanced SIMD (hw.optional.arm.AdvSIMD).\n");
    _exit(baseline_missing_exit_code);
}

void check_bits(u64 detected_bits, u64 required_bits) noexcept {
    const u64 missing_bits = required_bits & ~detected_bits;
    if (missing_bits != 0) {
        refuse(missing_bits);
    }
    g_startup_baseline_check_ran = true;
}

// The sysctl expects an eight-byte value; shorter padding can cause false sharing.
void check_cache_line() noexcept {
    i64 line_bytes = 0;
    usize size_bytes = sizeof(line_bytes);
    const bool is_read =
        sysctlbyname("hw.cachelinesize", &line_bytes, &size_bytes, nullptr, 0) == 0 &&
        size_bytes == sizeof(line_bytes);
    if (is_read && line_bytes == HX_CACHE_LINE_BYTES) {
        return;
    }
    write_stderr("cogitar: hw.cachelinesize differs from the build's HX_CACHE_LINE_BYTES.\n");
    _exit(baseline_missing_exit_code);
}

}

// Mach-O orders initializers only within one object; first use in another object can run detection.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wglobal-constructors"

HX_CONSTRUCTOR(101) void check_baseline_at_startup() noexcept {
    const u64 start_ticks = ticks();
    const u64 bits = detail::detect_and_check_baseline();
    g_startup_check_ticks = ticks() - start_ticks;
    HX_ASSERT((bits & detail::detected_bit) != 0);
    require_ieee_fp_environment();
}

#pragma clang diagnostic pop

FeatureSet build_baseline() noexcept {
    FeatureSet baseline;
    baseline.bits = baseline_bits;
    HX_ASSERT((baseline.bits & detail::detected_bit) == 0);
    return baseline;
}

FeatureSet detect_features() noexcept {
    return detail::detect_features_with(read_sysctl_key);
}

void check_baseline(FeatureSet detected, FeatureSet required) noexcept {
    check_bits(detected.bits, required.bits);
}

u64 startup_check_ticks() noexcept {
    return g_startup_check_ticks;
}

bool startup_baseline_check_ran() noexcept {
    return g_startup_baseline_check_ran;
}

u64 ticks() noexcept {
    return __arm_rsr64("cntvct_el0");
}

u64 ticks_per_s() noexcept {
    const u64 frequency = __arm_rsr64("cntfrq_el0");
    HX_ASSERT(frequency != 0);
    HX_ASSERT(frequency <= ticks_per_s_max);
    return frequency;
}

std::optional<u64> stated_ticks_per_s() noexcept {
    return ticks_per_s();
}

void pause() noexcept {
    __yield();
}

FpControl fp_control() noexcept {
    return __arm_rsr64("fpcr");
}

bool is_ieee_fp_environment() noexcept {
    return (fp_control() & non_ieee_bits) == 0;
}

void require_ieee_fp_environment() noexcept {
    if (!is_ieee_fp_environment()) [[unlikely]] {
        write_stderr("cogitar: non-IEEE floating-point environment (FPCR); require nearest-even "
                     "rounding, gradual underflow, NaN propagation and masked exceptions.\n");
        _exit(non_ieee_fp_exit_code);
    }
}

void set_fp_control(FpControl value) noexcept {
    HX_CHECK((value & ~fpcr_defined_bits) == 0);
    __arm_wsr64("fpcr", value);
}

namespace {

constexpr u32 scoped_fp_mask_shift = 32;

u64 pack_scoped_fp_state(FpControl saved, FpControl mask) noexcept {
    return (static_cast<u64>(mask) << scoped_fp_mask_shift) | static_cast<u32>(saved);
}

}

// Restore only masked bits so changes to other fields survive.
ScopedFpControl::ScopedFpControl(FpControl value, FpControl mask) noexcept {
    const FpControl saved = fp_control();
    HX_CHECK_MSG((mask & ~fpcr_defined_bits) == 0, "ScopedFpControl mask sets reserved FPCR bits.");
    HX_CHECK_MSG((value & ~mask) == 0, "ScopedFpControl value is outside its mask.");
    state_ = pack_scoped_fp_state(saved, mask);
    __arm_wsr64("fpcr", (saved & ~mask) | value);
}

ScopedFpControl::~ScopedFpControl() {
    const FpControl saved = static_cast<u32>(state_);
    const FpControl mask = static_cast<u32>(state_ >> scoped_fp_mask_shift);
    HX_ASSERT((mask & ~fpcr_defined_bits) == 0);
    HX_ASSERT((saved & ~fpcr_defined_bits) == 0);
    __arm_wsr64("fpcr", (fp_control() & ~mask) | (saved & mask));
}

ScopedNonSimulationFlush::ScopedNonSimulationFlush() noexcept : control_(flush_mask, flush_mask) {}

ScopedFpExceptionMask::ScopedFpExceptionMask() noexcept : control_(0, exception_mask) {}

namespace detail {

FeatureSet detect_features_with(FeatureKeyReader reader) noexcept {
    FeatureSet detected;
    detected.bits = detect_bits(reader);
    return detected;
}

u64 detect_and_check_baseline() noexcept {
    const u64 detected_bits = detect_bits(read_sysctl_key);
    check_bits(detected_bits, baseline_bits);
    check_cache_line();
    const u64 bits = detected_bits | detected_bit;
    g_feature_bits.store(bits, std::memory_order_relaxed);
    HX_ASSERT(bits != 0);
    return bits;
}

}

}
