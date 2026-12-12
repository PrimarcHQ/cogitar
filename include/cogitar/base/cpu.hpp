#pragma once

#include "cogitar/base/assert.hpp"
#include "cogitar/base/config.hpp"
#include "cogitar/base/types.hpp"

#if defined(COGITAR_LIBRARY_SOURCE)
#include "base/cpu/tier.hpp"
#endif

#include <atomic>
#include <bit>
#include <optional>

namespace hx::cpu {

// Do not persist feature bits: their meaning depends on the build.
enum class Feature : u8 {
    invariant_ticks,
#if defined(HX_CPU_X86)
    cmpxchg16b,
    lahf_sahf,
    popcnt,
    sse3,
    ssse3,
    sse4_1,
    sse4_2,
    osxsave,
    avx,
    avx2,
    fma,
    f16c,
    bmi1,
    bmi2,
    lzcnt,
    movbe,
    aes,
    pclmulqdq,
    sha,
    vaes,
    vpclmulqdq,
    avx512f,
    avx512bw,
    avx512cd,
    avx512dq,
    avx512vl,
#elif defined(HX_CPU_ARM)
    neon,
    fp16,
    dotprod,
    i8mm,
    bf16,
    fhm,
    rdm,
    crc32,
    aes,
    sha1,
    sha256,
    sha512,
    sha3,
    sve,
    sve2,
    sme,
    sme2,
#else
#error "Unknown CPU architecture."
#endif
    count,
};

inline constexpr u32 feature_count = static_cast<u32>(Feature::count);
static_assert(feature_count < 63, "bit 63 marks a detected set");

struct FeatureSet {
    u64 bits = 0;

    [[nodiscard]] constexpr bool has(Feature feature) const noexcept {
        return (bits & bit_of(feature)) != 0;
    }

    [[nodiscard]] constexpr FeatureSet with(Feature feature) const noexcept {
        return {bits | bit_of(feature)};
    }

    [[nodiscard]] constexpr FeatureSet without(FeatureSet other) const noexcept {
        return {bits & ~other.bits};
    }

    [[nodiscard]] constexpr bool is_empty() const noexcept {
        return bits == 0;
    }

    // A cast from a stored byte could otherwise make the shift undefined.
    [[nodiscard]] static constexpr u64 bit_of(Feature feature) noexcept {
        HX_CHECK(static_cast<u32>(feature) < feature_count);
        return u64{1} << static_cast<u32>(feature);
    }

    friend constexpr bool operator==(FeatureSet, FeatureSet) = default;
};

enum class KernelTier : u8 {
    scalar,
    sse4_2,
    avx2,
    avx512,
    neon,
};

// Each x86 tier requires the whole ISA level its compiled code may use.
#if defined(HX_CPU_ARM)
[[nodiscard]] constexpr KernelTier best_kernel_tier(FeatureSet) noexcept {
    return KernelTier::neon;
}
#else
[[nodiscard]] KernelTier best_kernel_tier(FeatureSet detected) noexcept;
#endif

[[nodiscard]] FeatureSet build_baseline() noexcept;

[[nodiscard]] constexpr FeatureSet missing_baseline(FeatureSet detected,
                                                    FeatureSet required) noexcept {
    return required.without(detected);
}

inline constexpr int baseline_missing_exit_code = 78;

// An unsupported CPU must exit without running destructors that may use its missing instructions.
void check_baseline(FeatureSet detected, FeatureSet required) noexcept;

[[nodiscard]] u64 startup_check_ticks() noexcept;

[[nodiscard]] FeatureSet detect_features() noexcept;

namespace detail {

// The high bit distinguishes no features from detection not yet run.
inline constexpr u64 detected_bit = u64{1} << 63u;
extern constinit std::atomic<u64> g_feature_bits;
[[nodiscard]] HX_COLD HX_NOINLINE u64 detect_and_check_baseline() noexcept;

}

// Detect on first use if the linker omitted the startup initializer.
[[nodiscard]] inline FeatureSet features() noexcept {
    u64 bits = detail::g_feature_bits.load(std::memory_order_relaxed);
    if (bits == 0) [[unlikely]] {
        bits = detail::detect_and_check_baseline();
    }
    return {bits & ~detail::detected_bit};
}

// Only an invariant counter has a fixed rate.
[[nodiscard]] u64 ticks() noexcept;

[[nodiscard]] std::optional<u64> stated_ticks_per_s() noexcept;

void pause() noexcept;

using FpControl = u64;

[[nodiscard]] FpControl fp_control() noexcept;

[[nodiscard]] bool is_ieee_fp_environment() noexcept;

inline constexpr int non_ieee_fp_exit_code = 78;
void require_ieee_fp_environment() noexcept;

class ScopedFpControl {
  public:
    ScopedFpControl(FpControl value, FpControl mask) noexcept;
    ~ScopedFpControl();
    ScopedFpControl(const ScopedFpControl&) = delete;
    ScopedFpControl& operator=(const ScopedFpControl&) = delete;

  private:
#if defined(HX_CPU_ARM)
    // Restore only the saved mask; unrelated register changes must survive.
    u64 state_ = 0;
#else
    FpControl saved_;
#endif
};

static_assert(sizeof(ScopedFpControl) == 8);

// Flushing subnormals can change results, so do not use it in simulation.
class ScopedNonSimulationFlush {
  public:
    ScopedNonSimulationFlush() noexcept;

  private:
    ScopedFpControl control_;
};

// Mask traps so arithmetic can yield results for edge-case tests.
class ScopedFpExceptionMask {
  public:
    ScopedFpExceptionMask() noexcept;

  private:
    ScopedFpControl control_;
};

static_assert(sizeof(ScopedNonSimulationFlush) == sizeof(ScopedFpControl));
static_assert(sizeof(ScopedFpExceptionMask) == sizeof(ScopedFpControl));

[[nodiscard]] constexpr u32 clz(u64 value) noexcept {
    return static_cast<u32>(std::countl_zero(value));
}

[[nodiscard]] constexpr u32 ctz(u64 value) noexcept {
    return static_cast<u32>(std::countr_zero(value));
}

[[nodiscard]] constexpr u32 popcnt(u64 value) noexcept {
    return static_cast<u32>(std::popcount(value));
}

}
