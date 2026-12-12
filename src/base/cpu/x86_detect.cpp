#include "cogitar/base/assert.hpp"
#include "cogitar/base/config.hpp"
#include "cogitar/base/cpu.hpp"
#include "cogitar/base/types.hpp"

#include "../write_stderr.hpp"
#include "x86_cpuid.hpp"

#include <immintrin.h>

#include <array>
#include <atomic>
#include <cstdlib>

// Before checking the CPU, call only code known to use baseline instructions.

#if defined(HX_USE_SSE4_2) || defined(HX_USE_POPCNT) || defined(HX_USE_AVX) ||                     \
    defined(HX_USE_AVX2) || defined(HX_USE_AVX512) || defined(HX_USE_F16C) ||                      \
    defined(HX_USE_LZCNT) || defined(HX_USE_TZCNT) || defined(HX_USE_FMADD)
#error "x86_detect.cpp runs before the baseline check and must compile for x86-64 level 1."
#endif

// Builds above level 1 make every consumer link this symbol, so the start-up check in this file
// runs even in a program that calls nothing else here.
extern "C" {
constinit bool cogitar_x86_baseline_checked = false;
}

namespace hx::cpu {

namespace detail {

alignas(HX_CACHE_LINE_BYTES) constinit std::atomic<u64> g_feature_bits{0};

}

namespace {

constexpr u32 leaf_basic = 0x1u;
constexpr u32 leaf_extended_features = 0x7u;
constexpr u32 leaf_extended_info = 0x80000001u;
constexpr u32 leaf_advanced_power = 0x80000007u;
constexpr u32 invariant_tsc_bit = u32{1} << 8u;
// Intel SDM vol. 2, CPUID instruction: these bit positions are leaf/register specific.
constexpr u32 mask_SSE3 = 1u << 0;
constexpr u32 mask_PCLMUL = 1u << 1;
constexpr u32 mask_SSSE3 = 1u << 9;
constexpr u32 mask_FMA = 1u << 12;
constexpr u32 mask_CMPXCHG16B = 1u << 13;
constexpr u32 mask_SSE4_1 = 1u << 19;
constexpr u32 mask_SSE4_2 = 1u << 20;
constexpr u32 mask_MOVBE = 1u << 22;
constexpr u32 mask_POPCNT = 1u << 23;
constexpr u32 mask_AES = 1u << 25;
constexpr u32 mask_OSXSAVE = 1u << 27;
constexpr u32 mask_AVX = 1u << 28;
constexpr u32 mask_F16C = 1u << 29;
constexpr u32 mask_BMI = 1u << 3;
constexpr u32 mask_AVX2 = 1u << 5;
constexpr u32 mask_BMI2 = 1u << 8;
constexpr u32 mask_AVX512F = 1u << 16;
constexpr u32 mask_AVX512DQ = 1u << 17;
constexpr u32 mask_AVX512CD = 1u << 28;
constexpr u32 mask_SHA = 1u << 29;
constexpr u32 mask_AVX512BW = 1u << 30;
constexpr u32 mask_AVX512VL = 1u << 31;
constexpr u32 mask_VAES = 1u << 9;
constexpr u32 mask_VPCLMULQDQ = 1u << 10;
constexpr u32 mask_LAHF_LM = 1u << 0;
constexpr u32 mask_LZCNT = 1u << 5;
// Check that the OS saves AVX or AVX-512 register state before using it.
constexpr u64 xcr0_avx_state = 0x6u;
constexpr u64 xcr0_avx512_state = 0xE0u;

// Carry literal lengths so early diagnostics do not need strlen.
struct Text {
    const char* data;
    usize size_bytes;
};

template <usize Size>
consteval Text text(const char (&literal)[Size]) {
    return {literal, Size - 1};
}

constexpr std::array<Text, feature_count> feature_names{{
    text("invariant_ticks"),
    text("cmpxchg16b"),
    text("lahf_sahf"),
    text("popcnt"),
    text("sse3"),
    text("ssse3"),
    text("sse4_1"),
    text("sse4_2"),
    text("osxsave"),
    text("avx"),
    text("avx2"),
    text("fma"),
    text("f16c"),
    text("bmi1"),
    text("bmi2"),
    text("lzcnt"),
    text("movbe"),
    text("aes"),
    text("pclmulqdq"),
    text("sha"),
    text("vaes"),
    text("vpclmulqdq"),
    text("avx512f"),
    text("avx512bw"),
    text("avx512cd"),
    text("avx512dq"),
    text("avx512vl"),
}};
static_assert(feature_names.back().size_bytes != 0, "every feature has a name");

constexpr u64 bit(Feature feature) noexcept {
    return u64{1} << static_cast<u32>(feature);
}

u64 bit_if(Feature feature, bool is_present) noexcept {
    return is_present ? bit(feature) : 0;
}

void write_stderr(Text message) noexcept {
    base_detail::write_stderr(message.data, message.size_bytes);
}

[[noreturn]] void refuse(u64 missing_bits) noexcept {
    write_stderr(text("cogitar: this CPU lacks instruction sets the build needs:"));
    for (u32 index = 0; index < feature_count; ++index) {
        if ((missing_bits & bit(static_cast<Feature>(index))) != 0) {
            write_stderr(text(" "));
            write_stderr(feature_names[index]);
        }
    }
    write_stderr(text(". Use a build for an older x86-64 level (HX_X86_LEVEL).\n"));
    std::_Exit(baseline_missing_exit_code);
}

// The level-1 instructions are guaranteed in 64-bit mode.
constexpr u64 level_2_bits = bit(Feature::cmpxchg16b) | bit(Feature::lahf_sahf) |
                             bit(Feature::popcnt) | bit(Feature::sse3) | bit(Feature::sse4_1) |
                             bit(Feature::sse4_2) | bit(Feature::ssse3);
constexpr u64 level_3_bits = level_2_bits | bit(Feature::avx) | bit(Feature::avx2) |
                             bit(Feature::bmi1) | bit(Feature::bmi2) | bit(Feature::f16c) |
                             bit(Feature::fma) | bit(Feature::lzcnt) | bit(Feature::movbe) |
                             bit(Feature::osxsave);
constexpr u64 level_4_bits = level_3_bits | bit(Feature::avx512f) | bit(Feature::avx512bw) |
                             bit(Feature::avx512cd) | bit(Feature::avx512dq) |
                             bit(Feature::avx512vl);

u64 baseline_bits() noexcept {
    static_assert(HX_X86_LEVEL >= 1 && HX_X86_LEVEL <= 4);
    if constexpr (HX_X86_LEVEL == 1) {
        return 0;
    } else if constexpr (HX_X86_LEVEL == 2) {
        return level_2_bits;
    } else if constexpr (HX_X86_LEVEL == 3) {
        return level_3_bits;
    } else {
        return level_4_bits;
    }
}

u64 detect_bits() noexcept {
    const u32 basic_leaf_max = detail::maximum_leaf(0);
    const u32 extended_leaf_max = detail::maximum_leaf(0x80000000u);
    const auto basic = detail::query(basic_leaf_max, leaf_basic);
    const auto extended = detail::query(basic_leaf_max, leaf_extended_features);
    const auto info = detail::query(extended_leaf_max, leaf_extended_info);
    const auto power = detail::query(extended_leaf_max, leaf_advanced_power);

    // AVX instructions fault unless the OS saves their registers, which CPUID alone doesn't say.
    const u64 xcr0 = (basic.ecx & mask_OSXSAVE) != 0 ? _xgetbv(0) : 0;
    const bool has_avx_state = (xcr0 & xcr0_avx_state) == xcr0_avx_state;
    const bool has_avx512_state = has_avx_state && (xcr0 & xcr0_avx512_state) == xcr0_avx512_state;

    u64 bits = 0;
    bits |= bit_if(Feature::invariant_ticks, (power.edx & invariant_tsc_bit) != 0);
    bits |= bit_if(Feature::cmpxchg16b, (basic.ecx & mask_CMPXCHG16B) != 0);
    bits |= bit_if(Feature::lahf_sahf, (info.ecx & mask_LAHF_LM) != 0);
    bits |= bit_if(Feature::popcnt, (basic.ecx & mask_POPCNT) != 0);
    bits |= bit_if(Feature::sse3, (basic.ecx & mask_SSE3) != 0);
    bits |= bit_if(Feature::ssse3, (basic.ecx & mask_SSSE3) != 0);
    bits |= bit_if(Feature::sse4_1, (basic.ecx & mask_SSE4_1) != 0);
    bits |= bit_if(Feature::sse4_2, (basic.ecx & mask_SSE4_2) != 0);
    bits |= bit_if(Feature::osxsave, (basic.ecx & mask_OSXSAVE) != 0);
    bits |= bit_if(Feature::movbe, (basic.ecx & mask_MOVBE) != 0);
    bits |= bit_if(Feature::aes, (basic.ecx & mask_AES) != 0);
    bits |= bit_if(Feature::pclmulqdq, (basic.ecx & mask_PCLMUL) != 0);
    bits |= bit_if(Feature::bmi1, (extended.ebx & mask_BMI) != 0);
    bits |= bit_if(Feature::bmi2, (extended.ebx & mask_BMI2) != 0);
    bits |= bit_if(Feature::sha, (extended.ebx & mask_SHA) != 0);
    bits |= bit_if(Feature::lzcnt, (info.ecx & mask_LZCNT) != 0);
    bits |= bit_if(Feature::avx, has_avx_state && (basic.ecx & mask_AVX) != 0);
    bits |= bit_if(Feature::fma, has_avx_state && (basic.ecx & mask_FMA) != 0);
    bits |= bit_if(Feature::f16c, has_avx_state && (basic.ecx & mask_F16C) != 0);
    bits |= bit_if(Feature::avx2, has_avx_state && (extended.ebx & mask_AVX2) != 0);
    bits |= bit_if(Feature::vaes, has_avx_state && (extended.ecx & mask_VAES) != 0);
    bits |= bit_if(Feature::vpclmulqdq, has_avx_state && (extended.ecx & mask_VPCLMULQDQ) != 0);
    bits |= bit_if(Feature::avx512f, has_avx512_state && (extended.ebx & mask_AVX512F) != 0);
    bits |= bit_if(Feature::avx512bw, has_avx512_state && (extended.ebx & mask_AVX512BW) != 0);
    bits |= bit_if(Feature::avx512cd, has_avx512_state && (extended.ebx & mask_AVX512CD) != 0);
    bits |= bit_if(Feature::avx512dq, has_avx512_state && (extended.ebx & mask_AVX512DQ) != 0);
    bits |= bit_if(Feature::avx512vl, has_avx512_state && (extended.ebx & mask_AVX512VL) != 0);

    if ((bits & bit(Feature::avx2)) != 0) {
        HX_ASSERT((bits & bit(Feature::avx)) != 0);
    }
    HX_ASSERT((bits & detail::detected_bit) == 0);
    return bits;
}

void check_bits(u64 detected_bits, u64 required_bits) noexcept {
    const u64 missing_bits = required_bits & ~detected_bits;
    if (missing_bits != 0) {
        refuse(missing_bits);
    }
}

#if !defined(HX_PLATFORM_WINDOWS)
constinit u64 g_startup_check_ticks = 0;

// Run before other initializers can use unsupported instructions.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wglobal-constructors"

HX_CONSTRUCTOR(101) void check_baseline_at_startup() noexcept {
    const u64 start_ticks = __rdtsc();
    const u64 bits = detail::detect_and_check_baseline();
    g_startup_check_ticks = __rdtsc() - start_ticks;
    HX_ASSERT((bits & detail::detected_bit) != 0);
    cogitar_x86_baseline_checked = true;
    require_ieee_fp_environment();
}

#pragma clang diagnostic pop
#endif

}

bool is_ieee_fp_environment() noexcept {
    constexpr u32 ieee_default = _MM_MASK_MASK | _MM_ROUND_NEAREST;
    return (_mm_getcsr() & ~static_cast<u32>(_MM_EXCEPT_MASK)) == ieee_default;
}

void require_ieee_fp_environment() noexcept {
    if (!is_ieee_fp_environment()) [[unlikely]] {
        write_stderr(text("cogitar: non-IEEE floating-point environment (MXCSR); require "
                          "nearest-even rounding, gradual underflow and masked exceptions.\n"));
        std::_Exit(non_ieee_fp_exit_code);
    }
}

FeatureSet build_baseline() noexcept {
    FeatureSet baseline;
    baseline.bits = baseline_bits();
    HX_ASSERT((baseline.bits & detail::detected_bit) == 0);
    return baseline;
}

FeatureSet detect_features() noexcept {
    FeatureSet detected;
    detected.bits = detect_bits();
    return detected;
}

KernelTier best_kernel_tier(FeatureSet detected) noexcept {
    const u64 bits = detected.bits;
    HX_ASSERT((bits >> feature_count) == 0);
    if ((bits & level_4_bits) == level_4_bits) return KernelTier::avx512;
    if ((bits & level_3_bits) == level_3_bits) return KernelTier::avx2;
    if ((bits & level_2_bits) == level_2_bits) return KernelTier::sse4_2;
    return KernelTier::scalar;
}

void check_baseline(FeatureSet detected, FeatureSet required) noexcept {
    check_bits(detected.bits, required.bits);
}

u64 startup_check_ticks() noexcept {
#if defined(HX_PLATFORM_WINDOWS)
    return 0;
#else
    return g_startup_check_ticks;
#endif
}

namespace detail {

u64 detect_and_check_baseline() noexcept {
    const u64 detected_bits = detect_bits();
    check_bits(detected_bits, baseline_bits());
    const u64 bits = detected_bits | detected_bit;
    g_feature_bits.store(bits, std::memory_order_relaxed);
    HX_ASSERT(bits != 0);
    return bits;
}

}

}

#if defined(HX_PLATFORM_WINDOWS) && HX_X86_LEVEL > 1
// Without a constructor attribute, the library group runs this before any user initializer.
#pragma warning(push)
#pragma warning(disable : 4073)
#pragma init_seg(lib)
#pragma warning(pop)

namespace {

struct StartupBaselineCheck {
    StartupBaselineCheck() noexcept {
        const hx::u64 bits = hx::cpu::detail::detect_and_check_baseline();
        HX_ASSERT((bits & hx::cpu::detail::detected_bit) != 0);
        cogitar_x86_baseline_checked = true;
    }
};

const StartupBaselineCheck startup_baseline_check;

}
#endif
