#pragma once

#include "cogitar/base/cpu.hpp"
#include "cogitar/base/types.hpp"

#include <optional>

namespace hx::cpu {

// Reject writes to reserved FPCR fields.
inline constexpr FpControl fpcr_defined_bits =
    (FpControl{0x1Fu} << 8u) | (FpControl{1} << 15u) | (FpControl{7} << 16u) |
    (FpControl{3} << 20u) | (FpControl{3} << 22u) | (FpControl{1} << 19u) | (FpControl{1} << 24u) |
    (FpControl{1} << 25u) | (FpControl{1} << 26u);
inline constexpr FpControl fpcr_flush_to_zero = FpControl{1} << 24u;
inline constexpr FpControl fpcr_flush_to_zero_f16 = FpControl{1} << 19u;
inline constexpr FpControl fpcr_default_nan = FpControl{1} << 25u;
inline constexpr FpControl fpcr_rounding_mask = FpControl{3} << 22u;

[[nodiscard]] u64 ticks_per_s() noexcept;

void set_fp_control(FpControl value) noexcept;

[[nodiscard]] bool startup_baseline_check_ran() noexcept;

namespace detail {

#if defined(HX_PLATFORM_LINUX)
[[nodiscard]] usize cache_line_bytes() noexcept;

using FeatureKeyReader = unsigned long (*)(unsigned long key);
#else
using FeatureKeyReader = std::optional<i32> (*)(const char* key) noexcept;
#endif

[[nodiscard]] FeatureSet detect_features_with(FeatureKeyReader reader) noexcept;

}

}
