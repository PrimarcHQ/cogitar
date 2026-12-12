#pragma once

#include "cogitar/base/types.hpp"

#include <optional>

namespace hx::cpu {

enum class KernelTier : u8;

[[nodiscard]] u8 kernel_tier_rank(KernelTier tier) noexcept;
[[nodiscard]] std::optional<KernelTier> parse_kernel_tier_name(const char* name) noexcept;
[[nodiscard]] KernelTier clamp_kernel_tier(KernelTier requested,
                                           KernelTier best_available) noexcept;
[[nodiscard]] bool kernel_tier_supported_on_host(KernelTier tier) noexcept;

}
