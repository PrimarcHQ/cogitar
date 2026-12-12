#pragma once

#include "cogitar/base/types.hpp"

#include <optional>

namespace hx::cpu::detail {

struct TscLeaf {
    u32 eax = 0;
    u32 ebx = 0;
    u32 ecx = 0;
};

// A zero ratio input means the CPU does not report a usable rate.
[[nodiscard]] constexpr std::optional<u64> decode_tsc_leaf(TscLeaf leaf) noexcept {
    if (leaf.eax == 0 || leaf.ebx == 0 || leaf.ecx == 0) {
        return std::nullopt;
    }
    const u64 rate = u64{leaf.ecx} * leaf.ebx / leaf.eax;
    if (rate == 0) {
        return std::nullopt;
    }
    return rate;
}

}
