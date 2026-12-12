#pragma once

#include "cogitar/base/config.hpp"
#include "cogitar/base/types.hpp"

#if defined(HX_PLATFORM_WINDOWS)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace hx::cpu::detail {

struct Registers {
    u32 eax = 0;
    u32 ebx = 0;
    u32 ecx = 0;
    u32 edx = 0;
};

inline u32 maximum_leaf(u32 range) noexcept {
#if defined(HX_PLATFORM_WINDOWS)
    int values[4];
    __cpuid(values, static_cast<int>(range));
    return static_cast<u32>(values[0]);
#else
    return __get_cpuid_max(range, nullptr);
#endif
}

inline Registers query(u32 leaf_max, u32 leaf) noexcept {
    if (leaf > leaf_max) return {};
#if defined(HX_PLATFORM_WINDOWS)
    int values[4];
    __cpuidex(values, static_cast<int>(leaf), 0);
    return {static_cast<u32>(values[0]), static_cast<u32>(values[1]),
            static_cast<u32>(values[2]), static_cast<u32>(values[3])};
#else
    Registers r;
    __cpuid_count(leaf, 0, r.eax, r.ebx, r.ecx, r.edx);
    return r;
#endif
}

}
