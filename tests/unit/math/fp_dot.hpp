#pragma once

#include "cogitar/base/assert.hpp"
#include "cogitar/base/config.hpp"
#include "cogitar/base/types.hpp"

#include <array>
#include <bit>
#include <cstring>
#include <span>
#include <utility>

namespace hx::test::fp {

using DotInput = std::span<const f32>;

[[nodiscard]] f32 dot_unfused(DotInput a, DotInput b) noexcept;
[[nodiscard]] f32 dot_contracted(DotInput a, DotInput b) noexcept;
[[nodiscard]] f32 dot_explicit_fma(DotInput a, DotInput b) noexcept;

#if defined(HX_CPU_X86)
using DotLane [[gnu::vector_size(16)]] = f32;
inline constexpr usize dot_right_count = 2;
inline constexpr usize dot_lane_width = 4;
#else
using DotLane = f32;
inline constexpr usize dot_right_count = 4;
inline constexpr usize dot_lane_width = 1;
#endif
inline constexpr usize dot_left_count = 4;
static_assert(sizeof(DotLane) == dot_lane_width * sizeof(f32));
inline constexpr usize dot_left_terms = dot_left_count * dot_lane_width;
inline constexpr usize dot_right_terms = dot_right_count * dot_lane_width;
inline constexpr usize dot_stream_count = dot_left_count * dot_right_count * dot_lane_width;

[[nodiscard]] f32 dot_throughput_unfused(DotInput a, DotInput b, usize passes) noexcept;
[[nodiscard]] f32 dot_throughput_contracted(DotInput a, DotInput b, usize passes) noexcept;
[[nodiscard]] f32 dot_throughput_explicit_fma(DotInput a, DotInput b, usize passes) noexcept;

template <usize Count>
[[nodiscard]] static std::array<DotLane, Count> dot_operands(const f32* source) noexcept {
    std::array<DotLane, Count> values{};
    std::memcpy(values.data(), source, Count * sizeof(DotLane));
    return values;
}

// Internal linkage lets the contracted and uncontracted TUs compile the same order differently.
template <typename Accumulate>
[[nodiscard]] static f32 dot_throughput(DotInput a, DotInput b, usize passes,
                                        Accumulate accumulate) noexcept {
    constexpr usize chain_count = dot_left_count * dot_right_count;
    const usize block_count = a.size() / dot_left_terms;
    HX_ASSERT(a.size() % dot_left_terms == 0);
    HX_ASSERT(b.size() == block_count * dot_right_terms);
    std::array<DotLane, chain_count> sums{};
    for (usize pass = 0; pass < passes; ++pass) {
        for (usize index = 0; index < block_count; ++index) {
            // Reuse inputs across distinct products so load issue need not dominate FP issue.
            const auto left = dot_operands<dot_left_count>(a.data() + index * dot_left_terms);
            const auto right = dot_operands<dot_right_count>(b.data() + index * dot_right_terms);
            [&]<usize... Chain>(std::index_sequence<Chain...>) {
                ((sums[Chain] = accumulate(left[Chain / dot_right_count],
                                           right[Chain % dot_right_count], sums[Chain])),
                 ...);
            }(std::make_index_sequence<chain_count>{});
        }
    }
    f32 total = 0.0f;
    for (const f32 sum : std::bit_cast<std::array<f32, dot_stream_count>>(sums)) {
        total += sum;
    }
    return total;
}

}
