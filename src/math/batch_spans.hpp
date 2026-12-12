#pragma once

#include "cogitar/base/assert.hpp"

#include <cstdint>
#include <span>

namespace hx::math::detail {

template <class A, class B>
bool disjoint(std::span<A> a, std::span<B> b) noexcept {
    if (a.empty() || b.empty()) return true;
    const auto first = reinterpret_cast<std::uintptr_t>(a.data());
    const auto second = reinterpret_cast<std::uintptr_t>(b.data());
    return first < second ? second - first >= a.size_bytes() : first - second >= b.size_bytes();
}

template <class T>
void check_pair(std::span<const T> in, std::span<T> out) noexcept {
    HX_CHECK(in.size() == out.size());
    HX_CHECK(in.data() == out.data() || disjoint(in, out));
}

}
