#pragma once

#include "cogitar/base/compiler.h"

#include "cogitar/base/types.hpp"

#ifndef HX_ASSERT_LEVEL
#error "HX_ASSERT_LEVEL must be defined to 0, 1 or 2"
#endif

namespace hx::core {

struct AssertSite {
    const char* expression;
    const char* file;
    u32 line;
    const char* function;
};

using AssertReporter = void (*)(const AssertSite& site, const char* message) noexcept;

void set_assert_reporter(AssertReporter reporter) noexcept;

[[noreturn]] HX_COLD HX_NOINLINE void assert_failed(const AssertSite& site,
                                                   const char* message) noexcept;

}

// Stringify before macro expansion so a report shows the original expression.
#define HX_DETAIL_ASSERT_ON(condition, text, message)                                              \
    (HX_EXPECT(static_cast<bool>(condition), 1)                                                    \
         ? (void)0                                                                                 \
         : ::hx::core::assert_failed(                                                              \
               ::hx::core::AssertSite{text, __FILE__, static_cast<::hx::u32>(__LINE__), __func__}, \
               message))

#define HX_DETAIL_ASSERT_OFF(condition) ((void)sizeof((condition)))

#define HX_CHECK(condition) HX_DETAIL_ASSERT_ON(condition, #condition, nullptr)
#define HX_CHECK_MSG(condition, message) HX_DETAIL_ASSERT_ON(condition, #condition, message)

#if HX_ASSERT_LEVEL >= 1
#define HX_ASSERT(condition) HX_DETAIL_ASSERT_ON(condition, #condition, nullptr)
#define HX_ASSERT_MSG(condition, message) HX_DETAIL_ASSERT_ON(condition, #condition, message)
#else
#define HX_ASSERT(condition) HX_DETAIL_ASSERT_OFF(condition)
#define HX_ASSERT_MSG(condition, message) HX_DETAIL_ASSERT_OFF(condition)
#endif

#if HX_ASSERT_LEVEL >= 2
#define HX_ASSERT_SLOW(condition) HX_DETAIL_ASSERT_ON(condition, #condition, nullptr)
#else
#define HX_ASSERT_SLOW(condition) HX_DETAIL_ASSERT_OFF(condition)
#endif

#define HX_UNREACHABLE()                                                                           \
    ::hx::core::assert_failed(::hx::core::AssertSite{"unreachable", __FILE__,                      \
                                                     static_cast<::hx::u32>(__LINE__), __func__},  \
                              nullptr)
