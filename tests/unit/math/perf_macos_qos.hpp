#pragma once

// Same QoS uplift as tests/unit/math/perf_geometry.cpp (user-interactive on macOS).

#if defined(HX_PLATFORM_MACOS)
#include <pthread.h>

#include <cstdio>

inline void perf_request_macos_interactive_qos() noexcept {
    if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) != 0) {
        std::fputs("warning: unable to set user-interactive QoS\n", stderr);
    }
}
#else
inline void perf_request_macos_interactive_qos() noexcept {}
#endif
