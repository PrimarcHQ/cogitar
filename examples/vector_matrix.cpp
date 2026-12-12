#include <cogitar/math/mat4x4.hpp>

#include <cstdio>

int main() {
    using namespace hx::math;
    const Vec3 velocity_m_s{2.0f, 0.0f, -1.0f};
    const Vec3 displacement_m = velocity_m_s * 0.5f;
    auto transform = mat4x4_identity;
    transform.columns[3] = {3.0f, 4.0f, 5.0f, 1.0f};
    const Vec4 position_m = transform * extend(displacement_m, 1.0f);
    std::printf("Position: (%g, %g, %g) m\n", position_m.x, position_m.y, position_m.z);
}
