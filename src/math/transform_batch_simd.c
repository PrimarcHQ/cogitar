#include "cogitar/base/compiler.h"
#include "transform_batch_kernels.h"

#include <float.h>
#include <stdint.h>
#include <string.h>

#if defined(HX_TARGET_LEVEL)
#include <immintrin.h>
#if HX_TARGET_LEVEL == 4
#define KERNEL(name) cogitar_batch_v4_##name
typedef __m512 Lanes;

enum { width = 16 };

#define LOAD _mm512_loadu_ps
#define STORE _mm512_storeu_ps
#define SPLAT _mm512_set1_ps
#define ADD _mm512_add_ps
#define MUL _mm512_mul_ps
#elif HX_TARGET_LEVEL == 3
#define KERNEL(name) cogitar_batch_v3_##name
typedef __m256 Lanes;

enum { width = 8 };

#define LOAD _mm256_loadu_ps
#define STORE _mm256_storeu_ps
#define SPLAT _mm256_set1_ps
#define ADD _mm256_add_ps
#define MUL _mm256_mul_ps
#else
#define KERNEL(name) cogitar_batch_v2_##name
typedef __m128 Lanes;

enum { width = 4 };

#define LOAD _mm_loadu_ps
#define STORE _mm_storeu_ps
#define SPLAT _mm_set1_ps
#define ADD _mm_add_ps
#define MUL _mm_mul_ps
#endif
typedef __m128 Column;
#define COLUMN_SPLAT _mm_set1_ps
#define COLUMN_ADD _mm_add_ps
#define COLUMN_MUL _mm_mul_ps
#define COLUMN_EXTRACT(a, b, n)                                                                    \
    _mm_castsi128_ps(_mm_alignr_epi8(_mm_castps_si128(b), _mm_castps_si128(a), (n) * 4))
#else
#include <arm_neon.h>
#define KERNEL(name) cogitar_batch_neon_##name
typedef float32x4_t Lanes;

enum { width = 4 };

#define LOAD vld1q_f32
#define STORE vst1q_f32
#define SPLAT vdupq_n_f32
#define ADD vaddq_f32
#define MUL vmulq_f32
typedef Lanes Column;
#define COLUMN_SPLAT SPLAT
#define COLUMN_ADD ADD
#define COLUMN_MUL MUL
#define COLUMN_EXTRACT vextq_f32
#endif

static HX_FORCE_INLINE void transform_soa_blocks(const float matrix[12], bool point,
                                                 const float* const in[3], float* const out[3],
                                                 size_t count) {
    size_t i = 0;
    for (; count - i >= width; i += width) {
        const Lanes x = LOAD(in[0] + i);
        const Lanes y = LOAD(in[1] + i);
        const Lanes z = LOAD(in[2] + i);
        for (size_t row = 0; row < 3; ++row) {
            Lanes value = ADD(MUL(SPLAT(matrix[row]), x), MUL(SPLAT(matrix[row + 3]), y));
            value = ADD(value, MUL(SPLAT(matrix[row + 6]), z));
            if (point) value = ADD(value, SPLAT(matrix[row + 9]));
            STORE(out[row] + i, value);
        }
    }
    if (i < count) {
        const float* tail_in[] = {in[0] + i, in[1] + i, in[2] + i};
        float* tail_out[] = {out[0] + i, out[1] + i, out[2] + i};
        cogitar_scalar_transform_soa(matrix, point, tail_in, tail_out, count - i);
    }
}

void KERNEL(transform_soa)(const float matrix[12], bool point, const float* const in[3],
                           float* const out[3], size_t count) {
    // Constant-propagate the homogeneous case instead of branching inside the loop.
    if (point)
        transform_soa_blocks(matrix, true, in, out, count);
    else
        transform_soa_blocks(matrix, false, in, out, count);
}

static HX_FORCE_INLINE Column load_column(const void* source, size_t rows) {
    // Read object representations, not a float array that crosses Vec3/Vec4 subobjects.
    Column column = COLUMN_SPLAT(0.0f);
    memcpy(&column, source, rows * sizeof(float));
    return column;
}

static HX_FORCE_INLINE Column apply_column(const Column a[4], const float v[4], size_t terms,
                                           bool point) {
    Column value =
        COLUMN_ADD(COLUMN_MUL(a[0], COLUMN_SPLAT(v[0])), COLUMN_MUL(a[1], COLUMN_SPLAT(v[1])));
    value = COLUMN_ADD(value, COLUMN_MUL(a[2], COLUMN_SPLAT(v[2])));
    if (terms == 4) return COLUMN_ADD(value, COLUMN_MUL(a[3], COLUMN_SPLAT(v[3])));
    return point ? COLUMN_ADD(value, a[3]) : value;
}

static HX_FORCE_INLINE void apply_vec3(const Column columns[4], const void* in, void* out,
                                       bool point) {
    float v[4];
    memcpy(v, in, 3 * sizeof(float));
    const Column value = apply_column(columns, v, 3, point);
    memcpy(out, &value, 3 * sizeof(float));
}

static HX_FORCE_INLINE void transform_aos_rows(const float matrix[12], bool point, const void* in,
                                               void* out, size_t count) {
    const size_t stride = 3 * sizeof(float);
    const unsigned char* source = in;
    unsigned char* target = out;
    Column a[4];
    for (size_t col = 0; col < 4; ++col)
        a[col] = load_column(matrix + col * 3, 3);
    for (size_t i = 0; i < count; ++i) {
        apply_vec3(a, source + i * stride, target + i * stride, point);
    }
}

void KERNEL(transform_aos)(const float matrix[12], bool point, const void* in, void* out,
                           size_t count) {
    if (point)
        transform_aos_rows(matrix, true, in, out, count);
    else
        transform_aos_rows(matrix, false, in, out, count);
}

static HX_FORCE_INLINE void compose(const void* parent, const void* local, void* out, size_t count,
                                    size_t rows) {
    const size_t stride = rows * sizeof(float);
    const size_t matrix_size = 4 * stride;
    const unsigned char* a = parent;
    const unsigned char* b = local;
    unsigned char* target = out;
    for (size_t i = 0; i < count; ++i) {
        Column columns[4];
        for (size_t col = 0; col < 4; ++col) {
            columns[col] = load_column(a + i * matrix_size + col * stride, rows);
        }
        for (size_t col = 0; col < 4; ++col) {
            const size_t offset = i * matrix_size + col * stride;
            float v[4];
            memcpy(v, b + offset, stride);
            const Column value = apply_column(columns, v, rows, col == 3);
            memcpy(target + offset, &value, stride);
        }
    }
}

void KERNEL(compose_affine)(const void* parent, const void* local, void* out, size_t count) {
    compose(parent, local, out, count, 3);
}

void KERNEL(compose_full)(const void* parent, const void* local, void* out, size_t count) {
    compose(parent, local, out, count, 4);
}

static HX_FORCE_INLINE void skin(const void* palette, const void* influences, const void* in,
                                 void* out, const void* directions, void* out_directions,
                                 size_t count, bool has_directions) {
    const size_t stride = 3 * sizeof(float);
    const size_t matrix_size = 4 * stride;
    const unsigned char* matrices = palette;
    const unsigned char* weights = influences;
    const unsigned char* positions = in;
    unsigned char* target = out;
    const unsigned char* frames = directions;
    unsigned char* target_frames = out_directions;
    for (size_t i = 0; i < count; ++i) {
        uint16_t joints[4];
        float factors[4];
        const unsigned char* vertex = weights + i * (sizeof(joints) + sizeof(factors));
        memcpy(joints, vertex, sizeof(joints));
        memcpy(factors, vertex + sizeof(joints), sizeof(factors));
        // Blend contiguous chunks before unpacking. Padding every joint's columns first adds
        // loads and lane inserts without contributing to any coefficient.
        Column packed[3];
        for (size_t slot = 0; slot < 4; ++slot) {
            const unsigned char* matrix = matrices + joints[slot] * matrix_size;
            const Column factor = COLUMN_SPLAT(factors[slot]);
            for (size_t chunk = 0; chunk < 3; ++chunk) {
                const Column term =
                    COLUMN_MUL(load_column(matrix + chunk * sizeof(Column), 4), factor);
                packed[chunk] = slot == 0 ? term : COLUMN_ADD(packed[chunk], term);
            }
        }
        const Column blended[4] = {packed[0], COLUMN_EXTRACT(packed[0], packed[1], 3),
                                   COLUMN_EXTRACT(packed[1], packed[2], 2),
                                   COLUMN_EXTRACT(packed[2], COLUMN_SPLAT(0.0f), 1)};
        apply_vec3(blended, positions + i * stride, target + i * stride, true);
        if (has_directions) {
            const size_t offset = i * 2 * stride;
            apply_vec3(blended, frames + offset, target_frames + offset, false);
            apply_vec3(blended, frames + offset + stride, target_frames + offset + stride, false);
        }
    }
}

void KERNEL(skin)(const void* palette, const void* influences, const void* positions, void* out,
                  const void* directions, void* out_directions, size_t count) {
    if (directions != NULL)
        skin(palette, influences, positions, out, directions, out_directions, count, true);
    else
        skin(palette, influences, positions, out, NULL, NULL, count, false);
}

#if defined(HX_TARGET_LEVEL)
#define COLUMN_SUB _mm_sub_ps
#define COLUMN_YZX(v) _mm_shuffle_ps(v, v, _MM_SHUFFLE(3, 0, 2, 1))
#define COLUMN_W(v) _mm_shuffle_ps(v, v, _MM_SHUFFLE(3, 3, 3, 3))
#define SQRT_NORM(v) _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(v)))
#else
#define COLUMN_SUB vsubq_f32
#define COLUMN_YZX(v)                                                                             \
    vreinterpretq_f32_u8(vqtbl1q_u8(                                                              \
        vreinterpretq_u8_f32(v), (uint8x16_t){4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 12, 13, 14, 15}))
#define COLUMN_W(v) vdupq_laneq_f32(v, 3)
#define SQRT_NORM(v) vgetq_lane_f32(vsqrtq_f32(vdupq_n_f32(v)), 0)
#endif

static HX_FORCE_INLINE float dot_quat(Column a, Column b) {
    float products[4];
    const Column product = COLUMN_MUL(a, b);
    memcpy(products, &product, sizeof(products));
    return products[0] + products[1] + products[2] + products[3];
}

static HX_FORCE_INLINE Column cross_xyz(Column a, Column a_yzx, Column b) {
    // Rotate the completed products back into xyz to reuse one permutation of the joint.
    const Column zxy = COLUMN_SUB(COLUMN_MUL(a, COLUMN_YZX(b)), COLUMN_MUL(a_yzx, b));
    return COLUMN_YZX(zxy);
}

static HX_FORCE_INLINE Column rotate_xyz(Column real, Column real_yzx, const void* input) {
    const Column v = load_column(input, 3);
    const Column t = COLUMN_MUL(cross_xyz(real, real_yzx, v), COLUMN_SPLAT(2.0f));
    return COLUMN_ADD(COLUMN_ADD(v, COLUMN_MUL(t, COLUMN_W(real))), cross_xyz(real, real_yzx, t));
}

static HX_FORCE_INLINE bool blend_dqs(const unsigned char* palette, const void* vertex,
                                     Column* real, Column* dual) {
    uint16_t joints[4];
    float weights[4];
    memcpy(joints, vertex, sizeof(joints));
    memcpy(weights, (const unsigned char*)vertex + sizeof(joints), sizeof(weights));
    size_t pivot_slot = 0;
    while (pivot_slot < 4 && weights[pivot_slot] == 0) ++pivot_slot;
    if (pivot_slot == 4) return false;

    const size_t stride = 2 * sizeof(Column);
    const Column pivot = load_column(palette + joints[pivot_slot] * stride, 4);
    for (size_t slot = 0; slot < 4; ++slot) {
        const unsigned char* joint = palette + joints[slot] * stride;
        const Column rotation = load_column(joint, 4);
        const float alignment = dot_quat(pivot, rotation);
        // Share the rare exact-orthogonality tie break with the oracle.
        if (alignment == 0) return false;
        const Column weight = COLUMN_SPLAT(alignment < 0 ? -weights[slot] : weights[slot]);
        const Column r = COLUMN_MUL(rotation, weight);
        const Column d = COLUMN_MUL(load_column(joint + sizeof(Column), 4), weight);
        *real = slot == 0 ? r : COLUMN_ADD(*real, r);
        *dual = slot == 0 ? d : COLUMN_ADD(*dual, d);
    }
    const float norm_squared = dot_quat(*real, *real);
    if (norm_squared < FLT_MIN) return false;
    const Column scale = COLUMN_SPLAT(1.0f / SQRT_NORM(norm_squared));
    *real = COLUMN_MUL(*real, scale);
    *dual = COLUMN_MUL(*dual, scale);
    return true;
}

static HX_FORCE_INLINE void skin_dqs(const void* palette, const void* influences, const void* in,
                                    void* out, const void* directions, void* out_directions,
                                    size_t count, bool has_directions) {
    const size_t stride = 3 * sizeof(float);
    const size_t influence_size = 4 * (sizeof(uint16_t) + sizeof(float));
    const unsigned char* weights = influences;
    const unsigned char* positions = in;
    unsigned char* target = out;
    const unsigned char* frames = directions;
    unsigned char* target_frames = out_directions;
    // As with LBS, lanes work across coefficients, not vertices, so even a one-vertex tail
    // uses the full coefficient kernel.
    for (size_t i = 0; i < count; ++i) {
        Column real, dual;
        const void* vertex = weights + i * influence_size;
        const void* point = positions + i * stride;
        void* point_out = target + i * stride;
        const size_t offset = i * 2 * stride;
        const void* frame = has_directions ? frames + offset : NULL;
        void* frame_out = has_directions ? target_frames + offset : NULL;
        if (!blend_dqs(palette, vertex, &real, &dual)) {
            cogitar_scalar_skin_dqs(palette, vertex, point, point_out, frame, frame_out, 1);
            continue;
        }
        const Column real_yzx = COLUMN_YZX(real);
        const Column translation = COLUMN_MUL(
            COLUMN_ADD(COLUMN_SUB(COLUMN_MUL(dual, COLUMN_W(real)),
                                  COLUMN_MUL(real, COLUMN_W(dual))),
                       cross_xyz(real, real_yzx, dual)),
            COLUMN_SPLAT(2.0f));
        const Column position = COLUMN_ADD(rotate_xyz(real, real_yzx, point), translation);
        memcpy(point_out, &position, stride);
        if (has_directions) {
            const Column normal = rotate_xyz(real, real_yzx, frame);
            const Column tangent = rotate_xyz(real, real_yzx, frames + offset + stride);
            memcpy(frame_out, &normal, stride);
            memcpy(target_frames + offset + stride, &tangent, stride);
        }
    }
}

void KERNEL(skin_dqs)(const void* palette, const void* influences, const void* positions, void* out,
                      const void* directions, void* out_directions, size_t count) {
    if (directions != NULL)
        skin_dqs(palette, influences, positions, out, directions, out_directions, count, true);
    else
        skin_dqs(palette, influences, positions, out, NULL, NULL, count, false);
}
