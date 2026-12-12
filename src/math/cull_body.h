/* Frustum culling of many bounds, over the vector layer batch_body.h uses.

Each lane repeats Frustum classify's binary64 operations in the same order, with no fused
multiply-add, so every lane equals the scalar result. The scalar code returns at the first plane
that rejects, but the verdict does not depend on plane order: any back plane means outside, and
inside needs every plane in front.
Included by batch_body.h, after the vector layer is defined. */

#include "cogitar/base/compiler.h"

enum { CULL_SPHERE, CULL_MIN_MAX, CULL_CENTRE };

#define CULL_PLANES 6
#define CULL_MAX_ARRAYS 6

typedef struct {
    double nx[CULL_PLANES], ny[CULL_PLANES], nz[CULL_PLANES], distance_m[CULL_PLANES];
    // A box takes its far corner on the side its normal points to, as the scalar code does.
    unsigned char positive_x[CULL_PLANES], positive_y[CULL_PLANES], positive_z[CULL_PLANES];
} CullPlanes;

typedef struct {
    vm outside;
    vm inside;
    // Lanes whose reconstructed box corners are not finite and ordered; always clear for the
    // forms that take corners or spheres directly.
    vm invalid;
} CullBlock;

static void cull_prepare(CullPlanes *out, const float *planes) {
    for (int p = 0; p < CULL_PLANES; ++p) {
        out->nx[p] = (double)planes[4 * p];
        out->ny[p] = (double)planes[4 * p + 1];
        out->nz[p] = (double)planes[4 * p + 2];
        out->distance_m[p] = (double)planes[4 * p + 3];
        out->positive_x[p] = out->nx[p] >= 0.0;
        out->positive_y[p] = out->ny[p] >= 0.0;
        out->positive_z[p] = out->nz[p] >= 0.0;
    }
}

// dot(normal, point) + distance, in the scalar order.
static HX_FORCE_INLINE vd cull_signed_distance(const CullPlanes *pl, int p, vd x, vd y, vd z) {
    const vd sum = d_add(d_mul(d_splat(pl->nx[p]), x), d_mul(d_splat(pl->ny[p]), y));
    return d_add(d_add(sum, d_mul(d_splat(pl->nz[p]), z)), d_splat(pl->distance_m[p]));
}

static HX_FORCE_INLINE CullBlock cull_sphere_block(const CullPlanes *pl, vd x, vd y, vd z, vd r) {
    const vd zero = d_splat(0.0);
    CullBlock block = {d_lt(zero, zero), d_eq(zero, zero), d_lt(zero, zero)};
    for (int p = 0; p < CULL_PLANES; ++p) {
        const vd centre = cull_signed_distance(pl, p, x, y, z);
        block.outside = m_or(block.outside, d_lt(d_add(centre, r), zero));
        block.inside = m_and(block.inside, d_lt(zero, d_sub(centre, r)));
    }
    return block;
}

static HX_FORCE_INLINE CullBlock cull_box_block(const CullPlanes *pl, vd min_x, vd min_y,
                                                vd min_z, vd max_x, vd max_y, vd max_z) {
    const vd zero = d_splat(0.0);
    CullBlock block = {d_lt(zero, zero), d_eq(zero, zero), d_lt(zero, zero)};
    for (int p = 0; p < CULL_PLANES; ++p) {
        const int px = pl->positive_x[p], py = pl->positive_y[p], pz = pl->positive_z[p];
        const vd high = cull_signed_distance(pl, p, px ? max_x : min_x, py ? max_y : min_y,
                                             pz ? max_z : min_z);
        const vd low = cull_signed_distance(pl, p, px ? min_x : max_x, py ? min_y : max_y,
                                            pz ? min_z : max_z);
        block.outside = m_or(block.outside, d_lt(high, zero));
        block.inside = m_and(block.inside, d_lt(zero, low));
    }
    return block;
}

static HX_FORCE_INLINE CullBlock cull_load_block(const CullPlanes *pl, int form,
                                                 const float *const *in, size_t i) {
    if (form == CULL_SPHERE) {
        return cull_sphere_block(pl, d_load_f32(in[0] + i), d_load_f32(in[1] + i),
                                 d_load_f32(in[2] + i), d_load_f32(in[3] + i));
    }
    const vd a_x = d_load_f32(in[0] + i), a_y = d_load_f32(in[1] + i), a_z = d_load_f32(in[2] + i);
    const vd b_x = d_load_f32(in[3] + i), b_y = d_load_f32(in[4] + i), b_z = d_load_f32(in[5] + i);
    if (form == CULL_MIN_MAX) return cull_box_block(pl, a_x, a_y, a_z, b_x, b_y, b_z);
    // The corners are binary32 sums, as Aabb{centre - extent, centre + extent} stores them. A
    // binary64 sum rounded once to binary32 is the binary32 sum, because 53 >= 2 * 24 + 2.
    const vd min_x = d_round_f32(d_sub(a_x, b_x)), min_y = d_round_f32(d_sub(a_y, b_y));
    const vd min_z = d_round_f32(d_sub(a_z, b_z)), max_x = d_round_f32(d_add(a_x, b_x));
    const vd max_y = d_round_f32(d_add(a_y, b_y)), max_z = d_round_f32(d_add(a_z, b_z));
    CullBlock block = cull_box_block(pl, min_x, min_y, min_z, max_x, max_y, max_z);
    // The scalar classify rejects a box with a non-finite corner or an inverted axis, and a
    // centre or extent near the f32 maximum can overflow a corner to infinity.
    const vd infinity = d_splat(INFINITY);
    vm finite = m_and(d_lt(d_abs(min_x), infinity), d_lt(d_abs(max_x), infinity));
    finite = m_and(finite, m_and(d_lt(d_abs(min_y), infinity), d_lt(d_abs(max_y), infinity)));
    finite = m_and(finite, m_and(d_lt(d_abs(min_z), infinity), d_lt(d_abs(max_z), infinity)));
    const vm ordered = m_and(d_le(min_x, max_x), m_and(d_le(min_y, max_y), d_le(min_z, max_z)));
    block.invalid = m_not(m_and(finite, ordered));
    return block;
}

// Culls up to 64 objects from start. Bit j of the words is object start + j.
static HX_FORCE_INLINE int cull_group(const CullPlanes *pl, int form, const float *const *in,
                                      size_t start, size_t n, uint64_t *visible,
                                      uint64_t *inside) {
    const unsigned lanes = (1u << W) - 1u;
    uint64_t visible_bits = 0, inside_bits = 0;
    unsigned invalid_bits = 0;
    size_t j = 0;
    for (; j + W <= n; j += W) {
        const CullBlock block = cull_load_block(pl, form, in, start + j);
        visible_bits |= (uint64_t)(~m_bits(block.outside) & lanes) << j;
        inside_bits |= (uint64_t)m_bits(block.inside) << j;
        invalid_bits |= m_bits(block.invalid);
    }
    if (j < n) {
        const size_t rest = n - j;
        // Zeros are a valid empty bound, and the padding lanes' bits are masked off.
        float pad[CULL_MAX_ARRAYS][W] = {{0}};
        const float *tail[CULL_MAX_ARRAYS];
        for (int k = 0; k < (form == CULL_SPHERE ? 4 : 6); ++k) {
            memcpy(pad[k], in[k] + start + j, rest * sizeof(float));
            tail[k] = pad[k];
        }
        const CullBlock block = cull_load_block(pl, form, tail, 0);
        const unsigned keep = (1u << rest) - 1u;
        visible_bits |= (uint64_t)(~m_bits(block.outside) & keep) << j;
        inside_bits |= (uint64_t)(m_bits(block.inside) & keep) << j;
        invalid_bits |= m_bits(block.invalid) & keep;
    }
    *visible = visible_bits;
    *inside = inside_bits;
    return invalid_bits != 0;
}

#define CULL_KERNELS(name, form)                                                              \
    BATCH_TARGET int BATCH_NAME(cull_##name##_mask)(const float *planes,                      \
                                                    const float *const *in, uint64_t *out,    \
                                                    size_t count) {                           \
        CullPlanes pl;                                                                        \
        int invalid = 0;                                                                      \
        cull_prepare(&pl, planes);                                                            \
        for (size_t start = 0; start < count; start += 64) {                                  \
            const size_t n = count - start < 64 ? count - start : 64;                         \
            uint64_t visible, inside;                                                         \
            invalid |= cull_group(&pl, form, in, start, n, &visible, &inside);                \
            out[start / 64] = visible;                                                        \
        }                                                                                     \
        return invalid;                                                                       \
    }                                                                                         \
    BATCH_TARGET int BATCH_NAME(cull_##name##_relations)(                                     \
        const float *planes, const float *const *in, uint8_t *out, size_t count) {            \
        CullPlanes pl;                                                                        \
        int invalid = 0;                                                                      \
        cull_prepare(&pl, planes);                                                            \
        for (size_t start = 0; start < count; start += 64) {                                  \
            const size_t n = count - start < 64 ? count - start : 64;                         \
            uint64_t visible, inside;                                                         \
            invalid |= cull_group(&pl, form, in, start, n, &visible, &inside);                \
            /* Inside implies visible, so the two bits add to 0, 1 or 2. */                   \
            for (size_t j = 0; j < n; ++j) {                                                  \
                out[start + j] = (uint8_t)(((visible >> j) & 1u) + ((inside >> j) & 1u));     \
            }                                                                                 \
        }                                                                                     \
        return invalid;                                                                       \
    }

CULL_KERNELS(sphere, CULL_SPHERE)
CULL_KERNELS(min_max, CULL_MIN_MAX)
CULL_KERNELS(centre, CULL_CENTRE)
