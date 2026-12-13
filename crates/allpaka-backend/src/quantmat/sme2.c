// Apple Silicon SME2. Rust checks SME2 support and a 512-bit streaming
// vector length before dispatching the matrix products.
#include <arm_neon.h>
#include <arm_sme.h>
#include <arm_sve.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// One 32-value block across 16 rows. Each 64-byte group feeds four
// successive input columns from all 16 rows into a single SMOPA.
typedef struct {
    float d[16];
    int8_t q[8][64];
} Panel;

static inline int32x4_t load_codes(const int8_t *src, int h, const int8_t *table) {
    if (!table)
        return vreinterpretq_s32_s8(vld1q_s8(src + h * 16));
    uint8x16_t packed = vld1q_u8((const uint8_t *)src);
    uint8x16_t index = h ? vshrq_n_u8(packed, 4) : vandq_u8(packed, vdupq_n_u8(15));
    return vreinterpretq_s32_s8(vqtbl1q_s8(vld1q_s8(table), index));
}

static inline void transpose(Panel *p, int row, const int8_t *src, size_t pitch,
                             const int8_t *table) {
    for (int h = 0; h < 2; ++h) {
        int32x4_t a = load_codes(src, h, table);
        int32x4_t b = load_codes(src + pitch, h, table);
        int32x4_t c = load_codes(src + pitch * 2, h, table);
        int32x4_t d = load_codes(src + pitch * 3, h, table);
        int64x2_t l = vreinterpretq_s64_s32(vzip1q_s32(a, b));
        int64x2_t r = vreinterpretq_s64_s32(vzip1q_s32(c, d));
        vst1q_s8(&p->q[4*h][4*row], vreinterpretq_s8_s64(vzip1q_s64(l, r)));
        vst1q_s8(&p->q[4*h+1][4*row], vreinterpretq_s8_s64(vzip2q_s64(l, r)));
        l = vreinterpretq_s64_s32(vzip2q_s32(a, b));
        r = vreinterpretq_s64_s32(vzip2q_s32(c, d));
        vst1q_s8(&p->q[4*h+2][4*row], vreinterpretq_s8_s64(vzip1q_s64(l, r)));
        vst1q_s8(&p->q[4*h+3][4*row], vreinterpretq_s8_s64(vzip2q_s64(l, r)));
    }
}

// Activation scales are separate, weight scales occupy the first two
// bytes of each Q8_0 or IQ4_NL block. Only activations may have a tail.
void allpaka_pack_q8(Panel *dst, const int8_t *q, const float *scales,
                     const int8_t *iq4_table, size_t blocks, size_t rows) {
    const size_t bytes = scales ? 32 : (iq4_table ? 18 : 34);
    const size_t pitch = blocks * bytes;
    for (size_t j = 0; j < rows; j += 16) {
        const size_t count = rows - j < 16 ? rows - j : 16;
        for (size_t k = 0; k < blocks; ++k) {
            Panel *p = dst + (j/16) * blocks + k;
            const int8_t *row = q + j * pitch + k * bytes;
            if (scales) {
                for (size_t i = 0; i < count; ++i)
                    p->d[i] = scales[(j+i) * blocks + k];
            } else {
                for (int i = 0; i < 16; ++i) {
                    __fp16 d;
                    memcpy(&d, row + pitch * i, 2);
                    p->d[i] = d;
                }
                row += 2;
            }
            size_t i = 0;
            for (; i + 4 <= count; i += 4)
                transpose(p, i, row + i * pitch, pitch, iq4_table);
            for (; i < count; ++i)
                for (int t = 0; t < 8; ++t)
                    memcpy(&p->q[t][4*i], row + i * pitch + 4*t, 4);
        }
    }
}

__arm_locally_streaming
size_t allpaka_sme_columns(void) { return svcntw(); }

// ZA0.S contains a 16 x 16 integer dot for one block. ZA1.S holds
// the running f32 result in groups of four rows. Preserve the order
// of scaling and fused accumulation used by NEON.
__arm_new("za") __arm_locally_streaming
void allpaka_q8_mm16(const Panel *w, const Panel *act, size_t blocks, size_t rows,
                    float *dest, size_t stride) {
    const svbool_t all = svptrue_b8();
    for (size_t r = 0; r < rows; r += 16) {
        const Panel *x = act + (r/16) * blocks;
        svzero_za();
        for (size_t k = 0; k < blocks; ++k) {
            svzero_mask_za(0x11); // Clear only ZA0.S.
            #pragma clang loop unroll(full)
            for (int t = 0; t < 8; ++t)
                svmopa_za32_s8_m(0, all, all, svld1_s8(all, x[k].q[t]), svld1_s8(all, w[k].q[t]));
            const svfloat32_t d = svld1_f32(all, w[k].d);
            #pragma clang loop unroll(full)
            for (int i = 0; i < 16; i += 4) {
                const svint32x4_t dot = svread_hor_za32_s32_vg4(0, i);
                const svfloat32_t dx = svld1rq_f32(svptrue_b32(), x[k].d + i);
                svfloat32x4_t scale = svcreate4_f32(
                    svmul_lane_f32(d, dx, 0), svmul_lane_f32(d, dx, 1),
                    svmul_lane_f32(d, dx, 2), svmul_lane_f32(d, dx, 3));
                svfloat32x4_t value = svcreate4_f32(
                    svcvt_f32_s32_x(all, svget4_s32(dot, 0)),
                    svcvt_f32_s32_x(all, svget4_s32(dot, 1)),
                    svcvt_f32_s32_x(all, svget4_s32(dot, 2)),
                    svcvt_f32_s32_x(all, svget4_s32(dot, 3)));
                svmla_za32_f32_vg1x4(1 + i, scale, value);
            }
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < 16; i += 4) {
            const svfloat32x4_t sum = svread_za32_f32_vg1x4(1 + i);
            const size_t row = r + i;
            if (row < rows)     svst1_f32(all, dest + row * stride, svget4_f32(sum, 0));
            if (row + 1 < rows) svst1_f32(all, dest + (row+1) * stride, svget4_f32(sum, 1));
            if (row + 2 < rows) svst1_f32(all, dest + (row+2) * stride, svget4_f32(sum, 2));
            if (row + 3 < rows) svst1_f32(all, dest + (row+3) * stride, svget4_f32(sum, 3));
        }
    }
}

typedef struct {
    float d[16];
    int16_t sum[4][32];
    int8_t q[64][64];
} KPanel;
typedef struct {
    KPanel weights;
    float dm[16];
    int32_t scales[16][16];
} KWeights;

static inline svfloat32x4_t scaled(svfloat32_t d, const float *data) __arm_streaming {
    svfloat32_t dx = svld1rq_f32(svptrue_b32(), data);
    return svcreate4_f32(svmul_lane_f32(d,dx,0), svmul_lane_f32(d,dx,1),
                         svmul_lane_f32(d,dx,2), svmul_lane_f32(d,dx,3));
}

__arm_new("za") __arm_locally_streaming
void allpaka_k_mm16(const KWeights *w, const KPanel *act, size_t blocks, size_t rows,
                    float *dest, size_t stride, int q6) {
    const svbool_t all = svptrue_b8();
    for (size_t r = 0; r < rows; r += 16) {
        const KPanel *x = act + (r/16) * blocks;
        svzero_za();
        for (size_t k = 0; k < blocks; ++k) {
            // Keep the running FP32 output in ZA1.S, scaled dots in
            // ZA2.S and affine minimum terms in ZA3.S.
            svzero_mask_za(0xcc);
            if (!q6) {
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j)
                    svmopa_za32_s16_m(3, all, all, svld1_s16(all, x[k].sum[j]), svld1_s16(all, w[k].weights.sum[j]));
            }
            for (int j = 0; j < (q6 ? 16 : 8); ++j) {
                svzero_mask_za(0x11);
                int start = j * (q6 ? 4 : 8);
                #pragma clang loop unroll(full)
                for (int t=0; t<4; ++t) {
                    int b = start + t;
                    svmopa_za32_s8_m(0, all, all, svld1_s8(all, x[k].q[b]), svld1_s8(all, w[k].weights.q[b]));
                }
                if (!q6) {
                    #pragma clang loop unroll(full)
                    for (int t=4; t<8; ++t) {
                        int b = start + t;
                        svmopa_za32_s8_m(0, all, all, svld1_s8(all, x[k].q[b]), svld1_s8(all, w[k].weights.q[b]));
                    }
                }
                const svint32_t sc = svld1_s32(all, w[k].scales[j]);
                #pragma clang loop unroll(full)
                for (int i=0; i<16; i+=4) {
                    svint32x4_t dot = svread_hor_za32_s32_vg4(0, i);
                    svadd_za32_s32_vg1x4(2+i, svcreate4_s32(
                        svmul_s32_x(all,svget4_s32(dot,0),sc), svmul_s32_x(all,svget4_s32(dot,1),sc),
                        svmul_s32_x(all,svget4_s32(dot,2),sc), svmul_s32_x(all,svget4_s32(dot,3),sc)));
                }
            }
            const svfloat32_t d = svld1_f32(all,w[k].weights.d);
            const svfloat32_t dm = svld1_f32(all,w[k].dm);
            #pragma clang loop unroll(full)
            for (int i=0; i<16; i+=4) {
                if (!q6) {
                    svfloat32x4_t mins=svcvt_f32_s32_x4(svread_hor_za32_s32_vg4(3,i));
                    svmls_za32_f32_vg1x4(1+i,scaled(dm,x[k].d+i),mins);
                }
                svfloat32x4_t dots=svcvt_f32_s32_x4(svread_za32_s32_vg1x4(2+i));
                svmla_za32_f32_vg1x4(1+i,scaled(d,x[k].d+i),dots);
            }
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < 16; i += 4) {
            const svfloat32x4_t sum = svread_za32_f32_vg1x4(1 + i);
            const size_t row = r + i;
            if (row < rows)     svst1_f32(all, dest + row * stride, svget4_f32(sum, 0));
            if (row + 1 < rows) svst1_f32(all, dest + (row+1) * stride, svget4_f32(sum, 1));
            if (row + 2 < rows) svst1_f32(all, dest + (row+2) * stride, svget4_f32(sum, 2));
            if (row + 3 < rows) svst1_f32(all, dest + (row+3) * stride, svget4_f32(sum, 3));
        }
    }
}
