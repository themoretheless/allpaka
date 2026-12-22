
#include <metal_stdlib>
using namespace metal;

// Device-scope fences (thread_scope_device) arrived in MSL 3.2. On older
// Metal the only memory order is relaxed, and the threadgroup_barrier with
// mem_device that surrounds every wait and publish is the strongest ordering
// available, so the fence compiles away there instead of failing the whole
// library.
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 320
#define DEVICE_FENCE() atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)
#else
#define DEVICE_FENCE() ((void)0)
#endif

// Batched matvec, one SIMD group per weight row: the 32 lanes walk the row's
// quant blocks round-robin, so the group's reads are contiguous and coalesce,
// and lane partial sums fold with simd_sum at the end. Each lane accumulates
// TILE activation rows at once, so the (expensive) weight bytes are read once
// per tile instead of once per token.
//
// TILE is a function constant, not a kernel argument, and that is the whole
// point: with a runtime row count the compiler cannot unroll the inner loops,
// and every `total[i]` becomes a dynamically indexed thread array, which MSL
// backs with thread-local *memory* rather than registers. The q4_k/q5_k
// kernels carry five such arrays through their innermost loop, so the spill
// costs several memory round trips per quant block. Specialising the pipeline
// per row count keeps all of them in registers.
//
// The host compiles one variant per power of two up to 8 and splits any batch
// into exactly-sized tiles, so a dispatch never reads or writes a row that
// does not exist - there is no padding and no tail guard.
// MSL cannot size an array with a function constant, so the accumulators
// are declared at the maximum tile and only the first TILE entries are
// touched. The loops over them have a compile-time bound, so they unroll,
// every index becomes a literal, and the unused tail is dead code the
// compiler drops - which is what keeps the live entries in registers.
constant constexpr uint MAXT = 8;
constant uint TILE [[function_constant(0)]];

// Lanes per output row. The kernels give each lane whole quant blocks of a
// row, so a fixed 32 lanes leave most of the SIMD group idle whenever a row
// holds fewer than 32 blocks - and that is the normal case, not the corner
// one: a 30B expert's down projection is 768 wide, three 256-element blocks,
// so 3 lanes of 32 did the work and the other 29 waited. The host picks LPR
// to match the row and packs 32/LPR rows into each SIMD group instead.
//
// A power of two dividing 32, so the lane groups line up with the SIMD group
// and the partial sums fold with shuffles inside each group.
constant uint LPR [[function_constant(1)]];

// Expert-indexed dispatch: when set, one dispatch covers `idx.slots` experts
// whose ids a previous dispatch (softmax_topk) wrote on the GPU. The row id
// splits into (slot, row-within-expert); the weight pointer advances by the
// slot's expert, and x optionally advances per slot (the down projection
// consumes per-slot activations, gate/up share one x). Compiled out entirely
// when false - the CPU-routed paths bind nothing extra.
constant bool INDEXED [[function_constant(2)]];

// Narrow-MMA mode for tail tiles of the grouped mm (<=16 live token
// columns). Compile-time switch so the A/B is a pipeline swap.
constant bool MMID_NARROW [[function_constant(20)]];

// SwiGLU folded into the activation reads of the DOWN matvec: x is the raw
// gate output, buffer 8 the raw up output, and every load computes
// silu(gate) * up on the fly. Removes the tiny standalone swiglu dispatch
// and one barrier per decoded layer.
constant bool SWIGLU_X [[function_constant(3)]];

// Spin-flag ordering instead of an encoder barrier: the producer publishes
// an epoch to a device atomic after a device-scope fence, and each consumer
// threadgroup's first thread spins until the epoch arrives. Removes the
// full-pipeline drain a memory barrier costs; the producer dispatch is
// encoded first, so it is resident before the consumers saturate the GPU.
constant bool WAIT_X [[function_constant(4)]];

// Dual gate/up dispatch: the flat row space covers the gate matrix's rows
// then the up matrix's (same shape, same expert ids, shared x), reading the
// second weights from buffer 11 and writing its rows to buffer 13. One
// launch per layer instead of two. INDEXED only; the host guarantees
// n_out*slots is even so the 2-row simdgroup pairs never straddle the
// gate/up boundary.
constant bool DUAL_GW [[function_constant(5)]];

// Verification can dispatch one decode dot product per token without
// changing the single-row reduction. Expert kernels have ragged strides
// and slots. Plain projections put their token index in the y dimension.
constant bool TOKEN_ROWS [[function_constant(6)]];
constant bool ROWS = TOKEN_ROWS && INDEXED;
constant bool DENSE_ROWS = TOKEN_ROWS && !INDEXED;

// Last INDEXED slot reads weights from buffer 11 / w2_off instead of
// ids[slot]*stride. Lets the GLM shared expert's Q8_0 down ride in the
// same dispatch as the routed experts (one more parallel slot), dropping
// the separate shared-down launch. Must be pinned false when unused:
// unset bool constants read as TRUE on this Metal.
constant bool SHARED_TAIL [[function_constant(7)]];

// Llama-style mul_mv_id grid for INDEXED decode: slot = tpg.z, rows on x.
// Default ON; ALLPAKA_MV_ID=0 compiles the flat n_out*slots 1D packing.
// Must be pinned explicitly (unset bool == TRUE on this Metal).
constant bool MV_ID_GRID [[function_constant(8)]];

inline float4 sw4(float4 g, float4 u) {
    return u * (g / (1.0f + exp(-g)));
}
inline float sw1(float g, float u) {
    return u * (g / (1.0f + exp(-g)));
}

struct IdxArgs {
    ulong stride;
    uint slots;
    uint x_stride;
    // ROWS only: per-token-row strides of the ids, x and y blocks, plus the
    // token row count. Unused (zero) otherwise.
    uint ids_stride;
    uint x_row_stride;
    uint y_row_stride;
    uint n_rows;
};

// Sum one lane group's partials. simd_shuffle_down works across the whole
// SIMD group, but with LPR a power of two the halving stops before a fold
// would cross into the neighbouring row's lanes.
inline float lane_sum(float v) {
    if (LPR == 32) {
        return simd_sum(v);
    }
    for (uint off = LPR / 2; off > 0; off >>= 1) {
        v += simd_shuffle_down(v, off);
    }
    return v;
}

inline float half_at(device const uchar* p) {
    return (float)(*(device const half*)p);
}

// 0x6400 encodes 1024 in FP16. Placing a byte in its mantissa gives
// exactly 1024 + byte. Subtract the bias and the integer zero point before
// widening to float. The two masks give byte order 0,2,1,3, hence xzyw.
inline float4 unpack_u8x4(uint bytes, half zero) {
    const uint2 bits = (uint2(bytes, bytes >> 8) & 0x00ff00ffu) | 0x64006400u;
    return float4(as_type<half4>(bits).xzyw - (1024.h + zero));
}

kernel void matvec_q8_0(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n_in [[buffer(3)]],
    constant uint& n_out [[buffer(4)]],
    constant ulong& w_off [[buffer(5)]],
    device const uint* ids [[buffer(6)]],
    constant IdxArgs& idx [[buffer(7)]],
    device const float* xu [[buffer(8)]],
    uint tid [[thread_position_in_grid]])
{
    uint jt = tid / LPR;
    uint lane = tid % LPR;
    uint slot = INDEXED ? jt / n_out : 0;
    uint j = INDEXED ? jt % n_out : jt;
    uint ycols = INDEXED ? n_out * idx.slots : n_out;
    // Rows past the end still run - they read row 0 and drop the result -
    // because an early return would take their lanes out of the shuffles
    // the live rows in this SIMD group depend on.
    bool active = INDEXED ? jt < n_out * idx.slots : j < n_out;
    if (!active) {
        j = 0;
        slot = 0;
    }
    if (INDEXED) {
        w += ids[slot] * idx.stride;
        x += (ulong)slot * idx.x_stride;
        if (SWIGLU_X) {
            xu += (ulong)slot * idx.x_stride;
        }
    }
    uint blocks = n_in / 32;
    device const uchar* row = w + w_off + (ulong)j * blocks * 34;
    float total[MAXT] = {0};
    for (uint b = lane; b < blocks; b += LPR) {
        device const uchar* blk = row + b * 34;
        float d = half_at(blk);
        // The 34-byte block is never 4-aligned, so quants load as packed
        // char4 (alignment 1): 8 independent 4-byte loads instead of 32
        // dependent byte loads. Same lesson as matvec_q2_k's word loads -
        // decode is latency-bound on exactly these.
        device const packed_char4* qs = (device const packed_char4*)(blk + 2);
        float s[MAXT] = {0};
        for (uint l4 = 0; l4 < 8; l4++) {
            float4 qv = float4(qs[l4]);
            for (uint i = 0; i < TILE; i++) {
                float4 xv = ((device const float4*)(x + i * n_in + b * 32))[l4];
                if (SWIGLU_X) {
                    float4 uv = ((device const float4*)(xu + i * n_in + b * 32))[l4];
                    xv = sw4(xv, uv);
                }
                s[i] += dot(qv, xv);
            }
        }
        for (uint i = 0; i < TILE; i++) total[i] += d * s[i];
    }
    for (uint i = 0; i < TILE; i++) {
        float s = lane_sum(total[i]);
        if (active && lane == 0) y[i * ycols + jt] = s;
    }
}



// Port of llama.cpp's kernel_mul_mv_q8_0_f32 structure (MIT): NR0 rows per
// SIMD group via LPR (default NR0=2). INDEXED requires n_out % NR0 == 0.
// Decode INDEXED uses llama mul_mv_id geometry: grid.z = slot, grid.x covers
// n_out (ALLPAKA_MV_ID=0 keeps flat n_out*slots 1D). SWIGLU_X / SHARED_TAIL
// as before. qs loads are packed_char4 (34-byte blocks).
template<bool Grouped>
kernel void matvec_q8_0_mv(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n_in [[buffer(3)]],
    constant uint& n_out [[buffer(4)]],
    constant ulong& w_off [[buffer(5)]],
    device const uint* ids [[buffer(6)]],
    constant IdxArgs& idx [[buffer(7)]],
    device const float* xu [[buffer(8)]],
    device const uchar* w2 [[buffer(11)]],
    constant ulong& w2_off [[buffer(12)]],
    device float* y2 [[buffer(13)]],
    uint3 tpg [[thread_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]])
{
    if (DENSE_ROWS) {
        x += (ulong)tpg.y * n_in;
        y += (ulong)tpg.y * n_out;
        if (SWIGLU_X) xu += (ulong)tpg.y * n_in;
    }
    constexpr short NQ = 8;
    const uint NR0 = 32 / LPR;
    // ID grid: one expert slot per z; x walks rows within that expert.
    // ROWS and DUAL_GW stay on the flat 1D packing. MV_ID_GRID opt-out
    // restores flat INDEXED for A/B (ALLPAKA_MV_ID=0).
    const bool id_grid = INDEXED && !ROWS && !DUAL_GW && MV_ID_GRID;
    uint tok = 0;
    uint slot = 0;
    uint j0 = 0;
    uint y_base = 0;
    uint nrows = 0;
    bool any;
    device const uchar* wm = w;
    ulong woff = w_off;
    device float* yout = y;
    if (id_grid) {
        slot = tpg.z;
        j0 = (tpg.x / 32) * NR0;
        any = slot < idx.slots && j0 < n_out;
        if (!any) {
            j0 = 0;
            slot = 0;
        }
        nrows = any ? min(NR0, n_out - j0) : 0u;
        y_base = slot * n_out + j0;
    } else {
        uint gate_rows = INDEXED ? n_out * idx.slots : n_out;
        uint ycols = DUAL_GW ? gate_rows * 2 : gate_rows;
        uint flat = (tpg.x / 32) * NR0;
        any = flat < (ROWS ? gate_rows * idx.n_rows : ycols);
        if (!any) flat = 0;
        tok = ROWS ? flat / gate_rows : 0;
        if (DUAL_GW && flat >= gate_rows) {
            flat -= gate_rows;
            wm = w2;
            woff = w2_off;
            yout = y2;
        }
        uint fr = ROWS ? flat - tok * gate_rows : flat;
        nrows = any ? min(NR0, gate_rows - fr) : 0u;
        slot = INDEXED ? fr / n_out : 0;
        j0 = INDEXED ? fr % n_out : fr;
        y_base = fr;
    }
    if (INDEXED) {
        if (SHARED_TAIL && slot + 1u == idx.slots) {
            wm = w2;
            woff = w2_off;
        } else {
            wm += ids[(ROWS ? tok * idx.ids_stride : 0u) + slot] * idx.stride;
        }
        x += (ulong)tok * idx.x_row_stride + (ulong)slot * idx.x_stride;
        if (SWIGLU_X) {
            xu += (ulong)tok * idx.x_row_stride + (ulong)slot * idx.x_stride;
        }
    }
    uint nb = n_in / 32;
    ulong nb01 = (ulong)nb * 34;
    device const uchar* row0 = wm + woff + (ulong)j0 * nb01;

    const short ix = tiisg / 4;
    const short il = tiisg % 4;
    // A 36-block projection processes four independent groups of
    // eight blocks and folds the remaining four into group zero.
    constexpr ushort groups = Grouped ? 4 : 1;
    float sumf[groups][4] = {};

    device const float* yb = x + (ulong)ix * 32u + (ulong)il * (uint)NQ;
    device const float* ub = xu + (ulong)ix * 32u + (ulong)il * (uint)NQ;

    for (uint ib = ix; ib < nb; ib += 8) {
        float4 a0 = *(device const float4*)(yb + 0);
        float4 a1 = *(device const float4*)(yb + 4);
        if (SWIGLU_X) {
            a0 = sw4(a0, *(device const float4*)(ub + 0));
            a1 = sw4(a1, *(device const float4*)(ub + 4));
        }
        device const uchar* blk = row0 + (ulong)ib * 34u;
        _Pragma("clang loop unroll(full)")
        for (uint row = 0; row < NR0; ++row) {
            device const packed_char4* qs =
                (device const packed_char4*)(blk + 2 + il * NQ);
            float sumq = 0.f;
            if (Grouped) {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) sumq += float(qs[0][i]) * a0[i];
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) sumq += float(qs[1][i]) * a1[i];
            } else {
                sumq = dot(float4(qs[0]), a0) + dot(float4(qs[1]), a1);
            }
            sumf[(ib / 8) % groups][row] += sumq * (float)(*(device const half*)blk);
            ulong step = (row + 1 < nrows) ? nb01 : 0;
            blk += step;
        }
        yb += 8 * 32;
        ub += 8 * 32;
    }

    for (uint row = 0; row < NR0; row++) {
        float s = simd_sum(sumf[0][row]);
        if (Grouped) {
            float partial = tiisg == 0 ? s : 0.f;
            #pragma clang loop unroll(full)
            for (ushort r = 1; r < groups; ++r) {
                const float v = simd_sum(sumf[r][row]);
                if (tiisg == r) partial = v;
            }
            s = simd_sum(partial);
        }
        if (tiisg == 0 && row < nrows) {
            yout[(ROWS ? tok * idx.y_row_stride : 0u) + y_base + row] = s;
        }
    }
}

using q8_mv_t = decltype(matvec_q8_0_mv<false>);
template [[host_name("matvec_q8_0_mv")]] kernel q8_mv_t matvec_q8_0_mv<false>;
template [[host_name("matvec_q8_0_grouped")]] kernel q8_mv_t matvec_q8_0_mv<true>;

// IQ4_NL and Q5_0 blocks are only two-byte aligned.
inline uint load_nibble_word(device const uchar* p) {
    device const ushort* u = (device const ushort*)p;
    return as_type<uint>(ushort2(u[0], u[1]));
}

inline float4 unpack_q5_0(uint nibbles, uint high) {
    // Spread the low four bits of high to bit 4 of each of four bytes.
    const uint fifth = ((high & 15u) * 0x02040810u) & 0x10101010u;
    return unpack_u8x4((nibbles & 0x0f0f0f0fu) | fifth, 16.h);
}

inline float gemma_product(float x, float u) {
    const float h = 0.79788456f * x * (1.0f + 0.044715f * x * x);
    return 0.5f * x * (1.0f + precise::tanh(h)) * u;
}

// Decompose each 32-weight block into two pairs of eight adjacent
// inputs. Each SIMD group shares its activation stripe across NR rows.
template<uint NR, bool Pair>
inline void mv_q5_rows(
        device const uchar* w, device const uchar* up,
        device const float* x, device float* y,
        uint n_in, uint n_out, uint tid) {
    const uint lane = tid & 31;
    const uint first = (tid / 32) * NR;
    if (first >= n_out) return;
    const uint off = (lane & 1) * 8;
    const uint nb = n_in / 32;
    constexpr uint NR0 = Pair ? 2 * NR : NR;
    float sums[NR0] = {};
    for (uint b = lane / 2; b < nb; b += 16) {
        device const float2* a = (device const float2*)(x + b * 32 + off);
        float4 z[4];
        float total = 0.f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            z[i] = float4(a[i], a[i + 8]);
            total += z[i].x;
            total += z[i].y;
            total += z[i].z;
            total += z[i].w;
        }
        const float bias = -16.f * total;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR0; ++r) {
            const uint row = min(first + r % NR, n_out - 1);
            device const uchar* blk = (r < NR ? w : up) + ((ulong)row * nb + b) * 22;
            const uint qh = load_nibble_word(blk + 2) >> off;
            device const ushort* qs = (device const ushort*)(blk + 6 + off);
            float sum = bias;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                uint lo = qs[i];
                uint hi = qh >> (i * 2);
                uint codes = (lo & 0x0f0fu) | ((lo & 0xf0f0u) << 12)
                           | ((hi & 0x10001u) << 4) | ((hi & 0x20002u) << 11);
                const float4 v = float4(as_type<uchar4>(codes));
                sum += z[i].w * v.w;
                sum += z[i].z * v.z;
                sum += z[i].y * v.y;
                sum += z[i].x * v.x;
            }
            sums[r] += half_at(blk) * sum;
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float v = simd_sum(sums[r]);
        if (Pair) v = gemma_product(v, simd_sum(sums[NR + r]));
        if (!lane && first + r < n_out) y[first + r] = v;
    }
}

// Gemma 3 1B uses the same Q5_0 format for both FFN inputs. A SIMD
// group reads each activation stripe once, retaining the accumulation
// order and reductions of the two standalone projections.
kernel void matvec_geglu_q5_0(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n_in [[buffer(3)]],
    constant uint& n_out [[buffer(4)]],
    constant ulong& w_off [[buffer(5)]],
    device const uchar* up [[buffer(7)]],
    constant ulong& u_off [[buffer(8)]],
    uint3 tpg [[thread_position_in_grid]])
{
    const uint tid = tpg.x;
    if (DENSE_ROWS) {
        x += (ulong)tpg.y * n_in;
        y += (ulong)tpg.y * n_out;
    }
    if (LPR == 8) mv_q5_rows<4, true>(w + w_off, up + u_off, x, y, n_in, n_out, tid);
    else if (LPR == 16) mv_q5_rows<2, true>(w + w_off, up + u_off, x, y, n_in, n_out, tid);
    else mv_q5_rows<1, true>(w + w_off, up + u_off, x, y, n_in, n_out, tid);
}

// Both block layouts put 32 codes in 16 bytes. Only Q5_0 has the
// additional high bits. Both require loads with two-byte alignment.
constant half IQ4_NL_VALUES[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline float4 unpack_iq4_nl(uint word) {
    const uchar4 q = as_type<uchar4>(word) & 15;
    return float4(half4(IQ4_NL_VALUES[q.x], IQ4_NL_VALUES[q.y],
                        IQ4_NL_VALUES[q.z], IQ4_NL_VALUES[q.w]));
}

// Split each 32-code block across adjacent lanes. Two output channels
// reuse those activations. Each iteration processes 16 blocks.
// Use the same reduction for direct, indexed and multi-token calls.
inline void iq4_pair(
        device const uchar* w,
        device const float* x, device float* y,
        uint n_in, uint first, uint lane) {
    const uint off = (lane & 1) * 8;
    const uint nb = n_in / 32;
    float sums[2] = {};
    for (uint b = lane / 2; b < nb; b += 16) {
        device const float4* a = (device const float4*)(x + b * 32 + off);
        const float4 x0 = a[0], x1 = a[1], x4 = a[4], x5 = a[5];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 2; ++r) {
            const uint row = first + r;
            device const uchar* blk = w + ((ulong)row * nb + b) * 18;
            const uint q0 = load_nibble_word(blk + 2 + off);
            const uint q1 = load_nibble_word(blk + 6 + off);
            const float4 lo = x0 * unpack_iq4_nl(q0) + x1 * unpack_iq4_nl(q1);
            const float4 hi = x4 * unpack_iq4_nl(q0 >> 4) + x5 * unpack_iq4_nl(q1 >> 4);
            const float4 v = lo + hi;
            sums[r] += half_at(blk) * (v.x + v.y + v.z + v.w);
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 2; ++r) {
        const float sum = simd_sum(sums[r]);
        if (!lane) y[first + r] = sum;
    }
}

template<bool Nonlinear>
kernel void project_nibbles(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n_in [[buffer(3)]],
    constant uint& n_out [[buffer(4)]],
    constant ulong& w_off [[buffer(5)]],
    device const uint* ids [[buffer(6)]],
    constant IdxArgs& idx [[buffer(7)]],
    uint3 tpg [[thread_position_in_grid]])
{
    const uint tid = tpg.x;
    if (DENSE_ROWS) {
        x += (ulong)tpg.y * n_in;
        y += (ulong)tpg.y * n_out;
    }
    if (!Nonlinear && !INDEXED && TILE == 1 && LPR >= 8) {
        if (LPR == 8) mv_q5_rows<4, false>(w + w_off, w, x, y, n_in, n_out, tid);
        else if (LPR == 16) mv_q5_rows<2, false>(w + w_off, w, x, y, n_in, n_out, tid);
        else mv_q5_rows<1, false>(w + w_off, w, x, y, n_in, n_out, tid);
        return;
    }
    const uint item = tid / LPR;
    const uint lane = tid % LPR;
    const uint ycols = INDEXED ? n_out * idx.slots : n_out;
    const bool active = item < ycols * (ROWS ? idx.n_rows : 1);
    // Padded lanes participate in the reduction using a valid slot.
    const uint token = ROWS && active ? item / ycols : 0;
    const uint col = active ? item - token * ycols : 0;
    const uint j = INDEXED ? col % n_out : col;
    if (INDEXED) {
        const uint slot = col / n_out;
        w += ids[(ROWS ? token * idx.ids_stride : 0) + slot] * idx.stride;
        x += (ulong)slot * idx.x_stride;
        if (ROWS) {
            x += (ulong)token * idx.x_row_stride;
            y += (ulong)token * idx.y_row_stride;
        }
    }
    // The paired dot only amortizes its setup on long input rows
    // (at least three complete iterations). Keep the original dot for
    // narrower expert projections, where a rounding difference can
    // change routing. Even widths keep each pair in one expert/token.
    if (Nonlinear && TILE == 1 && LPR == 16 && n_in >= 3 * 16 * 32 && (n_out & 1) == 0) {
        if (active) iq4_pair(w + w_off, x, y + (col - j), n_in, j & ~1u, tid & 31u);
        return;
    }
    constexpr uint bytes = Nonlinear ? 18 : 22;
    uint blocks = n_in / 32;
    device const uchar* row = w + w_off + (ulong)j * blocks * bytes;
    float total[MAXT] = {0};
    for (uint b = lane; b < blocks; b += LPR) {
        device const uchar* blk = row + b * bytes;
        float d = half_at(blk);
        const uint qh = Nonlinear ? 0 : load_nibble_word(blk + 2);
        float s[MAXT] = {0};
        #pragma clang loop unroll(full)
        for (uint l4 = 0; l4 < 4; l4++) {
            const uint q = load_nibble_word(blk + (bytes - 16) + 4 * l4);
            const uint bits = qh >> (4 * l4);
            const float4 q0 = Nonlinear ? unpack_iq4_nl(q) : unpack_q5_0(q, bits);
            const float4 q1 = Nonlinear ? unpack_iq4_nl(q >> 4) : unpack_q5_0(q >> 4, bits >> 16);
            for (uint i = 0; i < TILE; i++) {
                device const float4* xi = (device const float4*)(x + i * n_in + b * 32);
                s[i] += dot(q0, xi[l4]) + dot(q1, xi[l4 + 4]);
            }
        }
        for (uint i = 0; i < TILE; i++) total[i] += d * s[i];
    }
    for (uint i = 0; i < TILE; i++) {
        float s = lane_sum(total[i]);
        if (active && lane == 0) y[i * ycols + col] = s;
    }
}

using project_nibbles_t = decltype(project_nibbles<false>);
template [[host_name("matvec_q5_0")]] kernel project_nibbles_t project_nibbles<false>;
template [[host_name("matvec_iq4_nl")]] kernel project_nibbles_t project_nibbles<true>;


inline void scale_min_k4(uint j, device const uchar* q, thread float& sc, thread float& mn) {
    if (j < 4) {
        sc = (float)(q[j] & 63);
        mn = (float)(q[j + 4] & 63);
    } else {
        sc = (float)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        mn = (float)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

kernel void matvec_q4_k(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n_in [[buffer(3)]],
    constant uint& n_out [[buffer(4)]],
    constant ulong& w_off [[buffer(5)]],
    device const uint* ids [[buffer(6)]],
    constant IdxArgs& idx [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    uint jt = tid / LPR;
    uint lane = tid % LPR;
    uint slot = INDEXED ? jt / n_out : 0;
    uint j = INDEXED ? jt % n_out : jt;
    uint ycols = INDEXED ? n_out * idx.slots : n_out;
    // Rows past the end still run - they read row 0 and drop the result -
    // because an early return would take their lanes out of the shuffles
    // the live rows in this SIMD group depend on.
    bool active = INDEXED ? jt < n_out * idx.slots : j < n_out;
    if (!active) {
        j = 0;
        slot = 0;
    }
    if (INDEXED) {
        w += ids[slot] * idx.stride;
        x += (ulong)slot * idx.x_stride;
    }
    uint blocks = n_in / 256;
    device const uchar* row = w + w_off + (ulong)j * blocks * 144;
    float total[MAXT] = {0};
    for (uint b = lane; b < blocks; b += LPR) {
        device const uchar* blk = row + b * 144;
        float d = half_at(blk);
        float dmin = half_at(blk + 2);
        device const uchar* packed = blk + 4;
        device const uchar* qs = blk + 16;
        float acc_d[MAXT] = {0};
        float acc_m[MAXT] = {0};
        for (uint pair = 0; pair < 4; pair++) {
            device const uchar4* q4 = (device const uchar4*)(qs + pair * 32);
            uint x_lo = b * 256 + pair * 64;
            float sc1, mn1, sc2, mn2;
            scale_min_k4(pair * 2, packed, sc1, mn1);
            scale_min_k4(pair * 2 + 1, packed, sc2, mn2);
            float dot_lo[MAXT] = {0};
            float dot_hi[MAXT] = {0};
            float sum_lo[MAXT] = {0};
            float sum_hi[MAXT] = {0};
            for (uint l4 = 0; l4 < 8; l4++) {
                uchar4 qq = q4[l4];
                float4 q_lo = float4(qq & (uchar4)0x0F);
                float4 q_hi = float4(qq >> 4);
                for (uint i = 0; i < TILE; i++) {
                    device const float4* xi =
                        (device const float4*)(x + i * n_in + x_lo);
                    float4 xl = xi[l4];
                    float4 xh = xi[8 + l4];
                    dot_lo[i] += dot(q_lo, xl);
                    dot_hi[i] += dot(q_hi, xh);
                    sum_lo[i] += xl.x + xl.y + xl.z + xl.w;
                    sum_hi[i] += xh.x + xh.y + xh.z + xh.w;
                }
            }
            for (uint i = 0; i < TILE; i++) {
                acc_d[i] += sc1 * dot_lo[i] + sc2 * dot_hi[i];
                acc_m[i] += mn1 * sum_lo[i] + mn2 * sum_hi[i];
            }
        }
        for (uint i = 0; i < TILE; i++) {
            total[i] += d * acc_d[i] - dmin * acc_m[i];
        }
    }
    for (uint i = 0; i < TILE; i++) {
        float s = lane_sum(total[i]);
        if (active && lane == 0) y[i * ycols + jt] = s;
    }
}

kernel void matvec_q2_k(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n_in [[buffer(3)]],
    constant uint& n_out [[buffer(4)]],
    constant ulong& w_off [[buffer(5)]],
    device const uint* ids [[buffer(6)]],
    constant IdxArgs& idx [[buffer(7)]],
    device const float* xu [[buffer(8)]],
    uint tid [[thread_position_in_grid]])
{
    uint jt = tid / LPR;
    uint lane = tid % LPR;
    uint slot = INDEXED ? jt / n_out : 0;
    uint j = INDEXED ? jt % n_out : jt;
    uint ycols = INDEXED ? n_out * idx.slots : n_out;
    // Rows past the end still run - they read row 0 and drop the result -
    // because an early return would take their lanes out of the shuffles
    // the live rows in this SIMD group depend on.
    bool active = INDEXED ? jt < n_out * idx.slots : j < n_out;
    if (!active) {
        j = 0;
        slot = 0;
    }
    if (INDEXED) {
        w += ids[slot] * idx.stride;
        x += (ulong)slot * idx.x_stride;
        if (SWIGLU_X) {
            xu += (ulong)slot * idx.x_stride;
        }
    }
    uint blocks = n_in / 256;
    device const uchar* row = w + w_off + (ulong)j * blocks * 84;
    float total[MAXT] = {0};
    for (uint b = lane; b < blocks; b += LPR) {
        device const uchar* blk = row + b * 84;
        float d = half_at(blk + 80);
        float dmin = half_at(blk + 82);
        // The whole block loads as words, once: 4 uints of scales and 16 of
        // quants (Q2_K blocks start 4-aligned - 84 is a multiple of 4). The
        // previous form read the same quant byte FOUR times, once per 2-bit
        // shift, one byte at a time: ~260 dependent byte loads per block
        // against 20 independent word loads here. Decode is latency-bound on
        // exactly these loads, and this is where the difference to
        // llama.cpp's per-byte throughput lived.
        device const uint* sw = (device const uint*)blk;
        device const uint* qw = (device const uint*)(blk + 16);
        uint sc_w[4] = { sw[0], sw[1], sw[2], sw[3] };
        float acc_d[MAXT] = {0};
        float acc_m[MAXT] = {0};
        for (uint half_i = 0; half_i < 2; half_i++) {
            for (uint group = 0; group < 2; group++) {
                uint q0 = qw[half_i * 8 + group * 4 + 0];
                uint q1 = qw[half_i * 8 + group * 4 + 1];
                uint q2 = qw[half_i * 8 + group * 4 + 2];
                uint q3 = qw[half_i * 8 + group * 4 + 3];
                for (uint sh2 = 0; sh2 < 4; sh2++) {
                    uint shift = sh2 * 2;
                    uint is = half_i * 8 + sh2 * 2 + group;
                    uint sc = (sc_w[is / 4] >> ((is % 4) * 8)) & 0xFF;
                    float sc_lo = (float)(sc & 0xF);
                    float sc_hi = (float)(sc >> 4);
                    float4 qv0 = float4(as_type<uchar4>((q0 >> shift) & 0x03030303u));
                    float4 qv1 = float4(as_type<uchar4>((q1 >> shift) & 0x03030303u));
                    float4 qv2 = float4(as_type<uchar4>((q2 >> shift) & 0x03030303u));
                    float4 qv3 = float4(as_type<uchar4>((q3 >> shift) & 0x03030303u));
                    uint x0 = b * 256 + half_i * 128 + sh2 * 32 + group * 16;
                    for (uint i = 0; i < TILE; i++) {
                        device const float4* xi =
                            (device const float4*)(x + i * n_in + x0);
                        float4 x0v = xi[0];
                        float4 x1v = xi[1];
                        float4 x2v = xi[2];
                        float4 x3v = xi[3];
                        if (SWIGLU_X) {
                            device const float4* ui =
                                (device const float4*)(xu + i * n_in + x0);
                            x0v = sw4(x0v, ui[0]);
                            x1v = sw4(x1v, ui[1]);
                            x2v = sw4(x2v, ui[2]);
                            x3v = sw4(x3v, ui[3]);
                        }
                        float dotq = dot(qv0, x0v) + dot(qv1, x1v)
                                   + dot(qv2, x2v) + dot(qv3, x3v);
                        float4 xs = x0v + x1v + x2v + x3v;
                        acc_d[i] += sc_lo * dotq;
                        acc_m[i] += sc_hi * (xs.x + xs.y + xs.z + xs.w);
                    }
                }
            }
        }
        for (uint i = 0; i < TILE; i++) {
            total[i] += d * acc_d[i] - dmin * acc_m[i];
        }
    }
    for (uint i = 0; i < TILE; i++) {
        float s = lane_sum(total[i]);
        if (active && lane == 0) y[i * ycols + jt] = s;
    }
}

kernel void matvec_q2_k_ilv(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n_in [[buffer(3)]],
    constant uint& n_out [[buffer(4)]],
    constant ulong& w_off [[buffer(5)]],
    device const uint* ids [[buffer(6)]],
    constant IdxArgs& idx [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    uint jt = tid / LPR;
    uint lane = tid % LPR;
    uint slot = INDEXED ? jt / n_out : 0;
    uint j = INDEXED ? jt % n_out : jt;
    uint ycols = INDEXED ? n_out * idx.slots : n_out;
    // Rows past the end still run - they read row 0 and drop the result -
    // because an early return would take their lanes out of the shuffles
    // the live rows in this SIMD group depend on.
    bool active = INDEXED ? jt < n_out * idx.slots : j < n_out;
    if (!active) {
        j = 0;
        slot = 0;
    }
    if (INDEXED) {
        w += ids[slot] * idx.stride;
        x += (ulong)slot * idx.x_stride;
    }
    uint blocks = n_in / 256;
    device const uchar* row = w + w_off + (ulong)j * blocks * 84;
    float total[MAXT] = {0};
    // Two blocks per lane, loads issued together: at LPR halved the lane
    // owns blocks b and b + LPR, and interleaving their word loads doubles
    // the memory-level parallelism a single lane presents. (Halving LPR
    // WITHOUT this interleave was measured slower twice - the win, if any,
    // has to come from the pairing.)
    for (uint b = lane; b < blocks; b += 2 * LPR) {
        uint bB = b + LPR;
        bool have2 = bB < blocks;
        device const uchar* blk = row + b * 84;
        device const uchar* blkB = row + (have2 ? bB : b) * 84;
        float d = half_at(blk + 80);
        float dmin = half_at(blk + 82);
        float dB = have2 ? half_at(blkB + 80) : 0.0f;
        float dminB = have2 ? half_at(blkB + 82) : 0.0f;
        // The whole block loads as words, once: 4 uints of scales and 16 of
        // quants (Q2_K blocks start 4-aligned - 84 is a multiple of 4). The
        // previous form read the same quant byte FOUR times, once per 2-bit
        // shift, one byte at a time: ~260 dependent byte loads per block
        // against 20 independent word loads here. Decode is latency-bound on
        // exactly these loads, and this is where the difference to
        // llama.cpp's per-byte throughput lived.
        device const uint* sw = (device const uint*)blk;
        device const uint* qw = (device const uint*)(blk + 16);
        device const uint* swB = (device const uint*)blkB;
        device const uint* qwB = (device const uint*)(blkB + 16);
        uint sc_w[4] = { sw[0], sw[1], sw[2], sw[3] };
        uint sc_wB[4] = { swB[0], swB[1], swB[2], swB[3] };
        for (uint half_i = 0; half_i < 2; half_i++) {
            for (uint group = 0; group < 2; group++) {
                uint q0 = qw[half_i * 8 + group * 4 + 0];
                uint q1 = qw[half_i * 8 + group * 4 + 1];
                uint q2 = qw[half_i * 8 + group * 4 + 2];
                uint q3 = qw[half_i * 8 + group * 4 + 3];
                uint q0B = qwB[half_i * 8 + group * 4 + 0];
                uint q1B = qwB[half_i * 8 + group * 4 + 1];
                uint q2B = qwB[half_i * 8 + group * 4 + 2];
                uint q3B = qwB[half_i * 8 + group * 4 + 3];
                for (uint sh2 = 0; sh2 < 4; sh2++) {
                    uint shift = sh2 * 2;
                    uint is = half_i * 8 + sh2 * 2 + group;
                    uint sc = (sc_w[is / 4] >> ((is % 4) * 8)) & 0xFF;
                    uint scB = (sc_wB[is / 4] >> ((is % 4) * 8)) & 0xFF;
                    float dl = d * (float)(sc & 0xF);
                    float ml = dmin * (float)(sc >> 4);
                    float dlB = dB * (float)(scB & 0xF);
                    float mlB = dminB * (float)(scB >> 4);
                    float4 qv0 = float4(as_type<uchar4>((q0 >> shift) & 0x03030303u));
                    float4 qv1 = float4(as_type<uchar4>((q1 >> shift) & 0x03030303u));
                    float4 qv2 = float4(as_type<uchar4>((q2 >> shift) & 0x03030303u));
                    float4 qv3 = float4(as_type<uchar4>((q3 >> shift) & 0x03030303u));
                    float4 qv0B = float4(as_type<uchar4>((q0B >> shift) & 0x03030303u));
                    float4 qv1B = float4(as_type<uchar4>((q1B >> shift) & 0x03030303u));
                    float4 qv2B = float4(as_type<uchar4>((q2B >> shift) & 0x03030303u));
                    float4 qv3B = float4(as_type<uchar4>((q3B >> shift) & 0x03030303u));
                    uint x0 = b * 256 + half_i * 128 + sh2 * 32 + group * 16;
                    uint x0B = (b + LPR) * 256 + half_i * 128 + sh2 * 32 + group * 16;
                    for (uint i = 0; i < TILE; i++) {
                        device const float4* xi =
                            (device const float4*)(x + i * n_in + x0);
                        device const float4* xiB =
                            (device const float4*)(x + i * n_in + x0B);
                        float4 x0v = xi[0];
                        float4 x1v = xi[1];
                        float4 x2v = xi[2];
                        float4 x3v = xi[3];
                        float4 x0B_ = have2 ? xiB[0] : float4(0.0f);
                        float4 x1B_ = have2 ? xiB[1] : float4(0.0f);
                        float4 x2B_ = have2 ? xiB[2] : float4(0.0f);
                        float4 x3B_ = have2 ? xiB[3] : float4(0.0f);
                        float dotq = dot(qv0, x0v) + dot(qv1, x1v)
                                   + dot(qv2, x2v) + dot(qv3, x3v);
                        float dotqB = dot(qv0B, x0B_) + dot(qv1B, x1B_)
                                    + dot(qv2B, x2B_) + dot(qv3B, x3B_);
                        float4 xs = x0v + x1v + x2v + x3v;
                        float4 xsB = x0B_ + x1B_ + x2B_ + x3B_;
                        total[i] += dl * dotq - ml * (xs.x + xs.y + xs.z + xs.w);
                        total[i] += dlB * dotqB - mlB * (xsB.x + xsB.y + xsB.z + xsB.w);
                    }
                }
            }
        }
    }
    for (uint i = 0; i < TILE; i++) {
        float s = lane_sum(total[i]);
        if (active && lane == 0) y[i * ycols + jt] = s;
    }
}

// Port of llama.cpp's kernel_mul_mv_q2_K_f32 structure (MIT). The decisive
// differences to matvec_q2_k above: 32 lanes cooperate on the SAME four
// quant blocks (each lane owns a fixed 8-element slice of each 128-element
// half), the activations load into registers ONCE via float4 vector loads
// (yl) and are reused for NR0 consecutive output rows, and the 2-bit shift
// is never executed - the mask stays in place and the shift folds into the
// per-scale multipliers 1, 1/4, 1/16, 1/64 (with the odd bytes carrying an
// extra 1/256).
//
// Geometry contract with the host: NR0 = 32 / LPR rows per 32-lane SIMD
// group (default NR0=2 at LPR=16, sweepable ∈ {1,2,4}). Supports INDEXED,
// MV_ID_GRID (grid.z = slots), SWIGLU_X, WAIT_X, DUAL_GW, and ROWS.
kernel void matvec_q2_k_mv(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n_in [[buffer(3)]],
    constant uint& n_out [[buffer(4)]],
    constant ulong& w_off [[buffer(5)]],
    device const uint* ids [[buffer(6)]],
    constant IdxArgs& idx [[buffer(7)]],
    device const float* xu [[buffer(8)]],
    device atomic_uint* wait_flag [[buffer(9)]],
    constant uint& wait_epoch [[buffer(10)]],
    device const uchar* w2 [[buffer(11)]],
    constant ulong& w2_off [[buffer(12)]],
    device float* y2 [[buffer(13)]],
    uint3 tpg [[thread_position_in_grid]],
    uint3 ltid_v [[thread_position_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]])
{
    if (DENSE_ROWS) {
        x += (ulong)tpg.y * n_in;
        y += (ulong)tpg.y * n_out;
        if (SWIGLU_X) xu += (ulong)tpg.y * n_in;
    }
    if (WAIT_X) {
        if (ltid_v.x == 0) {
            while (atomic_load_explicit(wait_flag, memory_order_relaxed) < wait_epoch) {
            }
            DEVICE_FENCE();
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    // Rows per SIMD group rides on the LPR function constant (NR0 = 32/LPR)
    // so the host can sweep the occupancy-vs-reuse tradeoff: more rows reuse
    // the registered activations more but launch fewer SIMD groups.
    const uint NR0 = 32 / LPR;
    const bool id_grid = INDEXED && !ROWS && !DUAL_GW && MV_ID_GRID;
    uint tok = 0;
    uint slot = 0;
    uint j0 = 0;
    uint y_base = 0;
    uint nrows = 0;
    bool any;
    device const uchar* wm = w;
    ulong woff = w_off;
    device float* yout = y;
    if (id_grid) {
        slot = tpg.z;
        j0 = (tpg.x / 32) * NR0;
        any = slot < idx.slots && j0 < n_out;
        if (!any) {
            j0 = 0;
            slot = 0;
        }
        nrows = any ? min(NR0, n_out - j0) : 0u;
        y_base = slot * n_out + j0;
    } else {
        uint gate_rows = INDEXED ? n_out * idx.slots : n_out;
        uint ycols = DUAL_GW ? gate_rows * 2 : gate_rows;
        uint flat = (tpg.x / 32) * NR0;
        any = flat < (ROWS ? gate_rows * idx.n_rows : ycols);
        if (!any) flat = 0;
        tok = ROWS ? flat / gate_rows : 0;
        if (DUAL_GW && flat >= gate_rows) {
            flat -= gate_rows;
            wm = w2;
            woff = w2_off;
            yout = y2;
        }
        uint fr = ROWS ? flat - tok * gate_rows : flat;
        nrows = any ? min(NR0, gate_rows - fr) : 0u;
        slot = INDEXED ? fr / n_out : 0;
        j0 = INDEXED ? fr % n_out : fr;
        y_base = fr;
    }
    if (INDEXED) {
        wm += ids[(ROWS ? tok * idx.ids_stride : 0u) + slot] * idx.stride;
        x += (ulong)tok * idx.x_row_stride + (ulong)slot * idx.x_stride;
        if (SWIGLU_X) {
            xu += (ulong)tok * idx.x_row_stride + (ulong)slot * idx.x_stride;
        }
    }
    uint nb = n_in / 256;
    ulong nb01 = (ulong)nb * 84;
    device const uchar* row0 = wm + woff + (ulong)j0 * nb01;

    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const short ix = tiisg / 8; // block among the 4 in flight
    const short it = tiisg % 8; // slice within the block
    const short iq = it / 4;    // first or second 128-element half
    const short ir = it % 4;    // 8-element chunk within the half
    const short is = (8 * ir) / 16;

    device const float* y4 = x + ix * 256 + 128 * iq + 8 * ir;
    device const float* u4 = xu + ix * 256 + 128 * iq + 8 * ir;

    for (uint ib = ix; ib < nb; ib += 4) {
        // Vectorized float4 activation loads (replaces 32 scalar strided loads).
        float4 y0a = *(device const float4*)(y4 + 0);
        float4 y0b = *(device const float4*)(y4 + 4);
        float4 y1a = *(device const float4*)(y4 + 32);
        float4 y1b = *(device const float4*)(y4 + 36);
        float4 y2a = *(device const float4*)(y4 + 64);
        float4 y2b = *(device const float4*)(y4 + 68);
        float4 y3a = *(device const float4*)(y4 + 96);
        float4 y3b = *(device const float4*)(y4 + 100);
        if (SWIGLU_X) {
            y0a = sw4(y0a, *(device const float4*)(u4 + 0));
            y0b = sw4(y0b, *(device const float4*)(u4 + 4));
            y1a = sw4(y1a, *(device const float4*)(u4 + 32));
            y1b = sw4(y1b, *(device const float4*)(u4 + 36));
            y2a = sw4(y2a, *(device const float4*)(u4 + 64));
            y2b = sw4(y2b, *(device const float4*)(u4 + 68));
            y3a = sw4(y3a, *(device const float4*)(u4 + 96));
            y3b = sw4(y3b, *(device const float4*)(u4 + 100));
        }
        float4 s0 = y0a + y0b;
        float4 s1 = y1a + y1b;
        float4 s2 = y2a + y2b;
        float4 s3 = y3a + y3b;
        float4 sumy = {
            s0.x + s0.y + s0.z + s0.w,
            s1.x + s1.y + s1.z + s1.w,
            s2.x + s2.y + s2.z + s2.w,
            s3.x + s3.y + s3.z + s3.w,
        };
        device const uchar* blk = row0 + ib * 84;
        device const uchar* sc = blk + 8 * iq + is;
        device const uint* qs = (device const uint*)(blk + 16) + 8 * iq + 2 * ir;
        device const uchar* dh = blk + 80;

        #pragma clang loop unroll(full)
        for (uint row = 0; row < NR0; row++) {
            const uint2 qw = *(device const packed_uint2*)qs;
            float4 qv0a = unpack_u8x4(qw.x & 0x03030303u, 0.h);
            float4 qv0b = unpack_u8x4(qw.y & 0x03030303u, 0.h);
            float4 qv1a = unpack_u8x4(qw.x & 0x0c0c0c0cu, 0.h);
            float4 qv1b = unpack_u8x4(qw.y & 0x0c0c0c0cu, 0.h);
            float4 qv2a = unpack_u8x4(qw.x & 0x30303030u, 0.h);
            float4 qv2b = unpack_u8x4(qw.y & 0x30303030u, 0.h);
            float4 qv3a = unpack_u8x4(qw.x & 0xc0c0c0c0u, 0.h);
            float4 qv3b = unpack_u8x4(qw.y & 0xc0c0c0c0u, 0.h);
            float dot0 = dot(y0a, qv0a) + dot(y0b, qv0b);
            float dot1 = dot(y1a, qv1a) + dot(y1b, qv1b);
            float dot2 = dot(y2a, qv2a) + dot(y2b, qv2b);
            float dot3 = dot(y3a, qv3a) + dot(y3b, qv3b);

            half2 dm = *(device const half2*)dh;
            float dall = (float)dm.x;
            float dmin = (float)dm.y * (1.0f / 16.0f);
            sumf[row] +=
                dall * (dot0 * (sc[0] & 0xF) * (1.0f / 1.0f) +
                        dot1 * (sc[2] & 0xF) * (1.0f / 4.0f) +
                        dot2 * (sc[4] & 0xF) * (1.0f / 16.0f) +
                        dot3 * (sc[6] & 0xF) * (1.0f / 64.0f)) -
                dmin * (sumy[0] * (sc[0] & 0xF0) + sumy[1] * (sc[2] & 0xF0) +
                        sumy[2] * (sc[4] & 0xF0) + sumy[3] * (sc[6] & 0xF0));

            ulong step = (row + 1 < nrows) ? nb01 : 0;
            qs = (device const uint*)((device const uchar*)qs + step);
            sc += step;
            dh += step;
        }
        y4 += 4 * 256;
        u4 += 4 * 256;
    }

    for (uint row = 0; row < NR0; row++) {
        float s = simd_sum(sumf[row]);
        if (tiisg == 0 && row < nrows) {
            yout[(ROWS ? tok * idx.y_row_stride : 0u) + y_base + row] = s;
        }
    }
}

kernel void matvec_q3_k(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n_in [[buffer(3)]],
    constant uint& n_out [[buffer(4)]],
    constant ulong& w_off [[buffer(5)]],
    device const uint* ids [[buffer(6)]],
    constant IdxArgs& idx [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    uint jt = tid / LPR;
    uint lane = tid % LPR;
    uint slot = INDEXED ? jt / n_out : 0;
    uint j = INDEXED ? jt % n_out : jt;
    uint ycols = INDEXED ? n_out * idx.slots : n_out;
    bool active = INDEXED ? jt < n_out * idx.slots : j < n_out;
    if (!active) {
        j = 0;
        slot = 0;
    }
    if (INDEXED) {
        w += ids[slot] * idx.stride;
        x += (ulong)slot * idx.x_stride;
    }
    uint blocks = n_in / 256;
    device const uchar* row = w + w_off + (ulong)j * blocks * 110;
    float total[MAXT] = {0};
    for (uint b = lane; b < blocks; b += LPR) {
        device const uchar* blk = row + b * 110;
        device const uchar* packed = blk + 96;
        float d_all = half_at(blk + 108);
        // A 110-byte block is only 2-aligned, so quants and the high-bit
        // mask load as ushorts and pair up into words in registers. Like the
        // q2_k rewrite: the bytes load ONCE per block and all four 2-bit
        // planes extract from registers, where the old form re-read every
        // byte per plane.
        device const ushort* hm16 = (device const ushort*)blk;
        device const ushort* qs16 = (device const ushort*)(blk + 32);
        float blk_sum[MAXT] = {0};
        for (uint half_i = 0; half_i < 2; half_i++) {
            for (uint group = 0; group < 2; group++) {
                uint qword[4];
                uint hword[4];
                for (uint k = 0; k < 4; k++) {
                    uint qbase = half_i * 16 + group * 8 + k * 2;
                    qword[k] = (uint)qs16[qbase] | ((uint)qs16[qbase + 1] << 16);
                    uint hbase = group * 8 + k * 2;
                    hword[k] = (uint)hm16[hbase] | ((uint)hm16[hbase + 1] << 16);
                }
                for (uint si = 0; si < 4; si++) {
                    uint is = half_i * 8 + si * 2 + group;
                    uint lo = (is < 8) ? (packed[is] & 0xF) : (packed[is - 8] >> 4);
                    uint hi = (packed[8 + (is % 4)] >> (2 * (is / 4))) & 3;
                    float sc = (float)((int)(lo | (hi << 4)) - 32);
                    uint mrep = 0x01010101u * (uint)(1 << (half_i * 4 + si));
                    uint x0 = b * 256 + half_i * 128 + si * 32 + group * 16;
                    for (uint i = 0; i < TILE; i++) {
                        device const float4* xi =
                            (device const float4*)(x + i * n_in + x0);
                        float dotq = 0.0f;
                        for (uint k = 0; k < 4; k++) {
                            // The absent high bit acts as -4 on the 2-bit quant.
                            int4 qi = int4(as_type<uchar4>(
                                    (qword[k] >> (2 * si)) & 0x03030303u))
                                - select(int4(4), int4(0),
                                    as_type<uchar4>(hword[k] & mrep) != uchar4(0));
                            dotq += dot(float4(qi), xi[k]);
                        }
                        blk_sum[i] += sc * dotq;
                    }
                }
            }
        }
        for (uint i = 0; i < TILE; i++) {
            total[i] += d_all * blk_sum[i];
        }
    }
    for (uint i = 0; i < TILE; i++) {
        float s = lane_sum(total[i]);
        if (active && lane == 0) y[i * ycols + jt] = s;
    }
}

// A lane reads four stripes of eight activations, one per scale.
// Gate and up matrices use the plain input. Down can fold in SwiGLU.
inline void load_stripes(device const float* x, device const float* xu,
                         uint x0, bool fold, thread float4 (&act)[4][2]) {
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 2; ++j) {
            const uint p = x0 + i * 32 + j * 4;
            const float4 v = *(device const float4*)(x + p);
            act[i][j] = fold ? sw4(v, *(device const float4*)(xu + p)) : v;
        }
    }
}

// Each 16-lane half of a SIMD group computes a pair of output rows.
// Two blocks per iteration cover a six-block (1536-value) expert row
// without idle lanes on the last iteration. Indexed slots use whole pairs.
kernel void matvec_q3_k_mv(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n_in [[buffer(3)]],
    constant uint& n_out [[buffer(4)]],
    constant ulong& w_off [[buffer(5)]],
    device const uint* ids [[buffer(6)]],
    constant IdxArgs& idx [[buffer(7)]],
    device const float* xu [[buffer(8)]],
    device const uchar* w2 [[buffer(11)]],
    constant ulong& w2_off [[buffer(12)]],
    device float* y2 [[buffer(13)]],
    uint3 tpg [[thread_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]])
{
    if (DENSE_ROWS) {
        x += (ulong)tpg.y * n_in;
        y += (ulong)tpg.y * n_out;
        if (SWIGLU_X) xu += (ulong)tpg.y * n_in;
    }
    const uint NR0 = 2;
    const ushort lane = tiisg % 16;
    const bool id_grid = INDEXED && !ROWS && !DUAL_GW && MV_ID_GRID;
    uint tok = 0;
    uint slot = 0;
    uint j0 = 0;
    uint y_base = 0;
    uint nrows = 0;
    bool any;
    device const uchar* wm = w;
    ulong woff = w_off;
    device float* yout = y;
    if (id_grid) {
        slot = tpg.z;
        j0 = (tpg.x / 16) * NR0;
        any = slot < idx.slots && j0 < n_out;
        if (!any) {
            j0 = 0;
            slot = 0;
        }
        nrows = any ? min(NR0, n_out - j0) : 0u;
        y_base = slot * n_out + j0;
    } else {
        uint gate_rows = INDEXED ? n_out * idx.slots : n_out;
        uint ycols = DUAL_GW ? gate_rows * 2 : gate_rows;
        uint flat = (tpg.x / 16) * NR0;
        any = flat < (ROWS ? gate_rows * idx.n_rows : ycols);
        if (!any) flat = 0;
        tok = ROWS ? flat / gate_rows : 0;
        if (DUAL_GW && flat >= gate_rows) {
            flat -= gate_rows;
            wm = w2;
            woff = w2_off;
            yout = y2;
        }
        uint fr = ROWS ? flat - tok * gate_rows : flat;
        nrows = any ? min(NR0, gate_rows - fr) : 0u;
        slot = INDEXED ? fr / n_out : 0;
        j0 = INDEXED ? fr % n_out : fr;
        y_base = fr;
    }
    if (INDEXED) {
        wm += ids[(ROWS ? tok * idx.ids_stride : 0u) + slot] * idx.stride;
        x += (ulong)tok * idx.x_row_stride + (ulong)slot * idx.x_stride;
        if (SWIGLU_X) {
            xu += (ulong)tok * idx.x_row_stride + (ulong)slot * idx.x_stride;
        }
    }
    uint nb = n_in / 256;
    ulong nb01 = (ulong)nb * 110;
    device const uchar* row0 = wm + woff + (ulong)j0 * nb01;

    // Eight consecutive bytes in qs encode four stripes of eight values.
    // The two 128-value halves share hmask, using four bits each.
    const uint half_idx = (lane / 4) & 1;
    const uint offset = (lane & 3) * 8;
    const uint group = offset / 16;
    float sums[2] = {};

    for (uint ib = lane / 8; ib < nb; ib += 2) {
        const uint x0 = ib * 256 + 128 * half_idx + offset;
        float4 act[4][2];
        load_stripes(x, xu, x0, SWIGLU_X, act);
        device const uchar* blk = row0 + ib * 110;
        #pragma clang loop unroll(full)
        for (uint row = 0; row < NR0; ++row) {
            // The 110-byte stride guarantees only two-byte alignment.
            const uint2 q = as_type<uint2>(ushort4(*(device const packed_ushort4*)(
                blk + 32 + 32 * half_idx + offset)));
            const uint2 h = as_type<uint2>(ushort4(*(device const packed_ushort4*)(
                blk + offset))) >> (4 * half_idx);
            device const uchar* sc = blk + 96;
            float4 dots = 0.0f;
            float4 scales;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                // Combine the bits within each byte before widening.
                // A cleared high bit encodes a negative value in [-4,-1].
                const uint2 low = (q >> (2 * i)) & 0x03030303u;
                const uint2 high = ((h >> i) & 0x01010101u) << 2;
                for (uint j = 0; j < 2; ++j) {
                    const float4 weights = unpack_u8x4(low[j] | high[j], 4.h);
                    dots[i] += dot(weights, act[i][j]);
                }
                const uint lo = (sc[group + 2 * i] >> (4 * half_idx)) & 15;
                const uint hi = (sc[8 + group + (2 * i) % 4] >> (4 * half_idx + 2 * (i / 2))) & 3;
                scales[i] = float(lo | (hi << 4)) - 32.0f;
            }
            sums[row] += half_at(blk + 108) * dot(dots, scales);
            if (row + 1 < nrows) blk += nb01;
        }
    }

    for (uint row = 0; row < NR0; ++row) {
        float s = sums[row];
        for (ushort delta = 8; delta > 0; delta >>= 1) {
            s += simd_shuffle_xor(s, delta);
        }
        if (lane == 0 && row < nrows) {
            yout[(ROWS ? tok * idx.y_row_stride : 0u) + y_base + row] = s;
        }
    }
}

// Each 16-bit word holds two low nibbles and two high nibbles.
// Keep even and odd columns separate through their four-element dots.
// High nibbles retain their factor of 16 until the scale is applied.
inline float4 projection_q4_dots(device const ushort* q, float4 lo0, float4 lo1,
                                 float4 hi0, float4 hi1) {
    const uint2 even = uint2(*(device const packed_uint2*)q);
    const uint2 odd = even >> 8;
    const uint magic = 0x64006400u;
    const float4 q0 = float4(as_type<half4>((even & 0x000f000fu) | magic) - 1024.h);
    const float4 q1 = float4(as_type<half4>((odd  & 0x000f000fu) | magic) - 1024.h);
    const float4 q2 = float4(as_type<half4>((even & 0x00f000f0u) | magic) - 1024.h);
    const float4 q3 = float4(as_type<half4>((odd  & 0x00f000f0u) | magic) - 1024.h);
    return float4(dot(float4(lo0.xz, lo1.xz), q0), dot(float4(lo0.yw, lo1.yw), q1),
                  dot(float4(hi0.xz, hi1.xz), q2), dot(float4(hi0.yw, hi1.yw), q3));
}

// Reassociation in attention or a routed expert can flip a near tie at
// the next router. Preserve both the per-lane and the SIMD reduction order.
// For dense gate/up, reuse the activation loads for two independent dots.
template<bool GateUp = false>
inline void dot_projection_q4_k(device const uchar* row0, uint nb, uint NR0, uint nrows,
                                device const float* x, device const float* xu, bool fold,
                                device float* out, ushort tiisg,
                                device const uchar* up = nullptr) {
    const ushort kmask1 = 0x3f3f;
    const ushort kmask2 = 0x0f0f;
    const ushort kmask3 = 0xc0c0;
    const ulong nb01 = (ulong)nb * 144;

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;

    float sumf[GateUp ? 8 : 4] = {};

    device const float* y4 = x + ix * 256 + 64 * iq + 8 * ir;
    device const float* u4 = xu + ix * 256 + 64 * iq + 8 * ir;

    for (uint ib = ix; ib < nb; ib += 4) {
        float4 yl0 = *(device const float4*)(y4 + 0);
        float4 yl1 = *(device const float4*)(y4 + 4);
        float4 yl2 = *(device const float4*)(y4 + 32);
        float4 yl3 = *(device const float4*)(y4 + 36);
        float4 yh0 = *(device const float4*)(y4 + 128);
        float4 yh1 = *(device const float4*)(y4 + 132);
        float4 yh2 = *(device const float4*)(y4 + 160);
        float4 yh3 = *(device const float4*)(y4 + 164);
        if (fold) {
            yl0 = sw4(yl0, *(device const float4*)(u4 + 0));
            yl1 = sw4(yl1, *(device const float4*)(u4 + 4));
            yl2 = sw4(yl2, *(device const float4*)(u4 + 32));
            yl3 = sw4(yl3, *(device const float4*)(u4 + 36));
            yh0 = sw4(yh0, *(device const float4*)(u4 + 128));
            yh1 = sw4(yh1, *(device const float4*)(u4 + 132));
            yh2 = sw4(yh2, *(device const float4*)(u4 + 160));
            yh3 = sw4(yh3, *(device const float4*)(u4 + 164));
        }
        float4 sumy = {
            yl0[0] + yl0[1] + yl0[2] + yl0[3] + yl1[0] + yl1[1] + yl1[2] + yl1[3],
            yl2[0] + yl2[1] + yl2[2] + yl2[3] + yl3[0] + yl3[1] + yl3[2] + yl3[3],
            yh0[0] + yh0[1] + yh0[2] + yh0[3] + yh1[0] + yh1[1] + yh1[2] + yh1[3],
            yh2[0] + yh2[1] + yh2[2] + yh2[3] + yh3[0] + yh3[1] + yh3[2] + yh3[3],
        };
        #pragma clang loop unroll(full)
        for (uint row = 0; row < (GateUp ? 2 : 1) * NR0; ++row) {
            const uint r = min(row % NR0, nrows - 1);
            device const uchar* origin = GateUp && row >= NR0 ? up : row0;
            device const uchar* blk = origin + ib * 144 + r * nb01;
            device const ushort* sc = (device const ushort*)(blk + 4) + iq;
            device const ushort* q1 = (device const ushort*)(blk + 16) + 16 * iq + 4 * ir;
            const ushort sc0 = sc[0], sc2 = sc[2], sc4 = sc[4];
            ushort sc16[4];
            sc16[0] = sc0 & kmask1;
            sc16[1] = sc2 & kmask1;
            sc16[2] = (sc4 & kmask2) | ((sc0 & kmask3) >> 2);
            sc16[3] = ((sc4 >> 4) & kmask2) | ((sc2 & kmask3) >> 2);

            thread const uchar* sc8 = (thread const uchar*)sc16;
            device const ushort* q2 = q1 + 32;
            const float4 acc1 = projection_q4_dots(q1, yl0, yl1, yl2, yl3);
            const float4 acc2 = projection_q4_dots(q2, yh0, yh1, yh2, yh3);
            const half2 dm = *(device const half2*)blk;
            sumf[row] +=
                (float)dm.x * ((acc1[0] + acc1[1]) * sc8[0] +
                               (acc1[2] + acc1[3]) * sc8[1] * (1.0f / 16.0f) +
                               (acc2[0] + acc2[1]) * sc8[4] +
                               (acc2[2] + acc2[3]) * sc8[5] * (1.0f / 16.0f)) -
                (float)dm.y * (sumy[0] * sc8[2] + sumy[1] * sc8[3] +
                               sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }
        y4 += 4 * 256;
        u4 += 4 * 256;
    }

    for (uint row = 0; row < NR0; row++) {
        float s = simd_sum(sumf[row]);
        if (GateUp) {
            const float u = simd_sum(sumf[row + NR0]);
            s = (s / (1.0f + exp(-s))) * u;
        }
        if (tiisg == 0 && row < nrows) {
            out[row] = s;
        }
    }
}

inline void dot_projection_q6_k(device const uchar* row0, uint nb, uint nrows,
                                device const float* x, device const float* xu, bool fold,
                                device float* out, ushort tiisg) {
    const ulong nb01 = (ulong)nb * 210;

    const short t = tiisg / 2;
    const short ix = tiisg % 2;
    const short ip = t / 8;
    const short il = t % 8;
    const short l0 = 4 * il;
    const short is = 8 * ip + l0 / 16;
    const short y_offset = 128 * ip + l0;
    const short q_offset_l = 64 * ip + l0;
    const short q_offset_h = 32 * ip + l0;

    float sumf[2] = {0.0f, 0.0f};

    for (uint ib = ix; ib < nb; ib += 2) {
        device const uchar* blk = row0 + ib * 210;
        device const uchar* q1 = blk + q_offset_l;
        device const uchar* q2 = q1 + 32;
        device const uchar* qh = blk + 128 + q_offset_h;
        device const char* sc = (device const char*)(blk + 192) + is;
        device const uchar* dh = blk + 208;

        device const float* yv = x + ib * 256 + y_offset;
        float4 yv0 = *(device const float4*)(yv + 0);
        float4 yv1 = *(device const float4*)(yv + 32);
        float4 yv2 = *(device const float4*)(yv + 64);
        float4 yv3 = *(device const float4*)(yv + 96);
        if (fold) {
            device const float* uv = xu + ib * 256 + y_offset;
            yv0 = sw4(yv0, *(device const float4*)(uv + 0));
            yv1 = sw4(yv1, *(device const float4*)(uv + 32));
            yv2 = sw4(yv2, *(device const float4*)(uv + 64));
            yv3 = sw4(yv3, *(device const float4*)(uv + 96));
        }

        #pragma clang loop unroll(full)
        for (uint row = 0; row < 2; ++row) {
            // A 210-byte block can start two bytes off a word boundary.
            // Rebuild four signed six-bit values at a time from both planes.
            const uint low0 = as_type<uint>(uchar4(*(device const packed_uchar4*)q1));
            const uint low1 = as_type<uint>(uchar4(*(device const packed_uchar4*)q2));
            const uint high = as_type<uint>(uchar4(*(device const packed_uchar4*)qh));
            float4 sums;
            const uint bits0 = (low0 & 0x0f0f0f0fu) | ((high & 0x03030303u) << 4);
            sums[0] = dot(unpack_u8x4(bits0, 32.h), yv0);
            const uint bits1 = (low1 & 0x0f0f0f0fu) | ((high & 0x0c0c0c0cu) << 2);
            sums[1] = dot(unpack_u8x4(bits1, 32.h), yv1);
            const uint bits2 = ((low0 >> 4) & 0x0f0f0f0fu) | (high & 0x30303030u);
            sums[2] = dot(unpack_u8x4(bits2, 32.h), yv2);
            const uint bits3 = ((low1 >> 4) & 0x0f0f0f0fu) | ((high & 0xc0c0c0c0u) >> 2);
            sums[3] = dot(unpack_u8x4(bits3, 32.h), yv3);
            sumf[row] += half_at(dh) *
                (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);

            ulong step = (row + 1 < nrows) ? nb01 : 0;
            q1 += step;
            q2 += step;
            qh += step;
            sc += step;
            dh += step;
        }
    }

    for (uint row = 0; row < 2; row++) {
        float s = simd_sum(sumf[row]);
        if (tiisg == 0 && row < nrows) {
            out[row] = s;
        }
    }
}

inline void dot_packed_q6_k(device const uchar* row0, uint nb, uint nrows,
                            device const float* x, device const float* xu, bool fold,
                            device float* out, ushort tiisg) {
    constexpr uint NR0 = 2;
    const ulong nb01 = (ulong)nb * 210;
    const uint half_idx = (tiisg / 4) & 1;
    const uint offset = (tiisg & 3) * 8;
    float sums[2] = {};
    for (uint ib = tiisg / 8; ib < nb; ib += 4) {
        float4 act[4][2];
        load_stripes(x, xu, ib * 256 + 128 * half_idx + offset, fold, act);
        device const uchar* blk = row0 + ib * 210;
        #pragma clang loop unroll(full)
        for (uint row = 0; row < NR0; ++row) {
            // Q6_K blocks are 210 bytes, so only assume two-byte alignment.
            device const uchar* ql = blk + 64 * half_idx + offset;
            const uint2 q1 = as_type<uint2>(ushort4(*(device const packed_ushort4*)ql));
            const uint2 q2 = as_type<uint2>(ushort4(*(device const packed_ushort4*)(ql + 32)));
            const uint2 qh = as_type<uint2>(ushort4(*(device const packed_ushort4*)(
                blk + 128 + 32 * half_idx + offset)));
            device const char* sc = (device const char*)(blk + 192 + 8 * half_idx + offset / 16);
            float4 dots = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                const uint2 low = ((i & 1 ? q2 : q1) >> (i >= 2 ? 4 : 0)) & 0x0f0f0f0fu;
                const uint2 high = ((qh >> (2 * i)) & 0x03030303u) << 4;
                for (uint j = 0; j < 2; ++j) {
                    dots[i] += dot(unpack_u8x4(low[j] | high[j], 32.h), act[i][j]);
                }
            }
            sums[row] += half_at(blk + 208) * dot(dots, float4(sc[0], sc[2], sc[4], sc[6]));
            if (row + 1 < nrows) blk += nb01;
        }
    }

    for (uint row = 0; row < NR0; ++row) {
        float s = simd_sum(sums[row]);
        if (tiisg == 0 && row < nrows) {
            out[row] = s;
        }
    }
}

// Q4_K and Q5_K share scales and minima. Q5_K inserts a 32-byte
// high-bit plane between the scales and the 128 packed nibble pairs.
template<bool Q5>
inline void dot_rows_q4_q5_k(device const uchar* row0, uint nb, uint NR0, uint nrows,
                             device const float* x, device const float* xu, bool fold,
                             device float* out, ushort tiisg) {
    constexpr uint block_bytes = Q5 ? 176 : 144;
    const ulong nb01 = (ulong)nb * block_bytes;
    // Each lane reads the same eight columns in both 128-value halves.
    // Within a half the low and high nibbles share a packed weight load.
    const uint pair = (tiisg / 4) & 1;
    const uint offset = (tiisg & 3) * 8;
    float sumf[4] = {};
    for (uint ib = tiisg / 8; ib < nb; ib += 4) {
        const uint x0 = ib * 256 + pair * 64 + offset;
        float4 act[2][2][2];
        float2 bias[2] = {};
        #pragma clang loop unroll(full)
        for (uint g = 0; g < 2; ++g) {
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 2; ++j) {
                    const uint p = x0 + g * 128 + i * 32 + j * 4;
                    const float4 v = *(device const float4*)(x + p);
                    const float4 a = fold ? sw4(v, *(device const float4*)(xu + p)) : v;
                    act[g][i][j] = a;
                    bias[g][i] += dot(a, float4(1.0f));
                }
            }
        }

        device const uchar* blk = row0 + ib * block_bytes;
        #pragma clang loop unroll(full)
        for (uint row = 0; row < NR0; ++row) {
            device const ushort* sc = (device const ushort*)(blk + 4) + pair;
            const ushort s = sc[0], m = sc[2], v = sc[4];
            const half2 dm = *(device const half2*)blk;
            float dots = 0.0f, mins = 0.0f;
            #pragma clang loop unroll(full)
            for (uint g = 0; g < 2; ++g) {
                const ushort scale = g == 0 ? s & 0x3f3f : (v & 0x0f0f) | ((s >> 2) & 0x3030);
                const ushort zero = g == 0 ? m & 0x3f3f : ((v >> 4) & 0x0f0f) | ((m >> 2) & 0x3030);
                const uint group = pair + g * 2;
                device const uint* q = (device const uint*)(blk + block_bytes - 128 + group * 32 + offset);
                float2 prod = 0.0f;
                for (uint j = 0; j < 2; ++j) {
                    uint low = q[j] & 0x0f0f0f0fu;
                    uint high = (q[j] >> 4) & 0x0f0f0f0fu;
                    if (Q5) {
                        device const uint* bits = (device const uint*)(blk + 16 + offset);
                        const uint h = bits[j] >> (2 * group);
                        low |= (h & 0x01010101u) << 4;
                        high |= (h & 0x02020202u) << 3;
                    }
                    prod.x += dot(unpack_u8x4(low, 0.h), act[g][0][j]);
                    prod.y += dot(unpack_u8x4(high, 0.h), act[g][1][j]);
                }
                dots += dot(prod, float2(as_type<uchar2>(scale)));
                mins += dot(bias[g], float2(as_type<uchar2>(zero)));
            }
            sumf[row] += float(dm.x) * dots - float(dm.y) * mins;
            if (row + 1 < nrows) blk += nb01;
        }
    }

    for (uint row = 0; row < NR0; row++) {
        float s = simd_sum(sumf[row]);
        if (tiisg == 0 && row < nrows) {
            out[row] = s;
        }
    }
}

// Plain projections preserve the reduction order used by attention.
// For Q4_K experts with Q4_K or Q6_K down weights, use that same order
// throughout the FFN to keep the next layer's router stable near ties.
template<ushort Bits, bool Ordered>
kernel void project_k(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n_in [[buffer(3)]],
    constant uint& n_out [[buffer(4)]],
    constant ulong& w_off [[buffer(5)]],
    device const uint* ids [[buffer(6)]],
    constant IdxArgs& idx [[buffer(7)]],
    device const float* xu [[buffer(8)]],
    device atomic_uint* wait_flag [[buffer(9)]],
    constant uint& wait_epoch [[buffer(10)]],
    device const uchar* w2 [[buffer(11)]],
    constant ulong& w2_off [[buffer(12)]],
    device float* y2 [[buffer(13)]],
    uint3 tpg [[thread_position_in_grid]],
    uint3 ltid_v [[thread_position_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]])
{
    if (DENSE_ROWS) {
        x += (ulong)tpg.y * n_in;
        y += (ulong)tpg.y * n_out;
        if (SWIGLU_X) xu += (ulong)tpg.y * n_in;
    }
    if (WAIT_X) {
        if (ltid_v.x == 0) {
            while (atomic_load_explicit(wait_flag, memory_order_relaxed) < wait_epoch) {
            }
            DEVICE_FENCE();
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    constexpr uint bytes = Bits == 4 ? 144 : 210;
    const uint rows = Bits == 4 ? 32 / LPR : 2;
    const uint first = (tpg.x / 32) * rows;
    uint token = 0, slot = 0, column = first;
    ulong offset = w_off;
    if (ROWS || (INDEXED && !DUAL_GW && MV_ID_GRID)) {
        // The same grid serves all prompt tokens and single-token decode.
        // No variable integer division is needed to find the expert slot.
        token = tpg.y;
        slot = tpg.z;
        if (slot >= idx.slots || (ROWS && token >= idx.n_rows)) return;
    } else if (INDEXED || DUAL_GW) {
        // A dual dispatch places the up matrix after all gate rows.
        const uint span = INDEXED ? n_out * idx.slots : n_out;
        if (DUAL_GW && column >= span) {
            column -= span;
            w = w2;
            offset = w2_off;
            y = y2;
        }
        if (column >= span) return;
        if (INDEXED) {
            slot = column / n_out;
            column %= n_out;
        }
    }
    if (column >= n_out) return;
    const uint count = min(rows, n_out - column);
    const uint nb = n_in / 256;
    device const uchar* row = w + offset + (ulong)column * nb * bytes;
    if (INDEXED) {
        row += ids[token * idx.ids_stride + slot] * idx.stride;
        const ulong input = (ulong)token * idx.x_row_stride + (ulong)slot * idx.x_stride;
        x += input;
        if (SWIGLU_X) xu += input;
        y += (ulong)token * idx.y_row_stride + slot * n_out;
    }
    if (Bits == 4) {
        if (Ordered || !INDEXED) {
            dot_projection_q4_k(row, nb, rows, count, x, xu, SWIGLU_X, y + column, tiisg);
        } else {
            dot_rows_q4_q5_k<false>(row, nb, rows, count, x, xu, SWIGLU_X, y + column, tiisg);
        }
    } else if (Ordered || !INDEXED) {
        dot_projection_q6_k(row, nb, count, x, xu, SWIGLU_X, y + column, tiisg);
    } else {
        dot_packed_q6_k(row, nb, count, x, xu, SWIGLU_X, y + column, tiisg);
    }
}

using project_k_t = decltype(project_k<4, false>);
template [[host_name("matvec_q4_k_mv")]] kernel project_k_t project_k<4, false>;
template [[host_name("matvec_q6_k_mv")]] kernel project_k_t project_k<6, false>;
template [[host_name("matvec_expert_q4_k_mv")]] kernel project_k_t project_k<4, true>;
template [[host_name("matvec_expert_q6_k_mv")]] kernel project_k_t project_k<6, true>;

// Dense feed-forward layers reuse the projection dots without indexing.
// The row guard is uniform across the SIMD group, including partial tiles.
kernel void matvec_gate_up_q4_k(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n_in [[buffer(3)]],
    constant uint& n_out [[buffer(4)]],
    constant ulong& w_off [[buffer(5)]],
    device const uchar* up [[buffer(7)]],
    constant ulong& u_off [[buffer(8)]],
    uint3 tpg [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint t = tpg.x;
    if (DENSE_ROWS) {
        x += (ulong)tpg.y * n_in;
        y += (ulong)tpg.y * n_out;
    }
    const uint rows = 32 / LPR;
    const uint first = (t / 32) * rows;
    if (first >= n_out) return;
    const uint nb = n_in / 256;
    const uint count = min(rows, n_out - first);
    device const uchar* row = w + w_off + (ulong)first * nb * 144;
    device const uchar* other = up + u_off + (ulong)first * nb * 144;
    dot_projection_q4_k<true>(row, nb, rows, count, x, x, false, y + first, lane, other);
}

kernel void matvec_ffn_q6_k(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n_in [[buffer(3)]],
    constant uint& n_out [[buffer(4)]],
    constant ulong& w_off [[buffer(5)]],
    device const float* xu [[buffer(8)]],
    uint3 tpg [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint t = tpg.x;
    if (DENSE_ROWS) {
        x += (ulong)tpg.y * n_in;
        y += (ulong)tpg.y * n_out;
        if (SWIGLU_X) xu += (ulong)tpg.y * n_in;
    }
    const uint rows = 2;
    const uint first = (t / 32) * rows;
    if (first >= n_out) return;
    const uint nb = n_in / 256;
    const uint count = min(rows, n_out - first);
    device const uchar* row = w + w_off + (ulong)first * nb * 210;
    dot_packed_q6_k(row, nb, count, x, xu, SWIGLU_X, y + first, lane);
}

// Q5_K projection, including the shared gate and up matrices in GLM.
kernel void matvec_q5_k_mv(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n_in [[buffer(3)]],
    constant uint& n_out [[buffer(4)]],
    constant ulong& w_off [[buffer(5)]],
    device const uint* ids [[buffer(6)]],
    constant IdxArgs& idx [[buffer(7)]],
    device const float* xu [[buffer(8)]],
    device const uchar* w2 [[buffer(11)]],
    constant ulong& w2_off [[buffer(12)]],
    device float* y2_out [[buffer(13)]],
    uint3 tpg [[thread_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]])
{
    if (DENSE_ROWS) {
        x += (ulong)tpg.y * n_in;
        y += (ulong)tpg.y * n_out;
        if (SWIGLU_X) xu += (ulong)tpg.y * n_in;
    }
    const uint NR0 = 32 / LPR;
    const bool id_grid = INDEXED && !ROWS && !DUAL_GW && MV_ID_GRID;
    uint tok = 0;
    uint slot = 0;
    uint j0 = 0;
    uint y_base = 0;
    uint nrows = 0;
    bool any;
    device const uchar* wm = w;
    ulong woff = w_off;
    device float* yout = y;
    if (id_grid) {
        slot = tpg.z;
        j0 = (tpg.x / 32) * NR0;
        any = slot < idx.slots && j0 < n_out;
        if (!any) {
            j0 = 0;
            slot = 0;
        }
        nrows = any ? min(NR0, n_out - j0) : 0u;
        y_base = slot * n_out + j0;
    } else {
        uint gate_rows = INDEXED ? n_out * idx.slots : n_out;
        uint ycols = DUAL_GW ? gate_rows * 2 : gate_rows;
        uint flat = (tpg.x / 32) * NR0;
        any = flat < (ROWS ? gate_rows * idx.n_rows : ycols);
        if (!any) flat = 0;
        tok = ROWS ? flat / gate_rows : 0;
        if (DUAL_GW && flat >= gate_rows) {
            flat -= gate_rows;
            wm = w2;
            woff = w2_off;
            yout = y2_out;
        }
        uint fr = ROWS ? flat - tok * gate_rows : flat;
        nrows = any ? min(NR0, gate_rows - fr) : 0u;
        slot = INDEXED ? fr / n_out : 0;
        j0 = INDEXED ? fr % n_out : fr;
        y_base = fr;
    }
    if (INDEXED) {
        wm += ids[(ROWS ? tok * idx.ids_stride : 0u) + slot] * idx.stride;
        x += (ulong)tok * idx.x_row_stride + (ulong)slot * idx.x_stride;
        if (SWIGLU_X) {
            xu += (ulong)tok * idx.x_row_stride + (ulong)slot * idx.x_stride;
        }
    }
    const uint nb = n_in / 256;
    device const uchar* row0 = wm + woff + (ulong)j0 * nb * 176;
    device float* out = yout + (ROWS ? tok * idx.y_row_stride : 0u) + y_base;
    dot_rows_q4_q5_k<true>(row0, nb, NR0, nrows, x, xu, SWIGLU_X, out, tiisg);
}

kernel void matvec_q5_k(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n_in [[buffer(3)]],
    constant uint& n_out [[buffer(4)]],
    constant ulong& w_off [[buffer(5)]],
    device const uint* ids [[buffer(6)]],
    constant IdxArgs& idx [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    uint jt = tid / LPR;
    uint lane = tid % LPR;
    uint ycols = INDEXED ? n_out * idx.slots : n_out;
    // ROWS: the grid covers every token row's slots; tok/jr split the work
    // item, per-row math below is untouched.
    uint tok = ROWS ? jt / ycols : 0;
    uint jr = ROWS ? jt - tok * ycols : jt;
    uint slot = INDEXED ? jr / n_out : 0;
    uint j = INDEXED ? jr % n_out : jr;
    // Rows past the end still run - they read row 0 and drop the result -
    // because an early return would take their lanes out of the shuffles
    // the live rows in this SIMD group depend on.
    bool active = INDEXED ? (ROWS ? jt < ycols * idx.n_rows : jr < ycols) : j < n_out;
    if (!active) {
        j = 0;
        tok = 0;
        slot = 0;
    }
    if (INDEXED) {
        w += ids[(ROWS ? tok * idx.ids_stride : 0u) + slot] * idx.stride;
        x += (ulong)tok * idx.x_row_stride + (ulong)slot * idx.x_stride;
    }
    uint blocks = n_in / 256;
    device const uchar* row = w + w_off + (ulong)j * blocks * 176;
    float total[MAXT] = {0};
    for (uint b = lane; b < blocks; b += LPR) {
        device const uchar* blk = row + b * 176;
        float d = half_at(blk);
        float dmin = half_at(blk + 2);
        device const uchar* packed = blk + 4;
        device const uchar* qh = blk + 16;
        device const uchar* qs = blk + 48;
        float acc_d[MAXT] = {0};
        float acc_m[MAXT] = {0};
        for (uint pair = 0; pair < 4; pair++) {
            device const uchar4* q4 = (device const uchar4*)(qs + pair * 32);
            device const uchar4* h4 = (device const uchar4*)qh;
            uchar bit1 = 1 << (pair * 2);
            uchar bit2 = 2 << (pair * 2);
            uint x_lo = b * 256 + pair * 64;
            float sc1, mn1, sc2, mn2;
            scale_min_k4(pair * 2, packed, sc1, mn1);
            scale_min_k4(pair * 2 + 1, packed, sc2, mn2);
            float dot_lo[MAXT] = {0};
            float dot_hi[MAXT] = {0};
            float sum_lo[MAXT] = {0};
            float sum_hi[MAXT] = {0};
            for (uint l4 = 0; l4 < 8; l4++) {
                uchar4 qq = q4[l4];
                uchar4 hh = h4[l4];
                float4 q_lo = float4(int4(qq & (uchar4)0x0F)
                    + select(int4(0), int4(16), (hh & (uchar4)bit1) != (uchar4)0));
                float4 q_hi = float4(int4(qq >> 4)
                    + select(int4(0), int4(16), (hh & (uchar4)bit2) != (uchar4)0));
                for (uint i = 0; i < TILE; i++) {
                    device const float4* xi =
                        (device const float4*)(x + i * n_in + x_lo);
                    float4 xl = xi[l4];
                    float4 xh = xi[8 + l4];
                    dot_lo[i] += dot(q_lo, xl);
                    dot_hi[i] += dot(q_hi, xh);
                    sum_lo[i] += xl.x + xl.y + xl.z + xl.w;
                    sum_hi[i] += xh.x + xh.y + xh.z + xh.w;
                }
            }
            for (uint i = 0; i < TILE; i++) {
                acc_d[i] += sc1 * dot_lo[i] + sc2 * dot_hi[i];
                acc_m[i] += mn1 * sum_lo[i] + mn2 * sum_hi[i];
            }
        }
        for (uint i = 0; i < TILE; i++) {
            total[i] += d * acc_d[i] - dmin * acc_m[i];
        }
    }
    for (uint i = 0; i < TILE; i++) {
        float s = lane_sum(total[i]);
        if (active && lane == 0) y[(ROWS ? tok * idx.y_row_stride : i * ycols) + (ROWS ? jr : jt)] = s;
    }
}

// ---- Whole-token decode support ----------------------------------------
//
// These four kernels close the gaps that used to force a CPU round trip
// between the attention half and the FFN half of every decode layer: the
// residual/norm seam, the (tiny, F32) router matmul, expert selection, and
// the weighted combine of expert outputs. Consecutive layers share the
// same device storage across command buffers without a CPU readback.

// Shared by residual, router and batch passes. The same vector reduction
// keeps near-tied expert picks stable across the prompt/decode boundary.
template<bool Embedding = false, bool PostResidual = false>
inline void norm_residual_row(threadgroup float* partial, device float* xr, device const float* dr,
                              device float* hr, device const float* w, uint n, float eps, bool use_delta,
                              uint tid, uint sg, uint lane, float input_scale = 1.f) {
    // Preserve the order of the vector RMS reduction for up to 1024
    // logical lanes while keeping the physical group at 256 threads.
    uint groups = 8;
    if ((n & 3u) == 0u) {
        uint n4 = n >> 2;
        device float4* xr4 = (device float4*)xr;
        device const float4* dr4 = (device const float4*)dr;
        groups = min((n4 + 31) / 32, 32u);
        for (uint base = tid; base < groups * 32; base += 256) {
            float acc = 0.0f;
            for (uint i = base; i < n4; i += 1024) {
                float4 v = xr4[i];
                if (Embedding) {
                    v *= input_scale;
                    xr4[i] = v;
                } else if (use_delta) {
                    v += dr4[i];
                    xr4[i] = v;
                }
                acc += dot(v, v);
            }
            const float sum = simd_sum(acc);
            if (lane == 0) partial[base / 32] = sum;
        }
    } else {
        float acc = 0.0f;
        for (uint i = tid; i < n; i += 256) {
            float v = xr[i];
            if (Embedding) {
                v *= input_scale;
                xr[i] = v;
            } else if (use_delta) {
                v += dr[i];
                xr[i] = v;
            }
            acc += v * v;
        }
        const float sum = simd_sum(acc);
        if (lane == 0) partial[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(lane < groups ? partial[lane] : 0.0f);
    float scale = rsqrt(total / (float)n + eps);
    if ((n & 3u) == 0u) {
        uint n4 = n >> 2;
        device const float4* xr4 = (device const float4*)xr;
        device const float4* w4 = (device const float4*)w;
        device float4* hr4 = (device float4*)hr;
        for (uint i = tid; i < n4; i += 256) {
            if (PostResidual) {
                hr4[i] = precise::fma(xr4[i] * scale, w4[i], ((device const float4*)dr)[i]);
            } else {
                hr4[i] = xr4[i] * scale * w4[i];
            }
        }
    } else {
        for (uint i = tid; i < n; i += 256) {
            hr[i] = PostResidual ? precise::fma(xr[i] * scale, w[i], dr[i]) : xr[i] * scale * w[i];
        }
    }
}

// Batch RMSNorm over m rows for the fused prefill: row r of x (optionally
// plus delta, folding the residual add into the same pass) normalises into
// row r of h. One threadgroup per row, same reduction as residual_norm.
kernel void norm_rows(
    device float* x [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device float* h [[buffer(2)]],
    device const float* w [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant uint& use_delta [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float partial[32];
    device float* xr = x + (ulong)row * n;
    device const float* dr = delta + (ulong)row * n;
    device float* hr = h + (ulong)row * n;
    norm_residual_row(partial, xr, dr, hr, w, n, eps, use_delta != 0, tid, sg, lane);
}

// The MoE combine for the fused prefill: token t's residual row gains the
// weighted sum of its expert down-rows. One threadgroup per token; the hit
// list is CSR-shaped (tok_off) so each row has exactly one writer.
// A gated shared expert occupies the final slot. Round its projection
// separately before adding it to the routed sum and then the residual.
// Fusing this product into the sum changes expert choices downstream.
kernel void combine_rows(
    device float* x [[buffer(0)]],
    device const float* flat [[buffer(1)]],
    device const uint* tok_off [[buffer(2)]],
    device const uint* hit_row [[buffer(3)]],
    device const float* hit_w [[buffer(4)]],
    constant uint& hidden [[buffer(5)]],
    device const float* shared_gate [[buffer(9)]],
    constant uint& gated [[buffer(10)]],
    uint token [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint h0 = tok_off[token];
    const uint h1 = tok_off[token + 1] - gated;
    const float sw = gated ? 1.f / (1.f + exp(-shared_gate[token])) : 1.f;
    device float* xr = x + (ulong)token * hidden;
    if ((hidden & 3u) == 0u) {
        uint h4 = hidden >> 2;
        device float4* xr4 = (device float4*)xr;
        device const float4* flat4 = (device const float4*)flat;
        for (uint i = tid; i < h4; i += 256) {
            float4 acc = float4(0.f);
            for (uint h = h0; h < h1; h++) {
                acc += hit_w[h] * flat4[(ulong)hit_row[h] * h4 + i];
            }
            if (gated) acc += precise::fma(float4(sw), flat4[(ulong)hit_row[h1] * h4 + i], float4(0.f));
            acc += xr4[i];
            xr4[i] = acc;
        }
    } else {
        for (uint i = tid; i < hidden; i += 256) {
            float acc = 0.f;
            for (uint h = h0; h < h1; h++) {
                acc += hit_w[h] * flat[(ulong)hit_row[h] * hidden + i];
            }
            if (gated) acc += precise::fma(float(sw), flat[(ulong)hit_row[h1] * hidden + i], float(0.f));
            acc += xr[i];
            xr[i] = acc;
        }
    }
}

// combine_rows with the next layer's RMSNorm folded in: token t's residual
// row gains the weighted expert down-rows, then h gets rmsnorm(x) * w in the
// same dispatch. Removes one norm_rows dispatch and one barrier per fused
// prefill layer. One threadgroup per token; like norm_rows, the norm pass
// re-reads the updated row from device memory (hidden up to 16k does not
// fit threadgroup SRAM), so the two passes are separated by a device-scope
// threadgroup barrier.
kernel void combine_rows_resnorm(
    device float* x [[buffer(0)]],
    device const float* flat [[buffer(1)]],
    device const uint* tok_off [[buffer(2)]],
    device const uint* hit_row [[buffer(3)]],
    device const float* hit_w [[buffer(4)]],
    constant uint& hidden [[buffer(5)]],
    device float* h [[buffer(6)]],
    device const float* w [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    device const float* shared_gate [[buffer(9)]],
    constant uint& gated [[buffer(10)]],
    uint token [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h0 = tok_off[token];
    const uint h1 = tok_off[token + 1] - gated;
    const float sw = gated ? 1.f / (1.f + exp(-shared_gate[token])) : 1.f;
    device float* xr = x + (ulong)token * hidden;
    threadgroup float partial[32];
    // Preserve the order of the vector RMS reduction for up to 1024
    // logical lanes while keeping the physical group at 256 threads.
    uint groups = 8;
    if ((hidden & 3u) == 0u) {
        uint h4 = hidden >> 2;
        device float4* xr4 = (device float4*)xr;
        device const float4* flat4 = (device const float4*)flat;
        groups = min((h4 + 31) / 32, 32u);
        for (uint base = tid; base < groups * 32; base += 256) {
            float acc = 0.0f;
            for (uint i = base; i < h4; i += 1024) {
                float4 v = float4(0.f);
                for (uint k = h0; k < h1; k++) {
                    v += hit_w[k] * flat4[(ulong)hit_row[k] * h4 + i];
                }
                if (gated) {
                    v += precise::fma(float4(sw), flat4[(ulong)hit_row[h1] * h4 + i], float4(0.f));
                }
                v += xr4[i];
                xr4[i] = v;
                acc += dot(v, v);
            }
            const float sum = simd_sum(acc);
            if (lane == 0) partial[base / 32] = sum;
        }
    } else {
        float acc = 0.0f;
        for (uint i = tid; i < hidden; i += 256) {
            float v = 0.f;
            for (uint k = h0; k < h1; k++) {
                v += hit_w[k] * flat[(ulong)hit_row[k] * hidden + i];
            }
            if (gated) v += precise::fma(float(sw), flat[(ulong)hit_row[h1] * hidden + i], float(0.f));
            v += xr[i];
            xr[i] = v;
            acc += v * v;
        }
        const float sum = simd_sum(acc);
        if (lane == 0) partial[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(lane < groups ? partial[lane] : 0.0f);
    float scale = rsqrt(total / (float)hidden + eps);
    // Make the pass-1 device writes of every thread visible before pass 2
    // re-reads the row.
    threadgroup_barrier(mem_flags::mem_device);
    device float* hr = h + (ulong)token * hidden;
    if ((hidden & 3u) == 0u) {
        uint h4 = hidden >> 2;
        device const float4* xr4 = (device const float4*)xr;
        device const float4* w4 = (device const float4*)w;
        device float4* hr4 = (device float4*)hr;
        for (uint i = tid; i < h4; i += 256) {
            hr4[i] = xr4[i] * scale * w4[i];
        }
    } else {
        for (uint i = tid; i < hidden; i += 256) {
            hr[i] = xr[i] * scale * w[i];
        }
    }
}

// residual_norm plus the epoch publish for the spin-flag scheme.
kernel void residual_norm_sig(
    device float* x [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device float* h [[buffer(2)]],
    device const float* w [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    device atomic_uint* flag [[buffer(6)]],
    constant uint& epoch [[buffer(7)]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float partial[32];
    norm_residual_row(partial, x, delta, h, w, n, eps, true, tid, sg, lane);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        DEVICE_FENCE();
        atomic_store_explicit(flag, epoch, memory_order_relaxed);
    }
}

kernel void residual_norm(
    device float* x [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device float* h [[buffer(2)]],
    device const float* w [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float partial[32];
    norm_residual_row(partial, x, delta, h, w, n, eps, true, tid, sg, lane);
}

// Gemma scales the raw embedding before adding any residual. No
// branch from the previous token contributes to this normalization.
kernel void embedding_norm(
    device float* x [[buffer(0)]],
    constant float& input_scale [[buffer(1)]],
    device float* h [[buffer(2)]],
    device const float* w [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float partial[32];
    norm_residual_row<true>(partial, x, x, h, w, n, eps, false, tid, sg, lane, input_scale);
}

// Gemma decode needs two RMS reductions at each residual boundary. Use
// the same logical lane order as norm_residual_row for both reductions.
inline float sandwich_scale(thread const float4* values, threadgroup float* partial,
                            uint n, float eps, uint sg, uint lane) {
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < 4; ++r) {
        const float total = simd_sum(dot(values[r], values[r]));
        if (lane == 0) partial[sg + r * 8] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ss = simd_sum(lane < (n + 127) / 128 ? partial[lane] : 0.f);
    return rsqrt(ss / float(n) + eps);
}

kernel void sandwich_norm(
    device float* x [[buffer(0)]],
    device float* delta [[buffer(1)]],
    device float* h [[buffer(2)]],
    device const float* w [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    device const float* post [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    x += (ulong)row * n;
    delta += (ulong)row * n;
    h += (ulong)row * n;
    threadgroup float ps[32], rs[32];
    if (n > 4096 || n % 4 != 0) {
        norm_residual_row<false, true>(ps, delta, x, x, post, n, eps, false, tid, sg, lane);
        threadgroup_barrier(mem_flags::mem_device);
        norm_residual_row(rs, x, x, h, w, n, eps, false, tid, sg, lane);
        return;
    }
    // Four vectors per lane cover up to 4096 features. Separate scratch
    // arrays let the second reduction start as each SIMD group finishes.
    const uint count = n / 4;
    float4 values[4];
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < 4; ++r) {
        const uint i = tid + r * 256;
        values[r] = i < count ? ((device const float4*)delta)[i] : float4(0.f);
    }
    const float scale = sandwich_scale(values, ps, n, eps, sg, lane);
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < 4; ++r) {
        const uint i = tid + r * 256;
        if (i < count) {
            // The post-norm weight and residual form one multiply-add.
            values[r] = precise::fma(values[r] * scale, ((device const float4*)post)[i],
                                      ((device const float4*)x)[i]);
            ((device float4*)x)[i] = values[r];
        }
    }
    const float next = sandwich_scale(values, rs, n, eps, sg, lane);
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < 4; ++r) {
        const uint i = tid + r * 256;
        if (i < count) ((device float4*)h)[i] = values[r] * next * ((device const float4*)w)[i];
    }
}

// Plain f32 matvec for the router: LPR lanes per output row, float4 strides.
// The router can switch its last expert on a single ulp. Keep four
// independent sums of 16 adjacent features per lane, then combine
// their SIMD totals. Used for a single row with a multiple of 16 inputs.
inline float router_dot(device const float4* row, device const float4* input, uint n_in, uint lane) {
    float partials[4];
    #pragma clang loop unroll(full)
    for (ushort part = 0; part < 4; ++part) {
        float total = 0.f;
        for (uint p = 128 * part + 4 * lane; p < n_in / 4; p += 512) {
            float stripe = 0.f;
            for (ushort i = 0; i < 4; ++i) stripe += dot(row[p + i], input[p + i]);
            total += stripe;
        }
        partials[part] = simd_sum(total);
    }
    return simd_sum(lane < 4 ? partials[lane & 3] : 0.f);
}

template<bool Router>
kernel void project_f32(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n_in [[buffer(3)]],
    constant uint& n_out [[buffer(4)]],
    constant ulong& w_off [[buffer(5)]],
    device atomic_uint* wait_flag [[buffer(9)]],
    constant uint& wait_epoch [[buffer(10)]],
    uint tid [[thread_position_in_grid]],
    uint ltid [[thread_position_in_threadgroup]])
{
    if (WAIT_X) {
        if (ltid == 0) {
            while (atomic_load_explicit(wait_flag, memory_order_relaxed) < wait_epoch) {
            }
            DEVICE_FENCE();
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    uint j = tid / LPR;
    uint lane = tid % LPR;
    bool active = j < n_out;
    if (!active) j = 0;
    device const float4* row =
        (device const float4*)(w + w_off + (ulong)j * n_in * 4);
    if (Router && LPR == 32 && n_in % 16 == 0) {
        const float value = router_dot(row, (device const float4*)x, n_in, lane);
        if (active && lane == 0) y[j] = value;
        return;
    }
    // The small F32 gates alongside short quantized projections can
    // span 16 tokens. Quantized matvecs remain capped at MAXT.
    float total[16] = {0};
    for (uint b = lane; b < n_in / 4; b += LPR) {
        for (uint i = 0; i < TILE; i++) {
            total[i] += dot(row[b], ((device const float4*)(x + i * n_in))[b]);
        }
    }
    for (uint i = 0; i < TILE; i++) {
        float s = lane_sum(total[i]);
        if (active && lane == 0) y[i * n_out + j] = s;
    }
}

using project_f32_t = decltype(project_f32<false>);
template [[host_name("matvec_f32")]] kernel project_f32_t project_f32<false>;
template [[host_name("matvec_router_f32")]] kernel project_f32_t project_f32<true>;

// Top-k of n expert logits plus renormalised softmax weights, one SIMD
// group. Repeated masked argmax: k iterations of a simd max+owner pick.
// The weights renormalise over the selected k, which equals the CPU path's
// softmax-then-renormalise exactly (the common partition function cancels).
// Router matvec + softmax + top-k in ONE kernel: the barrier-and-tiny-
// dispatch pattern between them was measured at ~8 ms/token across the
// whole decode chain, and this removes one drain per layer. One 256-thread
// threadgroup: thread e computes expert e's logit (an f32 dot over hidden),
// then the first simdgroup runs the same top-k as softmax_topk over
// threadgroup memory.
// GPU-side MoE routing for the fused prefill: top-k selection, per-expert
// counting, prefix sums and the CSR scatter, replacing the per-layer CPU
// readback. Semantics mirror route_gated (bias shifts ONLY the selection,
// optional winner renormalisation, stable low-index ties) for both gating
// rules: sigmoid scores (GLM) or softmax over all experts (Qwen3). The
// softmax case selects by the raw logit (softmax is monotonic per row, and
// the host only routes softmax here when no selection bias is present) and
// weights the picks by exp(l - max) renormalised over them, which equals
// the CPU softmax-then-renormalise exactly (the partition function cancels).
struct MmGroup {
    uint expert;
    uint row0;
    uint rows;
};

// One SIMD group selects a token's experts. The caller guarantees n <= 256,
// k <= 32. Bias participates only in selection. The selected weights use the
// original probabilities. Reducing both sums by expert lane keeps the same
// floating-point order in prefill, verification and single-token decode.
template<typename Logits, typename Bias>
inline uint select_experts(Logits logits, Bias bias, device uint* ids, device float* weights,
                           uint n, uint k, bool sigmoid, bool has_bias, bool norm,
                           float scale, uint lane) {
    float scores[8];
    float local_max = -INFINITY;
    for (uint j = 0; j < 8; ++j) {
        const uint e = lane + 32 * j;
        scores[j] = e < n ? logits[e] : -INFINITY;
        local_max = max(local_max, scores[j]);
    }
    const float peak = simd_max(local_max);
    float sum = 0.f;
    if (!sigmoid) {
        for (uint j = 0; j < 8; ++j) {
            scores[j] = exp(scores[j] - peak);
            sum += scores[j];
        }
    }
    const float inv = sigmoid ? 1.f : 1.f / simd_sum(sum);
    float prob[8];
    for (uint j = 0; j < 8; ++j) {
        const uint e = lane + 32 * j;
        prob[j] = sigmoid ? 1.f / (1.f + exp(-scores[j])) : scores[j] * inv;
        // Reserve -infinity for padding and already selected experts.
        scores[j] = e < n ? max(prob[j] + (has_bias ? bias[e] : 0.f), -FLT_MAX) : -INFINITY;
    }
    uint expert = 0;
    float score = 0.f;
    float selected = 0.f;
    for (uint rank = 0; rank < k; ++rank) {
        float best = scores[0];
        uint index = 0;
        for (uint j = 1; j < 8; ++j) {
            if (scores[j] > best) {
                best = scores[j];
                index = j;
            }
        }
        // Stable ties keep the smallest expert index across all lanes.
        const float mx = simd_max(best);
        const uint winner = simd_min(best == mx ? lane + 32 * index : 0xFFFFFFFFu);
        const uint owner = winner & 31;
        const float w = simd_shuffle(prob[index], ushort(owner));
        if (lane == owner) selected += w;
        if (lane == rank) {
            expert = winner;
            score = w;
        }
        for (uint j = 0; j < 8; ++j) {
            if (winner == lane + 32 * j) scores[j] = -INFINITY;
        }
    }
    const float total = simd_sum(selected);
    if (lane < k) {
        ids[lane] = expert;
        const float w = norm ? (total > 0.f ? score / total : 1.f / k) : score;
        weights[lane] = w * scale;
    }
    return expert;
}

struct RouteParams {
    uint m;
    uint n_expert;
    uint n_used;
    uint norm;
    uint has_bias;
    uint sigmoid;
    uint shared;
    float scale;
    uint total_rows;
    uint tile_bound;
    uint tile_w;
};

kernel void route_pick(
    device const float* logits [[buffer(0)]],
    constant float* bias [[buffer(1)]],
    device atomic_uint* counts [[buffer(2)]],
    device uint* picks [[buffer(3)]],
    device float* pickw [[buffer(4)]],
    constant RouteParams& p [[buffer(5)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (p.n_expert <= 256) {
        // Same weights as the fused path. This variant also builds counts
        // for the independent scan and scatter dispatches.
        const uint token = tgp * 8 + tid / 32;
        if (token >= p.m) return;
        const uint lane = tid % 32;
        const uint off = token * p.n_used;
        const uint expert = select_experts(logits + (ulong)token * p.n_expert, bias,
                                           picks + off, pickw + off, p.n_expert, p.n_used,
                                           p.sigmoid, p.has_bias, p.norm, p.scale, lane);
        if (lane < p.n_used) atomic_fetch_add_explicit(&counts[expert], 1, memory_order_relaxed);
        return;
    }
    // Larger expert tables use the scalar path, one token per thread.
    uint token = tgp * 256 + tid;
    if (token >= p.m) {
        return;
    }
    device const float* row = logits + (ulong)token * p.n_expert;
    float bs[8];
    uint be[8];
    for (uint i = 0; i < 8; i++) {
        bs[i] = -INFINITY;
        be[i] = 0xFFFFFFFF;
    }
    float full_mx = -INFINITY;
    float full_denom = 1.0f;
    if (!p.sigmoid && (!p.norm || p.has_bias)) {
        for (uint e = 0; e < p.n_expert; e++) {
            full_mx = max(full_mx, row[e]);
        }
        float sum_exp = 0.0f;
        for (uint e = 0; e < p.n_expert; e++) {
            sum_exp += exp(row[e] - full_mx);
        }
        full_denom = sum_exp > 0.0f ? sum_exp : 1.0f;
    }
    for (uint e = 0; e < p.n_expert; e++) {
        // Sigmoid gating scores each expert independently; softmax selects
        // by the raw logit when unbiased, or by softmax probability + bias
        // when selection bias is present.
        float s = p.sigmoid
            ? 1.0f / (1.0f + exp(-row[e]))
            : (p.has_bias ? exp(row[e] - full_mx) / full_denom : row[e]);
        float sel = p.has_bias ? s + bias[e] : s;
        if (sel < bs[7] || (sel == bs[7] && e >= be[7])) {
            continue;
        }
        uint j = 7;
        while (j > 0 && (sel > bs[j - 1] || (sel == bs[j - 1] && e < be[j - 1]))) {
            bs[j] = bs[j - 1];
            be[j] = be[j - 1];
            j--;
        }
        bs[j] = sel;
        be[j] = e;
    }
    float tot = 0.0f;
    float sc[8];
    float mx = -INFINITY;
    if (!p.sigmoid && p.norm) {
        for (uint i = 0; i < p.n_used; i++) {
            mx = max(mx, row[be[i]]);
        }
    }
    for (uint i = 0; i < p.n_used; i++) {
        sc[i] = p.sigmoid
            ? 1.0f / (1.0f + exp(-row[be[i]]))
            : (p.norm ? exp(row[be[i]] - mx) : exp(row[be[i]] - full_mx) / full_denom);
        tot += sc[i];
    }
    for (uint i = 0; i < p.n_used; i++) {
        float w = p.norm ? (tot > 0.0f ? sc[i] / tot : 1.0f / p.n_used) : sc[i];
        picks[token * p.n_used + i] = be[i];
        pickw[token * p.n_used + i] = w * p.scale;
        atomic_fetch_add_explicit(&counts[be[i]], 1, memory_order_relaxed);
    }
}

kernel void route_scan(
    device uint* counts [[buffer(0)]],
    device MmGroup* table [[buffer(1)]],
    device uint* counters [[buffer(2)]],
    constant uint& n_expert [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (tid == 0) {
        uint acc = 0;
        for (uint e = 0; e < n_expert; e++) {
            table[e].expert = e;
            table[e].row0 = acc;
            table[e].rows = counts[e];
            acc += counts[e];
            counts[e] = 0;
            counters[e] = 0;
        }
    }
}

kernel void route_scatter(
    device const uint* picks [[buffer(0)]],
    device const float* pickw [[buffer(1)]],
    device const MmGroup* table [[buffer(2)]],
    device atomic_uint* counters [[buffer(3)]],
    device uint* tok [[buffer(4)]],
    device uint* hit_row [[buffer(5)]],
    device float* hit_w [[buffer(6)]],
    device uint* tok_off [[buffer(7)]],
    constant RouteParams& p [[buffer(8)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint token = tgp * 256 + tid;
    if (token >= p.m) {
        return;
    }
    uint stride = p.n_used + p.shared;
    for (uint i = 0; i < p.n_used; i++) {
        uint e = picks[token * p.n_used + i];
        uint pos = atomic_fetch_add_explicit(&counters[e], 1, memory_order_relaxed);
        uint row = table[e].row0 + pos;
        tok[row] = token;
        hit_row[token * stride + i] = row;
        hit_w[token * stride + i] = pickw[token * p.n_used + i];
    }
    if (p.shared) {
        hit_row[token * stride + p.n_used] = p.total_rows + token;
        hit_w[token * stride + p.n_used] = 1.0f;
    }
    tok_off[token] = token * stride;
    if (token == 0) {
        tok_off[p.m] = p.m * stride;
    }
}

kernel void route_select(
    device const float* logits [[buffer(0)]],
    constant float* bias [[buffer(1)]],
    device uint* picks [[buffer(2)]],
    device float* pickw [[buffer(3)]],
    constant RouteParams& p [[buffer(9)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint token = tid / 32;
    if (token >= p.m) return;
    device const float* row = logits + (ulong)token * p.n_expert;
    const uint offset = token * p.n_used;
    select_experts(row, bias, picks + offset, pickw + offset, p.n_expert, p.n_used,
                   p.sigmoid, p.has_bias, p.norm, p.scale, lane);
}

// One group builds the count, prefix, scatter and tile tables in SRAM
// after the parallel selection. Dispatch with 256 threads.
kernel void route_fused(
    device const uint* picks [[buffer(2)]],
    device const float* pickw [[buffer(3)]],
    device MmGroup* table [[buffer(4)]],
    device uint* tok [[buffer(5)]],
    device uint* hit_row [[buffer(6)]],
    device float* hit_w [[buffer(7)]],
    device uint* tok_off [[buffer(8)]],
    constant RouteParams& p [[buffer(9)]],
    device MmGroup* tiles [[buffer(10)]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint tg_counts[256];
    threadgroup uint tg_row0[256];
    threadgroup atomic_uint tg_counters[256];
    threadgroup uint sg_sums[8];

    atomic_store_explicit(&tg_counts[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_counters[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint hit = tid; hit < p.total_rows; hit += 256) {
        atomic_fetch_add_explicit(&tg_counts[picks[hit]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cnt = tid < p.n_expert
        ? atomic_load_explicit(&tg_counts[tid], memory_order_relaxed)
        : 0u;
    uint sg_pref = simd_prefix_exclusive_sum(cnt);
    uint sg_tot = simd_sum(cnt);
    if (lane == 0) {
        sg_sums[sg] = sg_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = 0u;
    for (uint s = 0; s < sg; s++) {
        base += sg_sums[s];
    }
    uint row0 = base + sg_pref;
    if (tid < p.n_expert) {
        tg_row0[tid] = row0;
        table[tid].expert = tid;
        table[tid].row0 = row0;
        table[tid].rows = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint stride = p.n_used + p.shared;
    for (uint token = tid; token < p.m; token += 256) {
        for (uint i = 0; i < p.n_used; i++) {
            uint e = picks[token * p.n_used + i];
            uint pos = atomic_fetch_add_explicit(&tg_counters[e], 1u, memory_order_relaxed);
            uint row = tg_row0[e] + pos;
            tok[row] = token;
            hit_row[token * stride + i] = row;
            hit_w[token * stride + i] = pickw[token * p.n_used + i];
        }
        if (p.shared) {
            hit_row[token * stride + p.n_used] = p.total_rows + token;
            hit_w[token * stride + p.n_used] = 1.0f;
        }
        tok_off[token] = token * stride;
    }
    if (tid == 0) {
        tok_off[p.m] = p.m * stride;
    }

    // Tile descriptors for the tight mmid grid: one entry per non-empty
    // 32-row chunk, then rows=0 padding up to tile_bound so stale entries
    // from the previous layer can never resurrect work.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint my_cnt = cnt;
    const uint my_tiles = (my_cnt + p.tile_w - 1) / p.tile_w;
    const uint tp = simd_prefix_exclusive_sum(my_tiles);
    const uint tt = simd_sum(my_tiles);
    if (lane == 0) {
        sg_sums[sg] = tt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tbase = 0u;
    uint total_tiles = 0u;
    for (uint s = 0; s < 8; s++) {
        if (s < sg) {
            tbase += sg_sums[s];
        }
        total_tiles += sg_sums[s];
    }
    tbase += tp;
    if (tid < p.n_expert) {
        const uint r0 = tg_row0[tid];
        for (uint k = 0; k < my_tiles; k++) {
            tiles[tbase + k].expert = tid;
            tiles[tbase + k].row0 = r0 + p.tile_w * k;
            tiles[tbase + k].rows = min(my_cnt - p.tile_w * k, p.tile_w);
        }
    }
    for (uint i = total_tiles + tid; i < p.tile_bound; i += 256) {
        tiles[i].rows = 0u;
    }
}

kernel void router_topk(
    device const float* w [[buffer(0)]],
    device const float* h [[buffer(1)]],
    device uint* ids [[buffer(2)]],
    device float* wts [[buffer(3)]],
    constant uint& hidden [[buffer(4)]],
    constant uint& n [[buffer(5)]],
    constant uint& k [[buffer(6)]],
    constant ulong& w_off [[buffer(7)]],
    device const float* rbias [[buffer(8)]],
    constant uint& sigmoid [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float logits[256];
    device const float* wr = (device const float*)((device const uchar*)w + w_off);
    // 8 simdgroups x 32 lanes: each simdgroup owns experts sg, sg+8, ... and
    // its 32 lanes split the dot; n <= 256 by the host-side router check.
    for (uint e = sg; e < n; e += 8) {
        device const float* row = wr + (ulong)e * hidden;
        float acc = 0.0f;
        for (uint i = lane * 4; i + 3 < hidden; i += 128) {
            float4 a = *(device const float4*)(row + i);
            float4 b = *(device const float4*)(h + i);
            acc += dot(a, b);
        }
        float s = simd_sum(acc);
        if (lane == 0) {
            logits[e] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) {
        return;
    }
    select_experts(logits, rbias, ids, wts, n, k, sigmoid, has_bias, true, 1.f, lane);
}

// router_topk with renormalised and scaled weights: Nemotron-H's routed
// blocks multiply the normalised sigmoid weights by expert_weights_scale.
kernel void router_topk_scaled(
    device const float* w [[buffer(0)]],
    device const float* h [[buffer(1)]],
    device uint* ids [[buffer(2)]],
    device float* wts [[buffer(3)]],
    constant uint& hidden [[buffer(4)]],
    constant uint& n [[buffer(5)]],
    constant uint& k [[buffer(6)]],
    constant ulong& w_off [[buffer(7)]],
    device const float* rbias [[buffer(8)]],
    constant uint& sigmoid [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    constant uint& norm [[buffer(12)]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float logits[256];
    device const float* wr = (device const float*)((device const uchar*)w + w_off);
    for (uint e = sg; e < n; e += 8) {
        device const float* row = wr + (ulong)e * hidden;
        float acc = 0.0f;
        for (uint i = lane * 4; i + 3 < hidden; i += 128) {
            float4 a = *(device const float4*)(row + i);
            float4 b = *(device const float4*)(h + i);
            acc += dot(a, b);
        }
        float s = simd_sum(acc);
        if (lane == 0) {
            logits[e] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) {
        return;
    }
    select_experts(logits, rbias, ids, wts, n, k, sigmoid, has_bias, norm != 0, scale, lane);
}

// residual_norm + router matvec + gating top-k in ONE dispatch: both halves
// are single-threadgroup kernels and the router reads the h the norm just
// wrote, so the boundary between them was pure launch and drain latency.
// Stage 1 is the residual_norm body; stage 2 the router_topk body.
kernel void resnorm_router(
    device float* x [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device float* h [[buffer(2)]],
    device const float* normw [[buffer(3)]],
    constant uint& hidden [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    device const uchar* rw [[buffer(6)]],
    constant ulong& rw_off [[buffer(7)]],
    device uint* ids [[buffer(8)]],
    device float* wts [[buffer(9)]],
    constant uint& n [[buffer(10)]],
    constant uint& k [[buffer(11)]],
    device const float* rbias [[buffer(12)]],
    constant uint& sigmoid [[buffer(13)]],
    constant uint& has_bias [[buffer(14)]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[32];
    norm_residual_row(partial, x, delta, h, normw, hidden, eps, true, tid, sg, lane);
    // h is device memory written by this same threadgroup.
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup float logits[256];
    device const float* wr = (device const float*)(rw + rw_off);
    // 8 simdgroups x 32 lanes: each simdgroup owns experts sg, sg+8, ... and
    // its 32 lanes split the dot; n <= 256 by the host-side router check.
    for (uint e = sg; e < n; e += 8) {
        device const float* row = wr + (ulong)e * hidden;
        float acc = 0.0f;
        for (uint i = lane * 4; i + 3 < hidden; i += 128) {
            float4 a = *(device const float4*)(row + i);
            float4 b = *(device const float4*)(h + i);
            acc += dot(a, b);
        }
        float s = simd_sum(acc);
        if (lane == 0) {
            logits[e] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) {
        return;
    }
    select_experts(logits, rbias, ids, wts, n, k, sigmoid, has_bias, true, 1.f, lane);
}

// Threadgroup y owns one row. Short prompts divide each SIMD group
// between multiple expert logits. Verification retains the 32-lane dot.
kernel void resnorm_router_rows(
    device float* x [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device float* h [[buffer(2)]],
    device const float* normw [[buffer(3)]],
    constant uint& hidden [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    device const uchar* rw [[buffer(6)]],
    constant ulong& rw_off [[buffer(7)]],
    device uint* ids [[buffer(8)]],
    device float* wts [[buffer(9)]],
    constant uint& n [[buffer(10)]],
    constant uint& k [[buffer(11)]],
    device const float* rbias [[buffer(12)]],
    constant uint& sigmoid [[buffer(13)]],
    constant uint& has_bias [[buffer(14)]],
    constant uint& wstride [[buffer(15)]],
    constant uint& width [[buffer(16)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    x += (ulong)tgp.y * hidden;
    delta += (ulong)tgp.y * hidden;
    h += (ulong)tgp.y * hidden;
    ids += (ulong)tgp.y * wstride;
    wts += (ulong)tgp.y * wstride;
    threadgroup float partial[32];
    norm_residual_row(partial, x, delta, h, normw, hidden, eps, true, tid, sg, lane);
    // h is device memory written by this same threadgroup.
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup float logits[256];
    device const float* wr = (device const float*)(rw + rw_off);
    if (width == 128) {
        // The final layer needs just the last row. Use its single-token
        // reduction even when the earlier layers processed a matrix.
        for (uint expert = sg; expert < n; expert += 8) {
            device const float4* row = (device const float4*)(wr + (ulong)expert * hidden);
            const float value = router_dot(row, (device const float4*)h, hidden, lane);
            if (lane == 0) logits[expert] = value;
        }
    } else {
        const uint per_group = 32 / width;
        const uint column = lane % width;
        for (uint start = sg * per_group; start < n; start += 8 * per_group) {
            // Keep the entire SIMD group active for the last shuffle.
            const uint expert = start + lane / width;
            device const float4* row = (device const float4*)(wr + (ulong)min(expert, n - 1) * hidden);
            float acc = 0.f;
            for (uint i = column; i < hidden / 4; i += width) {
                acc += dot(row[i], ((device const float4*)h)[i]);
            }
            if (width == 32) {
                acc = simd_sum(acc);
            } else {
                if (width == 16) acc += simd_shuffle_down(acc, 8);
                acc += simd_shuffle_down(acc, 4);
                acc += simd_shuffle_down(acc, 2);
                acc += simd_shuffle_down(acc, 1);
            }
            if (column == 0 && expert < n) logits[expert] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) {
        return;
    }
    select_experts(logits, rbias, ids, wts, n, k, sigmoid, has_bias, true, 1.f, lane);
}

// A single SIMD group selects the experts for one projected prompt row.
kernel void select_router_rows(
    device const float* logits [[buffer(0)]],
    device uint* ids [[buffer(8)]],
    device float* wts [[buffer(9)]],
    constant uint& n [[buffer(10)]],
    constant uint& k [[buffer(11)]],
    device const float* rbias [[buffer(12)]],
    constant uint& sigmoid [[buffer(13)]],
    constant uint& has_bias [[buffer(14)]],
    constant uint& wstride [[buffer(15)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint token = tgp.y;
    select_experts(logits + token * n, rbias, ids + token * wstride, wts + token * wstride,
                   n, k, sigmoid, has_bias, true, 1.f, lane);
}


// moe_combine over m token rows in ONE dispatch: threadgroup y owns the row,
// the per-row math is moe_combine's verbatim (experts in slot order, the
// shared expert LAST). The expert down block is per-row [slots][n] and wts
// per-row [wstride]; the shared expert rides in its own contiguous regions
// (TILE matvecs wrote all rows in one pass): sgate [m] raw logits,
// sdown [m][n] outputs. sig_last: 0 = no shared, 1 = sigmoid(sgate),
// 2 = weight 1.0 (shared expert without a gate).
kernel void moe_combine_rows(
    device const float* down [[buffer(0)]],
    device const float* wts [[buffer(1)]],
    device float* delta [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& slots [[buffer(4)]],
    constant uint& sig_last [[buffer(5)]],
    constant uint& wstride [[buffer(6)]],
    device const float* sgate [[buffer(7)]],
    device const float* sdown [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint i = tgp.x * 256 + tid;
    if (i >= n) return;
    const uint row = tgp.y;
    device const float* wr = wts + (ulong)row * wstride;
    // The per-row down blocks are wstride slots wide (the shared expert's
    // slot stays unused - it lives in the sdown region), of which the first
    // `slots` hold the routed experts.
    device const float* dr = down + (ulong)row * wstride * n;
    float acc = 0.0f;
    for (uint s = 0; s < slots; s++) {
        acc += wr[s] * dr[s * n + i];
    }
    if (sig_last == 1) {
        const float g = sgate[row];
        acc += (1.0f / (1.0f + exp(-g))) * sdown[(ulong)row * n + i];
    } else if (sig_last == 2) {
        acc += sdown[(ulong)row * n + i];
    }
    delta[(ulong)row * n + i] = acc;
}

// ---- The FFN megakernel -------------------------------------------------
//
// The whole routed-FFN half of a decode layer as ONE dispatch: resnorm ->
// router -> top-k -> gate/up -> swiglu -> down -> combine. Between stages a
// device atomic counter plus the PROVEN two-sided seq_cst fences replace
// the encoder barriers, cutting each ~7 us stage boundary to ~1-2 us. The
// stage-boundary latency was measured (barriers, spin-flags and a serial
// encoder all cost the same ~8 ms/token), so only this fusion reclaims it.
//
// Grid: args.n_tg threadgroups x 256 threads, persistent across stages;
// each stage self-partitions over global simdgroups or threads. Formats
// come in via function constants (dead branches eliminated): 0 = q2_k
// word-load core, 1 = q3_k llama-structure core.
constant uint GATE_FMT [[function_constant(10)]];
constant uint DOWN_FMT [[function_constant(11)]];
constant uint SH_GATE_FMT [[function_constant(12)]];
constant uint SH_DOWN_FMT [[function_constant(13)]];

// Format ids: 0 = q2_k, 1 = q3_k, 2 = q4_k, 3 = q5_0, 4 = q5_k, 5 = q8_0.

struct MegaArgs {
    uint hidden;
    uint ffn;
    uint n_expert;
    uint n_used;
    uint x_at;
    uint delta_at;
    uint h_at;
    uint logits_at;
    uint ids_at;
    uint wts_at;
    uint gate_at;
    uint up_at;
    uint downo_at;
    uint ctr_at;
    uint n_tg;
    uint ctr_base;
    float eps;
    ulong gate_off;
    ulong up_off;
    ulong down_off;
    ulong router_off;
    ulong gate_stride;
    ulong up_stride;
    ulong down_stride;
    // GLM: sigmoid gating with a selection bias (buffer 7), and an
    // always-on shared expert (buffers 8-10) riding slot n_used.
    uint sigmoid;
    // 0 = none, 1 = always-on weight 1, 2 = gated via buffer 11 (F32[hidden]
    // projection -> raw logit in wts[n_used], sigmoid applied at combine).
    uint has_shared;
    ulong sh_gate_off;
    ulong sh_up_off;
    ulong sh_down_off;
    ulong sh_gout_off;
};

// Cross-stage sync for the megakernel. Device atomic busy-wait across
// threadgroups soft-locks the Metal scheduler and can freeze the Mac; the
// spin path is deleted. Host hard-caps mega_tg to 1, so a local barrier is
// enough. Multi-TG MEGA needs a redesign (encoder barriers / no spin).
inline void mega_sync(device atomic_uint* ctr, uint target, uint ltid, uint n_tg) {
    (void)ctr;
    (void)target;
    (void)ltid;
    (void)n_tg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline float lane_sum_dyn(float v, uint lpr) {
    for (uint off = lpr / 2; off > 0; off >>= 1) {
        v += simd_shuffle_down(v, off);
    }
    return v;
}

// One lane's share of a q2_k row dot (word loads, the format's winning
// structure); the caller folds over its lpr lane group.
inline float q2k_row_partial(
    device const uchar* row, device const float* x, uint blocks, uint lane, uint lpr)
{
    float total = 0.0f;
    for (uint b = lane; b < blocks; b += lpr) {
        device const uchar* blk = row + b * 84;
        float d = half_at(blk + 80);
        float dmin = half_at(blk + 82);
        device const uint* sw = (device const uint*)blk;
        device const uint* qw = (device const uint*)(blk + 16);
        uint sc_w[4] = { sw[0], sw[1], sw[2], sw[3] };
        for (uint half_i = 0; half_i < 2; half_i++) {
            for (uint group = 0; group < 2; group++) {
                uint q0 = qw[half_i * 8 + group * 4 + 0];
                uint q1 = qw[half_i * 8 + group * 4 + 1];
                uint q2 = qw[half_i * 8 + group * 4 + 2];
                uint q3 = qw[half_i * 8 + group * 4 + 3];
                for (uint sh2 = 0; sh2 < 4; sh2++) {
                    uint shift = sh2 * 2;
                    uint is = half_i * 8 + sh2 * 2 + group;
                    uint sc = (sc_w[is / 4] >> ((is % 4) * 8)) & 0xFF;
                    float dl = d * (float)(sc & 0xF);
                    float ml = dmin * (float)(sc >> 4);
                    float4 qv0 = float4(as_type<uchar4>((q0 >> shift) & 0x03030303u));
                    float4 qv1 = float4(as_type<uchar4>((q1 >> shift) & 0x03030303u));
                    float4 qv2 = float4(as_type<uchar4>((q2 >> shift) & 0x03030303u));
                    float4 qv3 = float4(as_type<uchar4>((q3 >> shift) & 0x03030303u));
                    uint x0 = b * 256 + half_i * 128 + sh2 * 32 + group * 16;
                    device const float4* xi = (device const float4*)(x + x0);
                    float4 x0v = xi[0];
                    float4 x1v = xi[1];
                    float4 x2v = xi[2];
                    float4 x3v = xi[3];
                    float dotq = dot(qv0, x0v) + dot(qv1, x1v)
                               + dot(qv2, x2v) + dot(qv3, x3v);
                    float4 xs = x0v + x1v + x2v + x3v;
                    total += dl * dotq - ml * (xs.x + xs.y + xs.z + xs.w);
                }
            }
        }
    }
    return total;
}

// Two q3_k rows per full simdgroup (the llama-structure core); writes the
// finished sums for `nrows` rows via lane 0.
inline void q3k_two_rows(
    device const uchar* row0,
    device const float* x,
    uint nb,
    ulong nb01,
    uint nrows,
    ushort tiisg,
    device float* out,
    uint out_stride)
{
    const short t = tiisg / 4;
    const short ix = tiisg % 4;
    const short ip = t / 4;
    const short il = 2 * ((t % 4) / 2);
    const short ir = t % 2;
    const short l0 = 8 * ir;
    const ushort4 mm[4] = {{0x0001, 0x0100, 0x0002, 0x0200},
                           {0x0004, 0x0400, 0x0008, 0x0800},
                           {0x0010, 0x1000, 0x0020, 0x2000},
                           {0x0040, 0x4000, 0x0080, 0x8000}};
    const int4 qm[2] = {{0x0003, 0x0300, 0x000c, 0x0c00},
                        {0x0030, 0x3000, 0x00c0, 0xc000}};
    const ushort4 hm = mm[2 * ip + il / 2];
    const short shift = 2 * il;
    const float v1 = il == 0 ? 4.0f : 64.0f;
    const float v2 = 4.0f * v1;
    const ushort s_shift1 = 4 * ip;
    const ushort s_shift2 = s_shift1 + il;
    const short q_offset = 32 * ip + l0;
    const short y_offset = 128 * ip + 32 * il + l0;
    device const float* y1 = x + ix * 256 + y_offset;
    float yl[32];
    uint scales32, aux32;
    thread ushort* scales16 = (thread ushort*)&scales32;
    thread const char* scales = (thread const char*)&scales32;
    float sumf1[2] = {0.0f, 0.0f};
    float sumf2[2] = {0.0f, 0.0f};
    for (uint ib = ix; ib < nb; ib += 4) {
        #pragma clang loop unroll(full)
        for (short l = 0; l < 8; ++l) {
            yl[l + 0] = y1[l + 0];
            yl[l + 8] = y1[l + 16];
            yl[l + 16] = y1[l + 32];
            yl[l + 24] = y1[l + 48];
        }
        device const uchar* blk = row0 + ib * 110;
        device const ushort* q = (device const ushort*)(blk + 32 + q_offset);
        device const ushort* h = (device const ushort*)(blk + l0);
        device const ushort* a = (device const ushort*)(blk + 96);
        device const uchar* dh = blk + 108;
        #pragma clang loop unroll(full)
        for (uint row = 0; row < 2; ++row) {
            const float d_all = half_at(dh);
            scales16[0] = a[4];
            scales16[1] = a[5];
            aux32 = ((scales32 >> s_shift2) << 4) & 0x30303030;
            scales16[0] = a[il + 0];
            scales16[1] = a[il + 1];
            scales32 = ((scales32 >> s_shift1) & 0x0f0f0f0f) | aux32;
            float s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0;
            const ushort4 qv0 = *(device const packed_ushort4*)q;
            const ushort4 hv0 = *(device const packed_ushort4*)h;
            #pragma clang loop unroll(full)
            for (short l = 0; l < 8; l += 2) {
                const int qsv = qv0[l / 2];
                const ushort hsv = hv0[l / 2];
                s1 += yl[l + 0] * (qsv & qm[il / 2][0]);
                s2 += yl[l + 1] * (qsv & qm[il / 2][1]);
                s3 += ((hsv & hm[0]) ? 0.0f : yl[l + 0]) + ((hsv & hm[1]) ? 0.0f : yl[l + 1]);
                s4 += yl[l + 16] * (qsv & qm[il / 2][2]);
                s5 += yl[l + 17] * (qsv & qm[il / 2][3]);
                s6 += ((hsv & hm[2]) ? 0.0f : yl[l + 16]) + ((hsv & hm[3]) ? 0.0f : yl[l + 17]);
            }
            float d1 = d_all * (s1 + (1.0f / 256.0f) * s2 - s3 * v1);
            float d2 = d_all * (s4 + (1.0f / 256.0f) * s5 - s6 * v2);
            sumf1[row] += d1 * (scales[0] - 32);
            sumf2[row] += d2 * (scales[2] - 32);
            s1 = s2 = s3 = s4 = s5 = s6 = 0;
            const ushort4 qv1 = *(device const packed_ushort4*)(q + 8);
            const ushort4 hv1 = *(device const packed_ushort4*)(h + 8);
            #pragma clang loop unroll(full)
            for (short l = 0; l < 8; l += 2) {
                const int qsv = qv1[l / 2];
                const ushort hsv = hv1[l / 2];
                s1 += yl[l + 8] * (qsv & qm[il / 2][0]);
                s2 += yl[l + 9] * (qsv & qm[il / 2][1]);
                s3 += ((hsv & hm[0]) ? 0.0f : yl[l + 8]) + ((hsv & hm[1]) ? 0.0f : yl[l + 9]);
                s4 += yl[l + 24] * (qsv & qm[il / 2][2]);
                s5 += yl[l + 25] * (qsv & qm[il / 2][3]);
                s6 += ((hsv & hm[2]) ? 0.0f : yl[l + 24]) + ((hsv & hm[3]) ? 0.0f : yl[l + 25]);
            }
            d1 = d_all * (s1 + (1.0f / 256.0f) * s2 - s3 * v1);
            d2 = d_all * (s4 + (1.0f / 256.0f) * s5 - s6 * v2);
            sumf1[row] += d1 * (scales[1] - 32);
            sumf2[row] += d2 * (scales[3] - 32);
            ulong step = (row + 1 < nrows) ? nb01 : 0;
            q = (device const ushort*)((device const uchar*)q + step);
            h = (device const ushort*)((device const uchar*)h + step);
            a = (device const ushort*)((device const uchar*)a + step);
            dh += step;
        }
        y1 += 4 * 256;
    }
    for (uint row = 0; row < 2; row++) {
        float s = simd_sum((sumf1[row] + 0.25f * sumf2[row]) / (1 << shift));
        if (tiisg == 0 && row < nrows) {
            out[row * out_stride] = s;
        }
    }
}

// llama.cpp's get_scale_min_k4 for one 6-bit scale/min pair, i in 0..8.
inline uchar2 q4k_sc_min(uint i, device const uchar* q) {
    if (i < 4) {
        return uchar2{uchar(q[i] & 63), uchar(q[i + 4] & 63)};
    }
    return uchar2{uchar((q[i + 4] & 0xF) | ((q[i - 4] & 0xc0) >> 2)),
                  uchar((q[i + 4] >> 4) | ((q[i] & 0xc0) >> 2))};
}

// Q4_K: 144-byte blocks of 256; a lane takes whole 64-element pairs so the
// nibble unpack and the activation sum stay in the same registers.
inline float q4k_row_partial(
    device const uchar* row, device const float* x, uint nb, uint lane, uint lpr)
{
    float total = 0.0f;
    for (uint b = 0; b < nb; b++) {
        device const uchar* blk = row + b * 144;
        const float d = half_at(blk);
        const float dmin = half_at(blk + 2);
        device const uchar* packed = blk + 4;
        device const uchar* qs = blk + 16;
        device const float* xb = x + b * 256;
        for (uint pair = lane; pair < 4; pair += lpr) {
            uchar2 s1 = q4k_sc_min(pair * 2, packed);
            uchar2 s2 = q4k_sc_min(pair * 2 + 1, packed);
            device const uchar* q = qs + pair * 32;
            float dot_lo = 0.0f, sum_lo = 0.0f, dot_hi = 0.0f, sum_hi = 0.0f;
            for (uint l = 0; l < 32; l++) {
                float xl = xb[pair * 64 + l];
                float xh = xb[pair * 64 + 32 + l];
                dot_lo += float(q[l] & 0xF) * xl;
                sum_lo += xl;
                dot_hi += float(q[l] >> 4) * xh;
                sum_hi += xh;
            }
            total += d * s1.x * dot_lo - dmin * s1.y * sum_lo
                   + d * s2.x * dot_hi - dmin * s2.y * sum_hi;
        }
    }
    return total;
}

// Q5_0: 22-byte blocks of 32; a lane takes whole blocks.
inline float q50_row_partial(
    device const uchar* row, device const float* x, uint nb, uint lane, uint lpr)
{
    float total = 0.0f;
    for (uint b = lane; b < nb; b += lpr) {
        device const uchar* blk = row + b * 22;
        const float d = half_at(blk);
        const uint qh = as_type<uint>(uchar4(blk[2], blk[3], blk[4], blk[5]));
        device const uchar* qs = blk + 6;
        float s = 0.0f;
        for (uint jj = 0; jj < 32; jj++) {
            uint nib = jj < 16 ? (qs[jj] & 0xF) : (qs[jj - 16] >> 4);
            int q = (int)(nib | (((qh >> jj) & 1) << 4)) - 16;
            s += float(q) * x[b * 32 + jj];
        }
        total += d * s;
    }
    return total;
}

// Q5_K: like Q4_K with a fifth bit per value from qh.
inline float q5k_row_partial(
    device const uchar* row, device const float* x, uint nb, uint lane, uint lpr)
{
    float total = 0.0f;
    for (uint b = 0; b < nb; b++) {
        device const uchar* blk = row + b * 176;
        const float d = half_at(blk);
        const float dmin = half_at(blk + 2);
        device const uchar* packed = blk + 4;
        device const uchar* qh = blk + 16;
        device const uchar* qs = blk + 48;
        device const float* xb = x + b * 256;
        for (uint pair = lane; pair < 4; pair += lpr) {
            uchar2 s1 = q4k_sc_min(pair * 2, packed);
            uchar2 s2 = q4k_sc_min(pair * 2 + 1, packed);
            device const uchar* q = qs + pair * 32;
            const uchar bit1 = 1 << (pair * 2);
            const uchar bit2 = 1 << (pair * 2 + 1);
            float dot_lo = 0.0f, sum_lo = 0.0f, dot_hi = 0.0f, sum_hi = 0.0f;
            for (uint l = 0; l < 32; l++) {
                float xl = xb[pair * 64 + l];
                float xh = xb[pair * 64 + 32 + l];
                float lo = float((q[l] & 0xF) + ((qh[l] & bit1) != 0 ? 16 : 0));
                float hi = float((q[l] >> 4) + ((qh[l] & bit2) != 0 ? 16 : 0));
                dot_lo += lo * xl;
                sum_lo += xl;
                dot_hi += hi * xh;
                sum_hi += xh;
            }
            total += d * s1.x * dot_lo - dmin * s1.y * sum_lo
                   + d * s2.x * dot_hi - dmin * s2.y * sum_hi;
        }
    }
    return total;
}

// Q8_0: 34-byte blocks of 32; a lane takes whole blocks.
inline float q80_row_partial(
    device const uchar* row, device const float* x, uint nb, uint lane, uint lpr)
{
    float total = 0.0f;
    for (uint b = lane; b < nb; b += lpr) {
        device const uchar* blk = row + b * 34;
        const float d = half_at(blk);
        device const char* qs = (device const char*)(blk + 2);
        float s = 0.0f;
        for (uint jj = 0; jj < 32; jj++) {
            s += float(qs[jj]) * x[b * 32 + jj];
        }
        total += d * s;
    }
    return total;
}

// One expert matvec stage of the megakernel: rows of `slots` experts
// partitioned over the grid's simdgroups.
inline void mega_expert_stage(
    uint fmt,
    device const uchar* w,
    ulong w_off,
    ulong stride,
    device const float* xbase,
    ulong x_stride,
    device float* out,
    uint n_in,
    uint n_out,
    uint slots,
    device const uint* ids,
    uint sgid,
    uint total_sg,
    ushort tiisg)
{
    uint nb = n_in / 256;
    if (fmt >= 2) {
        // New formats: lpr lanes per row, whole-row work items of `tpr`
        // tasks (64-element pairs for the K formats, 32-value blocks else).
        uint row_bytes;
        uint tpr;
        switch (fmt) {
            case 2: row_bytes = nb * 144; tpr = nb * 4; break;
            case 3: row_bytes = (n_in / 32) * 22; tpr = n_in / 32; break;
            case 4: row_bytes = nb * 176; tpr = nb * 4; break;
            default: row_bytes = (n_in / 32) * 34; tpr = n_in / 32; break;
        }
        uint lpr = min(32u, max(1u, (uint)1 << (31 - clz(tpr))));
        uint rpg = 32 / lpr;
        uint lane = tiisg % lpr;
        uint sub = tiisg / lpr;
        uint tasks = (n_out * slots + rpg - 1) / rpg;
        for (uint task = sgid; task < tasks; task += total_sg) {
            uint jt = task * rpg + sub;
            bool active = jt < n_out * slots;
            uint slot = active ? jt / n_out : 0;
            uint j = active ? jt % n_out : 0;
            device const uchar* row =
                w + ids[slot] * stride + w_off + (ulong)j * row_bytes;
            device const float* x = xbase + (ulong)slot * x_stride;
            float total;
            switch (fmt) {
                case 2: total = q4k_row_partial(row, x, nb, lane, lpr); break;
                case 3: total = q50_row_partial(row, x, n_in / 32, lane, lpr); break;
                case 4: total = q5k_row_partial(row, x, nb, lane, lpr); break;
                default: total = q80_row_partial(row, x, n_in / 32, lane, lpr); break;
            }
            float s = lane_sum_dyn(total, lpr);
            if (active && lane == 0) {
                out[jt] = s;
            }
        }
        return;
    }
    if (fmt == 0) {
        // q2_k: lpr lanes per row; a simdgroup covers 32/lpr rows.
        uint lpr = min(32u, max(1u, (uint)1 << (31 - clz(nb))));
        uint rpg = 32 / lpr;
        uint lane = tiisg % lpr;
        uint sub = tiisg / lpr;
        uint tasks = (n_out * slots + rpg - 1) / rpg;
        for (uint task = sgid; task < tasks; task += total_sg) {
            uint jt = task * rpg + sub;
            bool active = jt < n_out * slots;
            uint slot = active ? jt / n_out : 0;
            uint j = active ? jt % n_out : 0;
            device const uchar* row =
                w + ids[slot] * stride + w_off + (ulong)j * nb * 84;
            device const float* x = xbase + (ulong)slot * x_stride;
            float total = q2k_row_partial(row, x, nb, lane, lpr);
            float s = lane_sum_dyn(total, lpr);
            if (active && lane == 0) {
                out[jt] = s;
            }
        }
    } else {
        // q3_k: 2 rows per simdgroup.
        ulong nb01 = (ulong)nb * 110;
        uint tasks = (n_out * slots + 1) / 2;
        for (uint task = sgid; task < tasks; task += total_sg) {
            uint jt = task * 2;
            uint slot = jt / n_out;
            uint j = jt % n_out;
            // Rows never straddle experts: n_out is even for every target.
            uint nrows = min(2u, n_out * slots - jt);
            device const uchar* row0 =
                w + ids[slot] * stride + w_off + (ulong)j * nb01;
            device const float* x = xbase + (ulong)slot * x_stride;
            q3k_two_rows(row0, x, nb, nb01, nrows, tiisg, out + jt, 1);
        }
    }
}

kernel void moe_ffn_mega(
    device float* y [[buffer(0)]],
    device const uchar* gate_w [[buffer(1)]],
    device const uchar* up_w [[buffer(2)]],
    device const uchar* down_w [[buffer(3)]],
    device const uchar* router_w [[buffer(4)]],
    device const float* norm_w [[buffer(5)]],
    constant MegaArgs& a [[buffer(6)]],
    device const float* rbias [[buffer(7)]],
    device const uchar* sh_gate_w [[buffer(8)]],
    device const uchar* sh_up_w [[buffer(9)]],
    device const uchar* sh_down_w [[buffer(10)]],
    device const float* sh_gout [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint ltid [[thread_position_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]])
{
    device atomic_uint* ctr = (device atomic_uint*)(y + a.ctr_at);
    // n_tg==0 would make total_sg==0 and turn every `task += total_sg` into
    // an infinite loop; clamp so a bad constant-buffer read cannot hang.
    uint n_tg = max(1u, a.n_tg);
    uint sgid = tgid * 8 + sg;
    uint total_sg = n_tg * 8;
    uint gthread = tgid * 256 + ltid;
    uint total_threads = n_tg * 256;
    uint base = a.ctr_base;

    // s0: x += delta; h = rmsnorm(x) * ffn_norm. TG0 alone; the norm is a
    // ~3 us serial step either way, and here the boundary costs ~1 us.
    if (tgid == 0) {
        threadgroup float partial[8];
        device float* x = y + a.x_at;
        device const float* delta = y + a.delta_at;
        device float* h = y + a.h_at;
        float acc = 0.0f;
        for (uint i = ltid; i < a.hidden; i += 256) {
            float v = x[i] + delta[i];
            x[i] = v;
            acc += v * v;
        }
        float s = simd_sum(acc);
        if (tiisg == 0) {
            partial[sg] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint i = 0; i < 8; i++) {
            tot += partial[i];
        }
        float scale = rsqrt(tot / (float)a.hidden + a.eps);
        for (uint i = ltid; i < a.hidden; i += 256) {
            h[i] = x[i] * scale * norm_w[i];
        }
    }
    mega_sync(ctr, base + 1 * n_tg, ltid, n_tg);

    // s1: router logits, one expert row per simdgroup.
    {
        device const float* h = y + a.h_at;
        device const float* wr = (device const float*)(router_w + a.router_off);
        for (uint e = sgid; e < a.n_expert; e += total_sg) {
            device const float* row = wr + (ulong)e * a.hidden;
            float acc = 0.0f;
            for (uint i = tiisg * 4; i + 3 < a.hidden; i += 128) {
                acc += dot(*(device const float4*)(row + i),
                           *(device const float4*)(h + i));
            }
            float s = simd_sum(acc);
            if (tiisg == 0) {
                y[a.logits_at + e] = s;
            }
        }
    }
    mega_sync(ctr, base + 2 * n_tg, ltid, n_tg);

    // s2: top-k over the logits; first simdgroup of TG0. Softmax gating for
    // Qwen-style models; GLM selects by sigmoid(l) + rbias and weights by
    // the unbiased sigmoid, llama.cpp's selection_probs semantics.
    if (tgid == 0 && sg == 0) {
        device const float* logits = y + a.logits_at;
        device uint* ids = (device uint*)(y + a.ids_at);
        device float* wts = y + a.wts_at;
        select_experts(logits, rbias, ids, wts, a.n_expert, a.n_used,
                       a.sigmoid, a.sigmoid, true, 1.f, tiisg);
        if (tiisg == 0 && a.has_shared != 0) ids[a.n_used] = 0;
        // Gated shared expert (GLM / qwen35moe): raw gate logit into
        // wts[n_used]; sigmoid applied at combine. One simdgroup owns the
        // hidden-wide dot.
        if (a.has_shared == 2 && tgid == 0 && sg == 0) {
            device const float* h = y + a.h_at;
            // sh_gout_off is a BYTE offset into the F32 projection buffer.
            device const float* proj =
                (device const float*)((device const uchar*)sh_gout + a.sh_gout_off);
            float acc = 0.0f;
            for (uint i = tiisg * 4; i + 3 < a.hidden; i += 128) {
                acc += dot(*(device const float4*)(proj + i),
                           *(device const float4*)(h + i));
            }
            float s = simd_sum(acc);
            if (tiisg == 0) {
                y[a.wts_at + a.n_used] = s;
            }
        }
    }
    mega_sync(ctr, base + 3 * n_tg, ltid, n_tg);

    // s3: gate and up projections for every hit expert (+ the shared one).
    {
        device const uint* ids = (device const uint*)(y + a.ids_at);
        device const float* h = y + a.h_at;
        mega_expert_stage(GATE_FMT, gate_w, a.gate_off, a.gate_stride, h, 0,
                          y + a.gate_at, a.hidden, a.ffn, a.n_used, ids,
                          sgid, total_sg, tiisg);
        mega_expert_stage(GATE_FMT, up_w, a.up_off, a.up_stride, h, 0,
                          y + a.up_at, a.hidden, a.ffn,
                          a.n_used, ids, sgid, total_sg, tiisg);
        if (a.has_shared != 0) {
            mega_expert_stage(SH_GATE_FMT, sh_gate_w, a.sh_gate_off, 0, h, 0,
                              y + a.gate_at + a.n_used * a.ffn, a.hidden, a.ffn,
                              1, ids + a.n_used, sgid, total_sg, tiisg);
            mega_expert_stage(SH_GATE_FMT, sh_up_w, a.sh_up_off, 0, h, 0,
                              y + a.up_at + a.n_used * a.ffn, a.hidden, a.ffn,
                              1, ids + a.n_used, sgid, total_sg, tiisg);
        }
    }
    mega_sync(ctr, base + 4 * n_tg, ltid, n_tg);

    // s4: swiglu in place over the gate half.
    {
        device float* g = y + a.gate_at;
        device const float* u = y + a.up_at;
        // has_shared is 0/1/2 (tri-state); only 0/1 contributes a slot.
        uint n = (a.n_used + (a.has_shared != 0)) * a.ffn;
        for (uint i = gthread; i < n; i += total_threads) {
            float gv = g[i];
            g[i] = u[i] * (gv / (1.0f + exp(-gv)));
        }
    }
    mega_sync(ctr, base + 5 * n_tg, ltid, n_tg);

    // s5: down projections, per-slot activations (+ the shared one).
    {
        device const uint* ids = (device const uint*)(y + a.ids_at);
        mega_expert_stage(DOWN_FMT, down_w, a.down_off, a.down_stride,
                          y + a.gate_at, a.ffn, y + a.downo_at, a.ffn,
                          a.hidden, a.n_used, ids, sgid, total_sg, tiisg);
        if (a.has_shared != 0) {
            mega_expert_stage(SH_DOWN_FMT, sh_down_w, a.sh_down_off, 0,
                              y + a.gate_at + a.n_used * a.ffn, 0,
                              y + a.downo_at + a.n_used * a.hidden, a.ffn,
                              a.hidden, 1, ids + a.n_used, sgid, total_sg, tiisg);
        }
    }
    mega_sync(ctr, base + 6 * n_tg, ltid, n_tg);

    // s6: weighted combine into delta; the shared slot joins with weight 1.
    {
        device const float* wts = y + a.wts_at;
        device const float* downo = y + a.downo_at;
        device float* delta = y + a.delta_at;
        for (uint i = gthread; i < a.hidden; i += total_threads) {
            float acc = 0.0f;
            for (uint s = 0; s < a.n_used; s++) {
                acc += wts[s] * downo[s * a.hidden + i];
            }
            if (a.has_shared == 1) {
                acc += downo[a.n_used * a.hidden + i];
            } else if (a.has_shared == 2) {
                float g = y[a.wts_at + a.n_used];
                float w = 1.0f / (1.0f + exp(-g));
                acc += w * downo[a.n_used * a.hidden + i];
            }
            delta[i] = acc;
        }
    }
}

kernel void softmax_topk(
    device const float* logits [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    device float* wts [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& k [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]])
{
    select_experts(logits, logits, ids, wts, n, k, false, false, true, 1.f, lane);
}

// Same top-k selection as softmax_topk, but sigmoid gating (GLM-4 MoE).
// Selection key: sigmoid(l_i) + rbias_i (llama.cpp `selection_probs`);
// weights: UNBIASED sigmoid(l_i) renormalized over the picked k.
kernel void sigmoid_topk(
    device const float* logits [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    device float* wts [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& k [[buffer(4)]],
    device const float* rbias [[buffer(5)]],
    constant uint& has_bias [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]])
{
    select_experts(logits, rbias, ids, wts, n, k, true, has_bias, true, 1.f, lane);
}

// delta[h] = sum over slots of wts[s] * down[s * n + h].
// sig_last: 0 = all slots use wts[s], 1 = last slot uses sigmoid(wts[slots - 1]),
// 2 = last slot uses weight 1.0 (unweighted shared expert).
kernel void moe_combine(
    device const float* down [[buffer(0)]],
    device const float* wts [[buffer(1)]],
    device float* delta [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& slots [[buffer(4)]],
    constant uint& sig_last [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float wl = 1.0f;
    if (sig_last == 1) {
        const float g = wts[slots - 1];
        wl = 1.0f / (1.0f + exp(-g));
    }
    float acc = 0.0f;
    for (uint s = 0; s < slots; s++) {
        const float w = (sig_last != 0 && s == slots - 1) ? wl : wts[s];
        acc += w * down[s * n + i];
    }
    delta[i] = acc;
}

// The FFN norm has already added the attention projection to x. As in
// moe_combine, start a fresh sum for the expert outputs.
kernel void combine_resnorm(
    device float* x [[buffer(0)]],
    device float* h [[buffer(2)]],
    device const float* w [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    device const float* down [[buffer(6)]],
    device const float* wts [[buffer(7)]],
    constant uint& slots [[buffer(8)]],
    constant uint& sig_last [[buffer(9)]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float partial[32];
    float wl = 1.0f;
    if (sig_last == 1) {
        const float g = wts[slots - 1];
        wl = 1.0f / (1.0f + exp(-g));
    }
    // Keep the same element ownership as norm_residual_row. Each lane
    // reads its own residual after adding the routed and shared experts.
    if ((n & 3u) == 0u) {
        device float4* x4 = (device float4*)x;
        device const float4* down4 = (device const float4*)down;
        for (uint i = tid; i < n / 4; i += 256) {
            float4 d = 0.0f;
            for (uint s = 0; s < slots; ++s) {
                const float weight = (sig_last && s == slots - 1) ? wl : wts[s];
                d += weight * down4[s * (n / 4) + i];
            }
            x4[i] += d;
        }
    } else {
        for (uint i = tid; i < n; i += 256) {
            float d = 0.0f;
            for (uint s = 0; s < slots; ++s) {
                const float weight = (sig_last && s == slots - 1) ? wl : wts[s];
                d += weight * down[s * n + i];
            }
            x[i] += d;
        }
    }
    norm_residual_row(partial, x, x, h, w, n, eps, false, tid, sg, lane);
}

// Mask only the current step's private logits, after the classifier and
// before the greedy reduction. Host validation guarantees disjoint writes.
kernel void exclude_logits(
    device float* logits [[buffer(0)]],
    constant uint* ids [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint lane [[thread_position_in_threadgroup]])
{
    for (uint i = lane; i < count; i += 32) logits[ids[i]] = -INFINITY;
}

// Greedy argmax over the vocab logits, two stages (no 64-bit device
// atomics on Metal): stage one reduces strided slices to one (value, index)
// pair per threadgroup, stage two folds the pairs. Every tie resolves to
// the HIGHER index (Rust max_by's last-wins). Replaces the full-vocab
// readback plus the CPU scan with a 4-byte one when the caller is greedy.
kernel void argmax_f32(
    device const float* x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    device float* parts [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint ltid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tgc [[threads_per_grid]])
{
    float best = -INFINITY;
    uint bidx = 0;
    for (uint i = tgid * 256 + ltid; i < n; i += tgc) {
        float v = x[i];
        if (v > best || (v == best && i > bidx)) {
            best = v;
            bidx = i;
        }
    }
    for (uint off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best, off);
        uint oi = simd_shuffle_down(bidx, off);
        if (ov > best || (ov == best && oi > bidx)) {
            best = ov;
            bidx = oi;
        }
    }
    threadgroup float svals[8];
    threadgroup uint sidxs[8];
    if (lane == 0) {
        svals[sg] = best;
        sidxs[sg] = bidx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ltid == 0) {
        for (uint i = 1; i < 8; i++) {
            if (svals[i] > best || (svals[i] == best && sidxs[i] > bidx)) {
                best = svals[i];
                bidx = sidxs[i];
            }
        }
        parts[tgid * 2] = best;
        parts[tgid * 2 + 1] = as_type<float>(bidx);
    }
}

// Stage two: one 32-lane SIMD group folds the per-threadgroup pairs into the winner.
kernel void argmax_final(
    device const float* parts [[buffer(0)]],
    constant uint& nparts [[buffer(1)]],
    device uint* out [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= 32) {
        return;
    }
    float best = -INFINITY;
    uint bidx = 0;
    for (uint i = lane; i < nparts; i += 32) {
        float v = parts[i * 2];
        uint idx = as_type<uint>(parts[i * 2 + 1]);
        if (v > best || (v == best && idx > bidx)) {
            best = v;
            bidx = idx;
        }
    }
    for (uint off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best, off);
        uint oi = simd_shuffle_down(bidx, off);
        if (ov > best || (ov == best && oi > bidx)) {
            best = ov;
            bidx = oi;
        }
    }
    if (lane == 0) {
        *out = bidx;
    }
}

// Dequantize one token_embd row into activations based on device-side token ID pointer.
kernel void embed_row_f32_dtoken(
    device const uchar* w [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& n_in [[buffer(2)]],
    constant ulong& w_base [[buffer(3)]],
    constant uint& row_bytes [[buffer(4)]],
    constant uint& fmt [[buffer(5)]],
    device const uint* d_token [[buffer(6)]],
    constant uint& tok_idx [[buffer(7)]],
    uint b [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]])
{
    ulong w_off = w_base + (ulong)d_token[tok_idx] * (ulong)row_bytes;
    device const uchar* row = w + w_off;
    if (fmt <= 2u) {
        device float* o256 = out + b * 256u;
        if (fmt == 0u) {
            device const uchar* blk = row + b * 144u;
            float d = half_at(blk);
            float dmin = half_at(blk + 2);
            device const uchar* packed = blk + 4;
            device const uchar* qs = blk + 16;
            for (uint pair = 0; pair < 4u; pair++) {
                float sc1, mn1, sc2, mn2;
                scale_min_k4(pair * 2, packed, sc1, mn1);
                scale_min_k4(pair * 2 + 1, packed, sc2, mn2);
                uchar qq = qs[pair * 32u + lane];
                o256[pair * 64u + lane] = d * sc1 * (float)(qq & 0xf) - dmin * mn1;
                o256[pair * 64u + 32u + lane] = d * sc2 * (float)(qq >> 4) - dmin * mn2;
            }
            return;
        }
        if (fmt == 1u) {
            device const uchar* blk = row + b * 176u;
            float d = half_at(blk);
            float dmin = half_at(blk + 2);
            device const uchar* packed = blk + 4;
            device const uchar* qh = blk + 16;
            device const uchar* qs = blk + 48;
            for (uint pair = 0; pair < 4u; pair++) {
                float sc1, mn1, sc2, mn2;
                scale_min_k4(pair * 2, packed, sc1, mn1);
                scale_min_k4(pair * 2 + 1, packed, sc2, mn2);
                uchar bit1 = (uchar)(1u << (pair * 2));
                uchar bit2 = (uchar)(1u << (pair * 2 + 1));
                uchar qq = qs[pair * 32u + lane];
                int hi1 = (qh[lane] & bit1) ? 16 : 0;
                int hi2 = (qh[lane] & bit2) ? 16 : 0;
                o256[pair * 64u + lane] = d * sc1 * (float)((qq & 0xf) + hi1) - dmin * mn1;
                o256[pair * 64u + 32u + lane] = d * sc2 * (float)((qq >> 4) + hi2) - dmin * mn2;
            }
            return;
        }
        {
            device const uchar* blk = row + b * 210u;
            device const uchar* ql = blk;
            device const uchar* qh = blk + 128;
            device const char* scales = (device const char*)(blk + 192);
            float d = half_at(blk + 208);
            for (uint hi = 0; hi < 2u; hi++) {
                device const uchar* ql_h = ql + hi * 64u;
                device const uchar* qh_h = qh + hi * 32u;
                device const char* sc = scales + hi * 8;
                device float* oh = o256 + hi * 128u;
                uint is = lane / 16u;
                int q1 = (int)((ql_h[lane] & 0xf) | ((qh_h[lane] & 3) << 4)) - 32;
                int q2 = (int)((ql_h[lane + 32] & 0xf) | (((qh_h[lane] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql_h[lane] >> 4) | (((qh_h[lane] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql_h[lane + 32] >> 4) | (((qh_h[lane] >> 6) & 3) << 4)) - 32;
                oh[lane] = d * (float)sc[is] * (float)q1;
                oh[32u + lane] = d * (float)sc[is + 2] * (float)q2;
                oh[64u + lane] = d * (float)sc[is + 4] * (float)q3;
                oh[96u + lane] = d * (float)sc[is + 6] * (float)q4;
            }
            return;
        }
    }
    if (fmt == 3u) {
        for (uint ib = 0; ib < 8u; ib++) {
            uint blk_idx = b * 8u + ib;
            if (blk_idx * 32u >= n_in) break;
            device const uchar* blk = row + blk_idx * 34u;
            float d = half_at(blk);
            device const char* qs = (device const char*)(blk + 2);
            out[blk_idx * 32u + lane] = d * (float)qs[lane];
        }
        return;
    }
    if (fmt == 4u) {
        if (b * 256u >= n_in) return;
        device float* o256 = out + b * 256u;
        device const uchar* blk = row + b * 84u;
        device const uchar* scales = blk;
        device const uchar* qs = blk + 16;
        float d = half_at(blk + 80);
        float dmin = half_at(blk + 82);
        uint group = lane / 16u;
        for (uint half_i = 0; half_i < 2u; half_i++) {
            uchar q = qs[half_i * 32u + lane];
            for (uint si = 0; si < 4u; si++) {
                uint sub = half_i * 8u + si * 2u + group;
                uchar sc = scales[sub];
                float dl = d * (float)(sc & 0xFu);
                float ml = dmin * (float)(sc >> 4u);
                o256[half_i * 128u + si * 32u + lane] =
                    dl * (float)((q >> (si * 2u)) & 3u) - ml;
            }
        }
        return;
    }
    if (fmt == 5u) {
        if (b * 256u >= n_in) return;
        device float* o256 = out + b * 256u;
        device const uchar* blk = row + b * 110u;
        device const uchar* hmask = blk;
        device const uchar* qs = blk + 32;
        device const uchar* packed = blk + 96;
        float d_all = half_at(blk + 108);
        uint group = lane / 16u;
        uchar hm = hmask[lane];
        for (uint half_i = 0; half_i < 2u; half_i++) {
            uchar q = qs[half_i * 32u + lane];
            for (uint si = 0; si < 4u; si++) {
                uint is = half_i * 8u + si * 2u + group;
                uint lo = (is < 8u) ? (packed[is] & 0xFu) : (packed[is - 8u] >> 4u);
                uint hi = (packed[8u + (is % 4u)] >> (2u * (is / 4u))) & 3u;
                float dl = d_all * (float)((int)(lo | (hi << 4u)) - 32);
                uchar bit = (uchar)(1u << (half_i * 4u + si));
                int qv = (int)((q >> (2u * si)) & 3u) - ((hm & bit) ? 0 : 4);
                o256[half_i * 128u + si * 32u + lane] = dl * (float)qv;
            }
        }
        return;
    }
    if (fmt == 10u) {
        if (b * 32u >= n_in) return;
        device const uchar* blk = row + b * 18u;
        const uchar q = blk[2 + (lane & 15u)];
        out[b * 32u + lane] = half_at(blk) * float(IQ4_NL_VALUES[lane < 16u ? q & 15u : q >> 4u]);
        return;
    }
    if (fmt == 6u) {
        if (b * 32u >= n_in) return;
        device const uchar* blk = row + b * 22u;
        float d = half_at(blk);
        uint qh = (uint)blk[2] | ((uint)blk[3] << 8u)
            | ((uint)blk[4] << 16u) | ((uint)blk[5] << 24u);
        device const uchar* qs = blk + 6;
        uint nib = (lane < 16u) ? (qs[lane] & 0x0Fu) : (qs[lane - 16u] >> 4u);
        uint hb = (qh >> lane) & 1u;
        int x = (int)(nib | (hb << 4u)) - 16;
        out[b * 32u + lane] = d * (float)x;
        return;
    }
    if (fmt == 7u) {
        device const half* src = (device const half*)row;
        uint idx = b * 32u + lane;
        if (idx < n_in) out[idx] = (float)src[idx];
        return;
    }
    if (fmt == 8u) {
        device const float* src = (device const float*)row;
        uint idx = b * 32u + lane;
        if (idx < n_in) out[idx] = src[idx];
        return;
    }
    if (fmt == 9u) {
        device const ushort* src = (device const ushort*)row;
        uint idx = b * 32u + lane;
        if (idx < n_in) out[idx] = as_type<float>((uint)src[idx] << 16u);
        return;
    }
}

kernel void zero_f32(
    device float* buf [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < n) buf[tid] = 0.0f;
}

// ---- The prefill tile-matmul path -------------------------------------
//
// The matvec kernels above read every weight byte once per 8 activation rows;
// at prefill batch sizes that is the whole cost. These kernels read a weight
// tile once per 32 rows AND run the arithmetic on the simdgroup matrix units,
// which the scalar kernels cannot touch.
//
// Shape: one threadgroup computes a [32 output rows x 32 batch rows] tile of
// y. Weights are dequantised 16 elements at a time into a threadgroup tile of
// halves, activations are loaded (and narrowed) next to them, and 8x8
// simdgroup matrices do the multiply with f32 accumulators. Precision-wise
// this matches llama.cpp's mul_mm: half inputs, float accumulation.
//
// The dequant helpers mirror the matvec kernels' bit manipulation exactly;
// every 16-element chunk stays inside one sub-scale group in every format,
// which is why 16 is the granule.

inline void dq16_q8_0(device const uchar* row, uint k0, threadgroup half* out) {
    device const uchar* blk = row + (k0 / 32) * 34;
    float d = half_at(blk);
    uint off = k0 % 32;
    for (uint i = 0; i < 16; i++) {
        out[i] = (half)(d * (float)((char)blk[2 + off + i]));
    }
}

inline void dq16_q2_k(device const uchar* row, uint k0, threadgroup half* out) {
    device const uchar* blk = row + (k0 / 256) * 84;
    uint r = k0 % 256;
    float d = half_at(blk + 80);
    float dmin = half_at(blk + 82);
    uchar sc = blk[r / 16];
    float dl = d * (float)(sc & 0xF);
    float ml = dmin * (float)(sc >> 4);
    uint half_i = r / 128, rem = r % 128;
    uint shift = (rem / 32) * 2, group = (rem % 32) / 16;
    device const uchar* q = blk + 16 + half_i * 32 + group * 16;
    for (uint i = 0; i < 16; i++) {
        out[i] = (half)(dl * (float)((q[i] >> shift) & 3) - ml);
    }
}

inline void dq16_q3_k(device const uchar* row, uint k0, threadgroup half* out) {
    device const uchar* blk = row + (k0 / 256) * 110;
    uint r = k0 % 256;
    device const uchar* hmask = blk;
    device const uchar* qs = blk + 32;
    device const uchar* packed = blk + 96;
    float d_all = half_at(blk + 108);
    uint is = r / 16;
    uint lo = (is < 8) ? (packed[is] & 0xF) : (packed[is - 8] >> 4);
    uint hi = (packed[8 + (is % 4)] >> (2 * (is / 4))) & 3;
    float dl = d_all * (float)((int)(lo | (hi << 4)) - 32);
    uint half_i = r / 128, rem = r % 128;
    uint si = rem / 32, group = (rem % 32) / 16;
    uchar mbit = 1 << (half_i * 4 + si);
    device const uchar* q = qs + half_i * 32 + group * 16;
    device const uchar* hm = hmask + group * 16;
    for (uint i = 0; i < 16; i++) {
        int qi = (int)((q[i] >> (2 * si)) & 3) - ((hm[i] & mbit) ? 0 : 4);
        out[i] = (half)(dl * (float)qi);
    }
}

inline void dq16_q4_k(device const uchar* row, uint k0, threadgroup half* out) {
    device const uchar* blk = row + (k0 / 256) * 144;
    uint r = k0 % 256;
    float d = half_at(blk);
    float dmin = half_at(blk + 2);
    device const uchar* packed = blk + 4;
    device const uchar* qs = blk + 16;
    uint pair = r / 64, off = r % 64;
    float sc, mn;
    if (off < 32) {
        scale_min_k4(pair * 2, packed, sc, mn);
        device const uchar* q = qs + pair * 32 + off;
        for (uint i = 0; i < 16; i++) {
            out[i] = (half)(d * sc * (float)(q[i] & 0xF) - dmin * mn);
        }
    } else {
        scale_min_k4(pair * 2 + 1, packed, sc, mn);
        device const uchar* q = qs + pair * 32 + off - 32;
        for (uint i = 0; i < 16; i++) {
            out[i] = (half)(d * sc * (float)(q[i] >> 4) - dmin * mn);
        }
    }
}

inline void dq16_q5_k(device const uchar* row, uint k0, threadgroup half* out) {
    device const uchar* blk = row + (k0 / 256) * 176;
    uint r = k0 % 256;
    float d = half_at(blk);
    float dmin = half_at(blk + 2);
    device const uchar* packed = blk + 4;
    device const uchar* qh = blk + 16;
    device const uchar* qs = blk + 48;
    uint pair = r / 64, off = r % 64;
    float sc, mn;
    if (off < 32) {
        scale_min_k4(pair * 2, packed, sc, mn);
        uchar bit = 1 << (pair * 2);
        device const uchar* q = qs + pair * 32 + off;
        device const uchar* h = qh + off;
        for (uint i = 0; i < 16; i++) {
            int qi = (int)(q[i] & 0xF) + ((h[i] & bit) ? 16 : 0);
            out[i] = (half)(d * sc * (float)qi - dmin * mn);
        }
    } else {
        scale_min_k4(pair * 2 + 1, packed, sc, mn);
        uchar bit = 2 << (pair * 2);
        device const uchar* q = qs + pair * 32 + off - 32;
        device const uchar* h = qh + off - 32;
        for (uint i = 0; i < 16; i++) {
            int qi = (int)(q[i] >> 4) + ((h[i] & bit) ? 16 : 0);
            out[i] = (half)(d * sc * (float)qi - dmin * mn);
        }
    }
}

inline void dq16_q6_k(device const uchar* row, uint k0, threadgroup half* out) {
    device const uchar* blk = row + (k0 / 256) * 210;
    uint r = k0 % 256;
    float d = half_at(blk + 208);
    uint half_i = r / 128, rem = r % 128;
    uint quadrant = rem / 32, is = (rem % 32) / 16;
    uint l = rem % 32;
    device const uchar* ql = blk + half_i * 64;
    device const uchar* qh = blk + 128 + half_i * 32;
    float sc = d * (float)((char)blk[192 + half_i * 8 + quadrant * 2 + is]);
    // `l` is already the position inside the 32-wide quadrant, so the same
    // ql/qh bytes serve all four quadrants at different bit positions.
    for (uint i = 0; i < 16; i++) {
        uint li = l + i;
        int qi;
        switch (quadrant) {
            case 0: qi = (int)((ql[li] & 0xF) | ((qh[li] & 3) << 4)); break;
            case 1: qi = (int)((ql[li + 32] & 0xF) | (((qh[li] >> 2) & 3) << 4)); break;
            case 2: qi = (int)((ql[li] >> 4) | (((qh[li] >> 4) & 3) << 4)); break;
            default: qi = (int)((ql[li + 32] >> 4) | (((qh[li] >> 6) & 3) << 4)); break;
        }
        out[i] = (half)(sc * (float)(qi - 32));
    }
}

inline void dq16_f32(device const uchar* row, uint k0, threadgroup half* out) {
    device const float4* f4 = (device const float4*)((device const float*)row + k0);
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 4; i++) {
        *(threadgroup half4*)(out + i * 4) = half4(f4[i]);
    }
}

// One threadgroup per [BM x 32] output tile, 128 threads in 4 SIMD groups.
// SIMD group `sg` owns M-strips sg, sg+4, ... (BM/8 strips of 8 rows total),
// each against all 32 batch columns. BM is a macro parameter so the 32- and
// 64-row variants share every line; the sweep between them is a pipeline
// name, not an ifdef.
#define DEFINE_MM(NAME, DQ16, ROW_BYTES, BM_, BN_)                             \
kernel void NAME(                                                              \
    device const uchar* w [[buffer(0)]],                                       \
    device const float* x [[buffer(1)]],                                       \
    device float* y [[buffer(2)]],                                             \
    constant uint& n_in [[buffer(3)]],                                         \
    constant uint& n_out [[buffer(4)]],                                        \
    constant ulong& w_off [[buffer(5)]],                                       \
    constant uint& m [[buffer(6)]],                                            \
    uint2 tg [[threadgroup_position_in_grid]],                                 \
    uint tid [[thread_index_in_threadgroup]],                                  \
    uint sg [[simdgroup_index_in_threadgroup]])                                \
{                                                                              \
    const uint BM = BM_, BN = BN_, BK = 32;                                    \
    const uint STRIPS = BM / 32;                                               \
    const uint NT = BN / 8;                                                    \
    uint i0 = tg.x * BM;                                                       \
    uint j0 = tg.y * BN;                                                       \
    threadgroup half As[BM_ * 32];                                             \
    threadgroup half Bs[32 * BN_];                                             \
    threadgroup float Cs[BM_ * BN_];                                           \
    simdgroup_float8x8 c[STRIPS * NT];                                         \
    for (uint t = 0; t < STRIPS * NT; t++) {                                   \
        c[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);                \
    }                                                                          \
    for (uint k0 = 0; k0 < n_in; k0 += BK) {                                   \
        for (uint idx = tid; idx < BM * BK / 16; idx += 128) {                 \
            uint row = idx / (BK / 16);                                        \
            uint part = idx % (BK / 16);                                       \
            uint ri = min(i0 + row, n_out - 1);                                \
            device const uchar* rp = w + w_off + (ulong)ri * (ROW_BYTES);      \
            DQ16(rp, k0 + part * 16, As + row * BK + part * 16);               \
        }                                                                      \
        for (uint idx = tid; idx < BK * BN; idx += 128) {                      \
            uint k = idx / BN;                                                 \
            uint j = j0 + idx % BN;                                            \
            Bs[idx] = (j < m) ? (half)x[(ulong)j * n_in + k0 + k] : 0.0h;      \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
        for (uint kk = 0; kk < BK; kk += 8) {                                  \
            for (uint st = 0; st < STRIPS; st++) {                             \
                simdgroup_half8x8 a;                                           \
                simdgroup_load(a, As + (st * 4 + sg) * 8 * BK + kk, BK);       \
                for (uint t = 0; t < NT; t++) {                                \
                    simdgroup_half8x8 b;                                       \
                    simdgroup_load(b, Bs + kk * BN + t * 8, BN);               \
                    simdgroup_multiply_accumulate(                             \
                        c[st * NT + t], a, b, c[st * NT + t]);                 \
                }                                                              \
            }                                                                  \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
    }                                                                          \
    for (uint st = 0; st < STRIPS; st++) {                                     \
        for (uint t = 0; t < NT; t++) {                                        \
            simdgroup_store(c[st * NT + t],                                    \
                Cs + (st * 4 + sg) * 8 * BN + t * 8, BN);                      \
        }                                                                      \
    }                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    for (uint idx = tid; idx < BM * BN; idx += 128) {                          \
        uint i = i0 + idx / BN;                                                \
        uint j = j0 + idx % BN;                                                \
        if (i < n_out && j < m) {                                              \
            y[(ulong)j * n_out + i] = Cs[idx];                                 \
        }                                                                      \
    }                                                                          \
}

DEFINE_MM(matmul_q8_0, dq16_q8_0, (n_in / 32) * 34, 32, 32)
DEFINE_MM(matmul_q2_k, dq16_q2_k, (n_in / 256) * 84, 32, 32)
DEFINE_MM(matmul_q3_k, dq16_q3_k, (n_in / 256) * 110, 32, 32)
DEFINE_MM(matmul_q4_k, dq16_q4_k, (n_in / 256) * 144, 32, 32)
DEFINE_MM(matmul_q5_k, dq16_q5_k, (n_in / 256) * 176, 32, 32)
DEFINE_MM(matmul_q6_k, dq16_q6_k, (n_in / 256) * 210, 32, 32)
DEFINE_MM(matmul_f32, dq16_f32, (ulong)n_in * 4, 32, 32)
DEFINE_MM(matmul64_q8_0, dq16_q8_0, (n_in / 32) * 34, 64, 32)
DEFINE_MM(matmul64_q2_k, dq16_q2_k, (n_in / 256) * 84, 64, 32)
DEFINE_MM(matmul64_q3_k, dq16_q3_k, (n_in / 256) * 110, 64, 32)
DEFINE_MM(matmul64_q4_k, dq16_q4_k, (n_in / 256) * 144, 64, 32)
DEFINE_MM(matmul64_q5_k, dq16_q5_k, (n_in / 256) * 176, 64, 32)
DEFINE_MM(matmul64_q6_k, dq16_q6_k, (n_in / 256) * 210, 64, 32)
DEFINE_MM(matmul64_f32, dq16_f32, (ulong)n_in * 4, 64, 32)
DEFINE_MM(matmulw_q8_0, dq16_q8_0, (n_in / 32) * 34, 32, 64)
DEFINE_MM(matmulw_q2_k, dq16_q2_k, (n_in / 256) * 84, 32, 64)
DEFINE_MM(matmulw_q3_k, dq16_q3_k, (n_in / 256) * 110, 32, 64)
DEFINE_MM(matmulw_q4_k, dq16_q4_k, (n_in / 256) * 144, 32, 64)
DEFINE_MM(matmulw_q5_k, dq16_q5_k, (n_in / 256) * 176, 32, 64)
DEFINE_MM(matmulw_q6_k, dq16_q6_k, (n_in / 256) * 210, 32, 64)
DEFINE_MM(matmulw_f32, dq16_f32, (ulong)n_in * 4, 32, 64)

// ---- Port of llama.cpp's kernel_mul_mm (MIT) ----------------------------
//
// Structural differences to DEFINE_MM above: the output tile is 64 weight
// rows x 32 batch columns per 128-thread group (2x2 simdgroups of 32x16
// each), the K step is 32, and BOTH operands stage through threadgroup
// memory as HALF in an 8x8-tile-major swizzle that simdgroup_load consumes
// directly. Dequantisation happens in registers (16 values per thread per
// K step) on the way in, so the multiply is a pure half x half simdgroup
// MMA with float accumulators.
//
// Block layouts as GGUF stores them; every size is even so the half fields
// stay 2-aligned at any block index.
struct BlkQ8_0 { half d; char qs[32]; };
// Q5_0: f16 scale, 32 high bits, 16 nibble bytes; 22 bytes per 32 values.
struct BlkIQ4NL { half d; uchar qs[16]; };
struct BlkQ5_0 { half d; uchar qh[4]; uchar qs[16]; };
// F32 rows viewed as 16-float tiles for the LL staging path (router only).
struct BlkF32 { float4 v[4]; };
struct BlkQ2K { uchar scales[16]; uchar qs[64]; half d; half dmin; };
struct BlkQ3K { uchar hmask[32]; uchar qs[64]; uchar scales[12]; half d; };
struct BlkQ4K { half d; half dmin; uchar scales[12]; uchar qs[128]; };
struct BlkQ5K { half d; half dmin; uchar scales[12]; uchar qh[32]; uchar qs[128]; };
struct BlkQ6K { uchar ql[128]; uchar qh[64]; char scales[16]; half d; };

// llama.cpp's per-16-element dequantisers, verbatim except for float4x4 ->
// explicit half4x4 output.
inline uchar2 sc_min_k4(int j, int k, device const uchar* q) {
    return j < 4 ? uchar2{uchar(q[j + 0 + k] & 63), uchar(q[j + 4 + k] & 63)}
                 : uchar2{uchar((q[j + 4 + k] & 0xF) | ((q[j - 4 + k] & 0xc0) >> 2)),
                          uchar((q[j + 4 + k] >> 4) | ((q[j - 0 + k] & 0xc0) >> 2))};
}

inline void dqll_f32(device const BlkF32* xb, short il, thread half4x4& reg) {
    (void)il;
    for (int i = 0; i < 4; i++) {
        float4 v = xb->v[i];
        reg[i][0] = (half)v.x;
        reg[i][1] = (half)v.y;
        reg[i][2] = (half)v.z;
        reg[i][3] = (half)v.w;
    }
}

inline void dqll_q8_0(device const BlkQ8_0* xb, short il, thread half4x4& reg) {
    // Blocks are 34 bytes apart. Load packed pairs on the guaranteed
    // two-byte boundary and unpack each group of four signed values.
    device const packed_ushort4* qs = (device const packed_ushort4*)(xb->qs + 16 * il);
    const float d = xb->d;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 2; ++i) {
        const uint2 words = as_type<uint2>(ushort4(qs[i]));
        reg[2 * i] = half4(float4(as_type<char4>(words.x)) * d);
        reg[2 * i + 1] = half4(float4(as_type<char4>(words.y)) * d);
    }
}

// Short projections consume the same 16 weights as a row of the
// larger tile, but defer rounding until after the reduction.
inline float4x4 short_stripe(device const BlkIQ4NL* w, uint k) {
    device const BlkIQ4NL* xb = w + k / 2;
    const short il = k % 2;
    float4x4 reg;
    const float d = float(xb->d);
    for (short i = 0; i < 4; ++i) {
        const uint q = load_nibble_word(xb->qs + 4 * i) >> (4 * il);
        reg[i] = float4(d * unpack_iq4_nl(q));
    }
    return reg;
}

inline void dqll_iq4_nl(device const BlkIQ4NL* xb, short il, thread half4x4& reg) {
    reg = half4x4(short_stripe(xb, il));
}

inline float4x4 short_stripe(device const BlkQ5_0* w, uint k) {
    device const BlkQ5_0* xb = w + k / 2;
    const short il = k % 2;
    float4x4 reg;
    const float d = xb->d;
    const uint qh = load_nibble_word(xb->qh) >> (16 * il);
    for (uint i = 0; i < 4; i++) {
        const uint q = load_nibble_word(xb->qs + 4 * i) >> (4 * il);
        reg[i] = float4(d * unpack_q5_0(q, qh >> (4 * i)));
    }
    return reg;
}

inline void dqll_q5_0(device const BlkQ5_0* xb, short il, thread half4x4& reg) {
    reg = half4x4(short_stripe(xb, il));
}

inline float4x4 short_stripe(device const BlkQ2K* w, uint k) {
    device const BlkQ2K* xb = w + k / 16;
    const short il = k % 16;
    float4x4 reg;
    // BlkQ2K is 84 bytes (4-byte aligned, NOT 16-byte aligned), so use
    // packed_uint4 for a 4-word load instead of 16 scalar byte loads.
    const float d = xb->d;
    const float mn = xb->dmin;
    device const uchar* q = xb->qs;
    uchar sc = xb->scales[il];
    q = q + 32 * (il / 8) + 16 * (il & 1);
    const ushort shift = 2 * ((il / 2) % 4);
    const float dl = d * (sc & 0xF);
    const float ml = mn * (sc >> 4);
    const uint4 qw = *(device const packed_uint4*)q;
    for (ushort i = 0; i < 4; ++i) {
        reg[i] = dl * unpack_u8x4((qw[i] >> shift) & 0x03030303u, 0.h) - ml;
    }
    return reg;
}

inline void dqll_q2_k(device const BlkQ2K* xb, short il, thread half4x4& reg) {
    reg = half4x4(short_stripe(xb, il));
}

inline float4x4 short_stripe(device const BlkQ3K* w, uint k) {
    device const BlkQ3K* xb = w + k / 16;
    const short il = k % 16;
    float4x4 reg;
    // Load both bit planes in pairs of 16-bit words (110-byte stride).
    device const ushort* ql = (device const ushort*)(xb->qs + (il / 8) * 32 + (il & 1) * 16);
    device const ushort* qh = (device const ushort*)(xb->hmask + (il & 1) * 16);
    const short lo = (xb->scales[il % 8] >> ((il / 8) * 4)) & 15;
    const short hi = (xb->scales[8 + il % 4] >> ((il / 4) * 2)) & 3;
    const float d = float(xb->d) * float((lo | (hi << 4)) - 32);
    const ushort lshift = 2 * ((il / 2) & 3);
    const ushort hshift = il / 2;
    for (short i = 0; i < 4; i++) {
        const uint low = as_type<uint>(ushort2(ql[2 * i], ql[2 * i + 1]));
        const uint high = as_type<uint>(ushort2(qh[2 * i], qh[2 * i + 1]));
        const uint q = ((low >> lshift) & 0x03030303u) | (((high >> hshift) & 0x01010101u) << 2);
        reg[i] = float4(d * unpack_u8x4(q, 4.h));
    }
    return reg;
}

inline void dqll_q3_k(device const BlkQ3K* xb, short il, thread half4x4& reg) {
    reg = half4x4(short_stripe(xb, il));
}

inline void dqll_q4_k(device const BlkQ4K* xb, short il, thread half4x4& reg) {
    // qs sits 16 bytes into the block and the row stride is 144, so every
    // 16-byte slice here is aligned - one vector load instead of 16 scalar
    // ones (cold-weight latency was the bottleneck at MoE shapes).
    short is = (il / 4) * 2;
    device const uchar* q = xb->qs + (il / 4) * 32 + 16 * (il & 1);
    il = il & 3;
    const uchar2 sc = sc_min_k4(is, il / 2, xb->scales);
    const float d = il < 2 ? xb->d : xb->d / 16.h;
    const float mn = xb->dmin;
    const float dl = d * sc[0];
    const float ml = mn * sc[1];

    const uint mask = il < 2 ? 0x0f0f0f0fu : 0xf0f0f0f0u;
    const uint4 qw = *(device const uint4*)q & mask;
    for (int i = 0; i < 4; i++) {
        reg[i] = half4(dl * unpack_u8x4(qw[i], 0.h) - ml);
    }
}

inline void dqll_q5_k(device const BlkQ5K* xb, short il, thread half4x4& reg) {
    // Block stride 176, qh at +16 and qs at +48. A 16-value stripe
    // needs one aligned load from each plane.
    const uint4 low = *(device const uint4*)(xb->qs + 32 * (il / 4) + 16 * (il & 1));
    const uint4 high = *(device const uint4*)(xb->qh + 16 * (il & 1));
    const uchar2 sc = sc_min_k4((il / 4) * 2, (il & 3) / 2, xb->scales);
    const float d = float(xb->d) * sc[0];
    const float mn = float(xb->dmin) * sc[1];
    const uint4 q = ((low >> (il & 2 ? 4 : 0)) & 0x0f0f0f0fu)
                  | (((high >> (il / 2)) & 0x01010101u) << 4);
    for (int i = 0; i < 4; ++i) {
        reg[i] = half4(d * unpack_u8x4(q[i], 0.h) - mn);
    }
}

inline void dqll_q6_k(device const BlkQ6K* xb, short il, thread half4x4& reg) {
    // Q6 blocks are only 2-byte aligned.
    const short stripe = (il / 2) & 3;
    device const ushort* ql = (device const ushort*)(
        xb->ql + (il / 8) * 64 + (stripe & 1) * 32 + (il & 1) * 16);
    device const ushort* qh = (device const ushort*)(xb->qh + (il / 8) * 32 + (il & 1) * 16);
    const float d = float(xb->d) * float(xb->scales[il]);
    const ushort lshift = stripe >= 2 ? 4 : 0;
    const ushort hshift = 2 * stripe;
    for (short i = 0; i < 4; i++) {
        const uint low = as_type<uint>(ushort2(ql[2 * i], ql[2 * i + 1]));
        const uint high = as_type<uint>(ushort2(qh[2 * i], qh[2 * i + 1]));
        const uint q = ((low >> lshift) & 0x0f0f0f0fu) | (((high >> hshift) & 0x03030303u) << 4);
        reg[i] = half4(d * unpack_u8x4(q, 32.h));
    }
}

// The kernel body. NAME(w, x, y): y[c * n_out + r] += row r of w dot x row c.
// Grid: x over ceil(n_out / 64), y over ceil(m / 32); 128 threads.
// BLOCK_T: the block struct; NL: 16-element chunks per block; ROW_BYTES: the
// row stride expression over n_in.
// NK: the K step per staged tile pass (32 = llama's shape, 64 doubles the
// work per barrier). Generic over NK via whole-chunk indexing: a thread's
// c-th 16-element chunk within the window is il0*(NK/32)+c, and the block
// pointer/sub-index derive from the global chunk counter by division, which
// the compiler folds for constant NL.
#define DEFINE_MM_LL_NK(NAME, BLOCK_T, NL, DQ, ROW_BYTES, NK)                  \
kernel void NAME(                                                              \
    device const uchar* w [[buffer(0)]],                                       \
    device const float* xin [[buffer(1)]],                                     \
    device float* y [[buffer(2)]],                                             \
    constant uint& n_in [[buffer(3)]],                                         \
    constant uint& n_out [[buffer(4)]],                                        \
    constant ulong& w_off [[buffer(5)]],                                       \
    constant uint& m [[buffer(6)]],                                            \
    uint2 tgpig [[threadgroup_position_in_grid]],                              \
    ushort tiitg [[thread_index_in_threadgroup]],                              \
    ushort sgitg [[simdgroup_index_in_threadgroup]])                           \
{                                                                              \
    threadgroup float shmem_f[(48 * NK) < 1536 ? 1536 : (48 * NK)];            \
    threadgroup half* sa = (threadgroup half*)shmem_f;                         \
    threadgroup half* sb = (threadgroup half*)shmem_f + 64 * NK;               \
    const uint r0 = tgpig.x * 64;                                              \
    const uint r1 = tgpig.y * 32;                                              \
    const short nr0 = (n_out - r0 < 64) ? (short)(n_out - r0) : 64;            \
    const short nr1 = (m - r1 < 32) ? (short)(m - r1) : 32;                    \
    const short lr0 = ((short)(tiitg / 2) < nr0) ? (short)(tiitg / 2) : nr0 - 1; \
    const short lr1 = ((short)(tiitg / 4) < nr1) ? (short)(tiitg / 4) : nr1 - 1; \
    const short il0 = tiitg % 2;                                               \
    const ulong nb01 = (ulong)(ROW_BYTES);                                     \
    device const BLOCK_T* bx0 =                                                \
        (device const BLOCK_T*)(w + w_off + nb01 * (r0 + lr0));                \
    const short iy = 8 * (tiitg % 4);                                          \
    device const float* by = xin + (ulong)(r1 + lr1) * n_in + iy;              \
    simdgroup_half8x8 ma[4];                                                   \
    simdgroup_half8x8 mb[2];                                                   \
    simdgroup_float8x8 mc[8];                                                  \
    for (short i = 0; i < 8; i++) {                                            \
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);                   \
    }                                                                          \
    uint chunk0 = 0;                                                           \
    for (uint loop_k = 0; loop_k < n_in; loop_k += NK) {                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
        for (short c = 0; c < NK / 32; c++) {                                  \
            half4x4 temp_a;                                                    \
            uint cg = chunk0 + il0 * (NK / 32) + c;                            \
            DQ(bx0 + cg / NL, (short)(cg % NL), temp_a);                       \
            const short kc = il0 * (NK / 32) + c;                              \
            _Pragma("clang loop unroll(full)")                                 \
            for (short i = 0; i < 16; i++) {                                   \
                const short sx = 2 * kc + i / 8;                               \
                const short sy = (tiitg / 2) / 8;                              \
                const short lx = (tiitg / 2) % 8;                              \
                const short ly = i % 8;                                        \
                const short ib = 8 * sx + sy;                                  \
                *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4];          \
            }                                                                  \
        }                                                                      \
        for (short c = 0; c < NK / 32; c++) {                                  \
            const short sx = tiitg % 4 + 4 * c;                                \
            const short sy = (tiitg / 4) / 8;                                  \
            const short ly = (tiitg / 4) % 8;                                  \
            const short ib = 4 * sx + sy;                                      \
            *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =                   \
                half2x4(*(device const float2x4*)(by + 32 * c));               \
        }                                                                      \
        chunk0 += NK / 16;                                                     \
        by += NK;                                                              \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
        threadgroup const half* lsma = sa + 4 * 64 * (sgitg % 2);              \
        threadgroup const half* lsmb = sb + 2 * 64 * (sgitg / 2);              \
        _Pragma("clang loop unroll(full)")                                     \
        for (short ik = 0; ik < NK / 8; ik++) {                                \
            simdgroup_barrier(mem_flags::mem_none);                            \
            for (short i = 0; i < 4; i++) {                                    \
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);             \
            }                                                                  \
            simdgroup_barrier(mem_flags::mem_none);                            \
            for (short i = 0; i < 2; i++) {                                    \
                simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);             \
            }                                                                  \
            simdgroup_barrier(mem_flags::mem_none);                            \
            _Pragma("clang loop unroll(full)")                                 \
            for (short i = 0; i < 8; i++) {                                    \
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]); \
            }                                                                  \
            lsma += 8 * 64;                                                    \
            lsmb += 4 * 64;                                                    \
        }                                                                      \
    }                                                                          \
    if (r0 + 64 <= n_out && r1 + 32 <= m) {                                    \
        device float* C = y + (r0 + 32 * (sgitg & 1))                          \
            + (ulong)(r1 + 16 * (sgitg >> 1)) * n_out;                         \
        for (short i = 0; i < 8; i++) {                                        \
            simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (ulong)n_out * (i / 4), \
                            n_out, 0, false);                                  \
        }                                                                      \
    } else {                                                                   \
        threadgroup float* temp_str = shmem_f + sgitg * 64;                    \
        for (short i = 0; i < 8; i++) {                                        \
            threadgroup_barrier(mem_flags::mem_threadgroup);                   \
            simdgroup_store(mc[i], temp_str, 8, 0, false);                     \
            threadgroup_barrier(mem_flags::mem_threadgroup);                   \
            const short cc0 = 8 * (i % 4) + 32 * (sgitg & 1);                  \
            const short rr0 = 8 * (i / 4) + 16 * (sgitg >> 1);                 \
            for (short e = tiitg % 32; e < 64; e += 32) {                      \
                const short cc = cc0 + (e % 8);                                \
                const short rr = rr0 + (e / 8);                                \
                if (cc < nr0 && rr < nr1) {                                    \
                    y[(ulong)(r1 + rr) * n_out + r0 + cc] = temp_str[e];       \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

#define STAGE_BLOCK_1(b_arg, blk_arg) do {                            \
    const uint stage_b_ = (b_arg);                                    \
    const uint stage_blk_ = (blk_arg);                                \
    const uint b = stage_b_;                                          \
    const uint blk = stage_blk_;                                      \
        threadgroup half* sa = sab[b];                                \
        threadgroup half* sb = sa + 64 * NK;                          \
        uint chunk0 = blk * (NK / 16);                                \
        for (short c = 0; c < NK / 32; c++) {                         \
            half4x4 temp_a;                                           \
            uint cg = chunk0 + il0 * (NK / 32) + c;                   \
            dqll_q4_k(bx0 + cg / 16, (short)(cg % 16), temp_a);       \
            const short kc = il0 * (NK / 32) + c;                     \
            _Pragma("clang loop unroll(full)")                        \
            for (short i = 0; i < 16; i++) {                          \
                const short sx = 2 * kc + i / 8;                      \
                const short sy = (tiitg / 2) / 8;                     \
                const short lx = (tiitg / 2) % 8;                     \
                const short ly = i % 8;                               \
                const short ib = 8 * sx + sy;                         \
                *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4]; \
            }                                                         \
        }                                                             \
        device const float* byk = by + (ulong)blk * NK;               \
        for (short c = 0; c < NK / 32; c++) {                         \
            const short sx = tiitg % 4 + 4 * c;                       \
            const short sy = (tiitg / 4) / 8;                         \
            const short ly = (tiitg / 4) % 8;                         \
            const short ib = 4 * sx + sy;                             \
            *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =          \
                half2x4(*(device const float2x4*)(byk + 32 * c));     \
        }                                                             \
} while (0)

// Each lane expands a 16-value stripe. The next K step uses the other
// nibble of the same Q4 bytes. Q6 shares high bits across four steps and
// alternates between two low-bit stripes. Each row starts at stripe zero.
// All dense layouts consume 16 weights per lane. The 32-value formats
// start a new block after two stripes, the K formats after sixteen.
template<typename Block> struct DenseBlock { enum : uint { values = 256 }; };
template<> struct DenseBlock<BlkIQ4NL> { enum : uint { values = 32 }; };
struct DenseIQ {};
inline void dense_unpack(device const BlkIQ4NL* block, ushort stripe,
                         thread DenseIQ&, thread half4x4& values) {
    dqll_iq4_nl(block, stripe, values);
}

template<> struct DenseBlock<BlkQ5_0> { enum : uint { values = 32 }; };
struct DenseQ50 {};
inline void dense_unpack(device const BlkQ5_0* block, ushort stripe,
                         thread DenseQ50&, thread half4x4& values) {
    dqll_q5_0(block, stripe, values);
}

template<> struct DenseBlock<BlkQ8_0> { enum : uint { values = 32 }; };
struct DenseQ8 {};
inline void dense_unpack(device const BlkQ8_0* block, ushort stripe,
                         thread DenseQ8&, thread half4x4& values) {
    dqll_q8_0(block, stripe, values);
}

struct DenseQ4 { uint4 header, data; };
struct DenseQ6 { uint4 high, low0, low1; };

template<bool StageHalf>
inline float4x4 dense_q4_values(uint4 header, uint4 data, ushort stripe) {
    const half2 dm = as_type<half2>(header.x);
    const uint shift = ((stripe / 2) % 4) * 8;
    const uint s = header.y >> shift;
    const uint m = header.z >> shift;
    const uint v = header.w >> shift;
    const uint scale = stripe < 8 ? s & 63 : (v & 15) | ((s >> 2) & 48);
    const uint bias = stripe < 8 ? m & 63 : ((v >> 4) & 15) | ((m >> 2) & 48);
    const bool hi = (stripe & 2) != 0;
    // Initial prompts use the half-scale convention of dqll_q4_k.
    // For FP32 projections and cache extensions keep the division in
    // float so a small high-nibble scale cannot underflow in half.
    const float unit = StageHalf ? float(hi ? dm.x / 16.h : dm.x)
                                 : float(dm.x) * (hi ? 1.f / 16.f : 1.f);
    const float d = unit * float(scale);
    const float offset = float(dm.y) * float(bias);
    const uint4 bytes = data & (hi ? 0xf0f0f0f0u : 0x0f0f0f0fu);
    float4x4 values;
    for (ushort i = 0; i < 4; ++i) values[i] = d * unpack_u8x4(bytes[i], 0.h) - offset;
    return values;
}

inline void dense_unpack(device const BlkQ4K* block, ushort stripe,
                         thread DenseQ4& cache, thread half4x4& values) {
    if (stripe < 2) cache.header = *(device const uint4*)block;
    if ((stripe & 2) == 0) {
        device const uchar* q = block->qs + (stripe / 4) * 32 + (stripe & 1) * 16;
        cache.data = *(device const uint4*)q;
    }
    values = half4x4(dense_q4_values<true>(cache.header, cache.data, stripe));
}

struct DenseQ5 { uint4 header, high, low; };
inline float4x4 dense_q5_values(uint4 header, uint4 low, uint4 high, ushort stripe) {
    const half2 dm = as_type<half2>(header.x);
    const uint shift = ((stripe / 2) % 4) * 8;
    const uint s = header.y >> shift;
    const uint m = header.z >> shift;
    const uint v = header.w >> shift;
    const uint scale = stripe < 8 ? s & 63 : (v & 15) | ((s >> 2) & 48);
    const uint bias = stripe < 8 ? m & 63 : ((v >> 4) & 15) | ((m >> 2) & 48);
    const float d = float(dm.x) * float(scale);
    const float offset = float(dm.y) * float(bias);
    const uint4 bytes = ((low >> (stripe & 2 ? 4 : 0)) & 0x0f0f0f0fu)
                      | (((high >> (stripe / 2)) & 0x01010101u) << 4);
    float4x4 values;
    for (ushort i = 0; i < 4; ++i) values[i] = d * unpack_u8x4(bytes[i], 0.h) - offset;
    return values;
}
inline void dense_unpack(device const BlkQ5K* block, ushort stripe,
                         thread DenseQ5& cache, thread half4x4& values) {
    if (stripe < 2) {
        cache.header = *(device const uint4*)block;
        cache.high = *(device const uint4*)(block->qh + (stripe & 1) * 16);
    }
    if ((stripe & 2) == 0) {
        cache.low = *(device const uint4*)(block->qs + (stripe / 4) * 32 + (stripe & 1) * 16);
    }
    values = half4x4(dense_q5_values(cache.header, cache.low, cache.high, stripe));
}

// Q6_K has a 210-byte stride. Preserve its two-byte alignment.
inline uint4 dense_load16(device const uchar* p) {
    device const packed_ushort4* halves = (device const packed_ushort4*)p;
    return uint4(as_type<uint2>(ushort4(halves[0])), as_type<uint2>(ushort4(halves[1])));
}

inline float4x4 dense_q6_values(device const BlkQ6K* block, uint4 lo, uint4 hi, ushort stripe) {
    const ushort part = (stripe / 2) % 4;
    float4x4 values;
    const float d = float(block->d) * float(block->scales[stripe]);
    for (ushort i = 0; i < 4; ++i) {
        const uint l = (lo[i] >> (part >= 2 ? 4 : 0)) & 0x0f0f0f0fu;
        const uint h = (hi[i] >> (2 * part)) & 0x03030303u;
        values[i] = d * unpack_u8x4(l | (h << 4), 32.h);
    }
    return values;
}

inline void dense_unpack(device const BlkQ6K* block, ushort stripe,
                         thread DenseQ6& cache, thread half4x4& values) {
    const ushort part = (stripe / 2) % 4;
    const ushort off = (stripe & 1) * 16;
    if (part == 0) cache.high = dense_load16(block->qh + (stripe / 8) * 32 + off);
    if (part < 2) {
        uint4 low = dense_load16(block->ql + (stripe / 8) * 64 + part * 32 + off);
        if (part == 0) cache.low0 = low;
        else cache.low1 = low;
    }
    const uint4 lo = (part & 1) ? cache.low1 : cache.low0;
    values = half4x4(dense_q6_values(block, lo, cache.high, stripe));
}

struct StripeQ2 { uint4 data; };
inline void dense_unpack(device const BlkQ2K* b, ushort stripe,
                         thread StripeQ2& cache, thread half4x4& values) {
    const ushort part = (stripe / 2) & 3;
    if (part == 0) {
        device const uchar* p = b->qs + (stripe / 8) * 32 + (stripe & 1) * 16;
        cache.data = *(device const packed_uint4*)p;
    }
    const uchar sc = b->scales[stripe];
    const float d = float(b->d) * (sc & 15);
    const float m = float(b->dmin) * (sc >> 4);
    const uint4 q = (cache.data >> (2 * part)) & 0x03030303u;
    for (ushort i = 0; i < 4; ++i) values[i] = half4(d * unpack_u8x4(q[i], 0.h) - m);
}

struct StripeQ3 { uint4 low, high; };
inline void dense_unpack(device const BlkQ3K* b, ushort stripe,
                         thread StripeQ3& cache, thread half4x4& values) {
    const ushort part = (stripe / 2) & 3;
    const ushort off = (stripe & 1) * 16;
    if (stripe < 2) cache.high = dense_load16(b->hmask + off);
    if (part == 0) cache.low = dense_load16(b->qs + (stripe / 8) * 32 + off);
    const short lo = (b->scales[stripe % 8] >> ((stripe / 8) * 4)) & 15;
    const short hi = (b->scales[8 + stripe % 4] >> ((stripe / 4) * 2)) & 3;
    const float d = float(b->d) * float((lo | (hi << 4)) - 32);
    const uint4 q = ((cache.low >> (2 * part)) & 0x03030303u)
                  | (((cache.high >> (stripe / 2)) & 0x01010101u) << 2);
    for (ushort i = 0; i < 4; ++i) values[i] = half4(d * unpack_u8x4(q[i], 4.h));
}

// For 3..16 prompt rows, read each quantized stripe once and keep the
// activation in registers. Accumulate in FP32, including the dequantization.
// The 64-channel partition follows ggml's Metal mul_mv_mma reduction (MIT).
template<bool StageHalf> struct ShortQ4K { BlkQ4K block; };

template<bool StageHalf>
inline float4x4 short_stripe(device const ShortQ4K<StageHalf>* w, uint k) {
    device const BlkQ4K* block = &w[k / 16].block;
    const ushort stripe = k % 16;
    const uint4 header = *(device const uint4*)block;
    const uint4 data = ((device const uint4*)block->qs)[(stripe / 4) * 2 + (stripe & 1)];
    return dense_q4_values<StageHalf>(header, data, stripe);
}

inline float4x4 short_stripe(device const BlkQ5K* w, uint k) {
    device const BlkQ5K* block = w + k / 16;
    const ushort stripe = k % 16;
    const uint4 header = *(device const uint4*)block;
    const uint4 low = ((device const uint4*)block->qs)[(stripe / 4) * 2 + (stripe & 1)];
    const uint4 high = ((device const uint4*)block->qh)[stripe & 1];
    return dense_q5_values(header, low, high, stripe);
}

inline float4x4 short_stripe(device const BlkQ6K* w, uint k) {
    device const BlkQ6K* block = w + k / 16;
    const ushort stripe = k % 16;
    const ushort off = (stripe & 1) * 16;
    const uint4 lo = dense_load16(block->ql + (stripe / 8) * 64 + 32 * ((stripe / 2) & 1) + off);
    const uint4 hi = dense_load16(block->qh + (stripe / 8) * 32 + off);
    return dense_q6_values(block, lo, hi, stripe);
}

inline float4x4 short_stripe(device const BlkQ8_0* w, uint k) {
    device const BlkQ8_0* block = w + k / 2;
    device const packed_char4* data = (device const packed_char4*)block->qs + (k % 2) * 4;
    float4x4 result;
    for (ushort i = 0; i < 4; ++i) result[i] = float(block->d) * float4(data[i]);
    return result;
}

inline float4x4 short_stripe(device const float* w, uint k) {
    return *(device const float4x4*)(w + k * 16);
}

// Each lane owns two adjacent columns in an 8x8 SIMD matrix.
inline ushort short_row(ushort lane) { return ((lane >> 2) & 4) | ((lane >> 1) & 3); }
inline ushort short_pair(ushort lane) { return ((lane >> 1) & 4) | (lane & 1) * 2; }

template<typename Block, ushort B, bool Gate, ushort A = 2, bool Gelu = false>
inline void short_tile(threadgroup float* sum, device const uchar* w, device const uchar* up,
                       device const float* x, device float* y, uint ni, uint no, uint m,
                       uint bytes, uint2 group, ushort tid, ushort sg, ushort groups = 16) {
    // Each SIMD group accumulates A weight tiles by B activation
    // tiles. A gate uses half of its weight tiles for the up branch.
    const ushort S = groups;
    constexpr ushort N = Gate ? A / 2 : A;
    const uint first = group.x * 8 * N;
    const uint start = group.y * 8 * B;
    if (first >= no || start >= m) return;
    const ushort lane = tid % 32;
    const ushort i = short_row(lane);
    const ushort j = short_pair(lane);
    device const Block* weights[A];
    for (ushort a = 0; a < A; ++a) {
        const uint row = min(first + (a % N) * 8 + i, no - 1);
        weights[a] = (device const Block*)((a < N ? w : up) + (ulong)bytes * row);
    }
    device const float4* inputs[B][2];
    for (ushort b = 0; b < B; ++b) {
        for (ushort e = 0; e < 2; ++e) {
            const uint row = min(start + b * 8 + j + e, m - 1);
            inputs[b][e] = (device const float4*)(x + (ulong)row * ni) + i * 2;
        }
    }
    simdgroup_float8x8 acc[A * B];
    for (ushort z = 0; z < A * B; ++z) acc[z] = make_filled_simdgroup_matrix<float,8>(0.f);
    for (uint tile = sg; tile < ni / 64; tile += S) {
        float4 activation[B][2][2];
        #pragma clang loop unroll(full)
        for (ushort b = 0; b < B; ++b)
            for (ushort e = 0; e < 2; ++e)
                for (ushort r = 0; r < 2; ++r)
                    activation[b][e][r] = inputs[b][e][16 * tile + r];
        #pragma clang loop unroll(full)
        for (ushort a = 0; a < A; ++a) {
            float4x4 q = short_stripe(weights[a], 4 * tile + j / 2);
            #pragma clang loop unroll(full)
            for (ushort r = 0; r < 8; ++r) {
                simdgroup_float8x8 l;
                l.thread_elements()[0] = q[r / 4][r % 4];
                l.thread_elements()[1] = q[2 + r / 4][r % 4];
                #pragma clang loop unroll(full)
                for (ushort b = 0; b < B; ++b) {
                    simdgroup_float8x8 right;
                    right.thread_elements()[0] = activation[b][0][r / 4][r % 4];
                    right.thread_elements()[1] = activation[b][1][r / 4][r % 4];
                    simdgroup_multiply_accumulate(acc[b * A + a], l, right, acc[b * A + a]);
                }
            }
        }
    }
    if (A == 4) {
        // One 8-token tile leaves room for two gate/up pairs. Keep the
        // two tokens owned by each lane together through the K reduction.
        // The caller provides 16 * 4 * 32 aligned float2 slots.
        threadgroup float2* pairs = (threadgroup float2*)sum;
        for (ushort z = 0; z < A; ++z) {
            pairs[(sg * A + z) * 32 + lane] =
                float2(acc[z].thread_elements()[0], acc[z].thread_elements()[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint channel = first + sg * 8 + i;
        const uint token = start + j;
        if (sg >= N || channel >= no || token >= m) return;
        float2 gate = 0.f, other = 0.f;
        for (ushort g = 0; g < S; ++g) {
            const ushort off = (g * A + sg) * 32 + lane;
            gate += pairs[off];
            other += pairs[off + N * 32];
        }
        const float2 result = (gate / (1.f + exp(-gate))) * other;
        y[(ulong)token * no + channel] = result.x;
        if (token + 1 < m) y[(ulong)(token + 1) * no + channel] = result.y;
        return;
    }
    // Store both elements per lane, then combine the partial sums in K order.
    for (ushort z = 0; z < A * B; ++z) {
        const uint off = (sg * A * B + z) * 64 + lane * 2;
        sum[off] = acc[z].thread_elements()[0];
        sum[off + 1] = acc[z].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort o = tid; o < N * B * 64; o += S * 32) {
        const ushort pair = (o % 64) / 2;
        const uint channel = first + 8 * ((o / 64) % N) + short_row(pair);
        const uint token = start + 8 * (o / (64 * N)) + short_pair(pair) + (o & 1);
        if (channel >= no || token >= m) continue;
        const ushort offset = (o / (64 * N)) * A * 64 + o % (64 * N);
        float a = 0.f, b = 0.f;
        for (ushort g = 0; g < S; ++g) {
            a += sum[offset + g * (A * B * 64)];
            if (Gate) b += sum[offset + g * (A * B * 64) + N * 64];
        }
        y[(ulong)token * no + channel] = Gelu ? gemma_product(a, b) :
                                         Gate ? (a / (1.f + exp(-a))) * b : a;
    }
}

#define DENSE_BINDINGS(Input, Output) \
    device const uchar* w [[buffer(0)]], \
    device const Input* xin [[buffer(1)]], \
    device Output* y [[buffer(2)]], \
    constant uint& n_in [[buffer(3)]], \
    constant uint& n_out [[buffer(4)]], \
    constant ulong& w_off [[buffer(5)]], \
    constant uint& m [[buffer(6)]]
#define DENSE_UP \
    device const uchar* up [[buffer(7)]], \
    constant ulong& u_off [[buffer(8)]]
#define DENSE_GROUP \
    uint2 tgpig [[threadgroup_position_in_grid]], \
    ushort tiitg [[thread_index_in_threadgroup]], \
    ushort sgitg [[simdgroup_index_in_threadgroup]]

template<typename Block, bool Gate, bool Gelu = false>
inline void short_projection(threadgroup float* partial, device const uchar* w, device const uchar* up,
                             device const float* x, device float* y, uint ni, uint no, uint m,
                             uint bytes, uint2 group, ushort tid, ushort sg, ushort groups = 16) {
    if (m <= 8) {
        short_tile<Block, 1, Gate, 2, Gelu>(partial, w, up, x, y, ni, no, m, bytes, group, tid, sg, groups);
    } else {
        short_tile<Block, 2, Gate, 2, Gelu>(partial, w, up, x, y, ni, no, m, bytes, group, tid, sg, groups);
    }
}

// Q8_0 has exactly 32 consecutive values per scale. Read the four
// 8-wide MMA operands straight into the SIMD group's registers. Keeping
// the K order of mmllp_q8_0 makes the projections bit-identical, while
// the smaller tiles keep more groups busy on short prompts.
template<bool Gate, ushort B>
inline void q8_register_tile(
    device const uchar* weights, device const uchar* up,
    device const float* x, device float* y, uint ni, uint no, uint m,
    uint2 group, ushort tid, ushort sg) {
    constexpr ushort A = Gate ? 4 : 2;
    const ushort i = short_row(tid % 32);
    const ushort j = short_pair(tid % 32);
    const uint first = group.x * 64 + sg * 16;
    const uint start = group.y * B * 8;
    if (first >= no || start >= m) return;

    device const BlkQ8_0* w[A];
    for (ushort a = 0; a < A; ++a) {
        const uint col = min(first + (a % 2) * 8 + i, no - 1);
        w[a] = (device const BlkQ8_0*)(a < 2 ? weights : up) + (ulong)col * (ni / 32);
    }
    simdgroup_float8x8 acc[A * B];
    for (ushort t = 0; t < A * B; ++t) acc[t] = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (uint k = 0; k < ni / 32; ++k) {
        half4 vals[B][2];
        #pragma clang loop unroll(full)
        for (ushort b = 0; b < B; ++b) {
            for (ushort e = 0; e < 2; ++e) {
                const uint row = min(start + b * 8 + j + e, m - 1);
                device const float* src = x + (ulong)row * ni + k * 32 + i;
                vals[b][e] = half4(src[0], src[8], src[16], src[24]);
            }
        }
        #pragma clang loop unroll(full)
        for (ushort a = 0; a < A; ++a) {
            device const BlkQ8_0* block = w[a] + k;
            const half scale = block->d;
            half2 q[4];
            #pragma clang loop unroll(full)
            for (ushort t = 0; t < 4; ++t) {
                q[t] = half2(*(device const char2*)(block->qs + j + 8 * t)) * scale;
            }
            #pragma clang loop unroll(full)
            for (ushort t = 0; t < 4; ++t) {
                simdgroup_half8x8 left;
                left.thread_elements()[0] = q[t].x;
                left.thread_elements()[1] = q[t].y;
                #pragma clang loop unroll(full)
                for (ushort b = 0; b < B; ++b) {
                    simdgroup_half8x8 right;
                    right.thread_elements()[0] = vals[b][0][t];
                    right.thread_elements()[1] = vals[b][1][t];
                    simdgroup_multiply_accumulate(acc[b * A + a], left, right, acc[b * A + a]);
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort b = 0; b < B; ++b) {
        for (ushort a = 0; a < 2; ++a) {
            const uint col = first + a * 8 + i;
            for (ushort e = 0; e < 2; ++e) {
                const uint row = start + b * 8 + j + e;
                if (col < no && row < m) {
                    float v = acc[b * A + a].thread_elements()[e];
                    if (Gate) v = (v / (1.f + exp(-v))) * acc[b * A + a + 2].thread_elements()[e];
                    y[(ulong)row * no + col] = v;
                }
            }
        }
    }
}

template<bool Gate>
inline void q8_register_projection(
    device const uchar* weights, device const uchar* up,
    device const float* x, device float* y, uint ni, uint no, uint m,
    uint2 group, ushort tid, ushort sg) {
    if (m <= 24) {
        q8_register_tile<Gate, 1>(weights, up, x, y, ni, no, m, group, tid, sg);
    } else {
        q8_register_tile<Gate, 2>(weights, up, x, y, ni, no, m, group, tid, sg);
    }
}

kernel void mm_register_q8_0(DENSE_BINDINGS(float, float), DENSE_GROUP) {
    q8_register_projection<false>(w + w_off, w, xin, y, n_in, n_out, m, tgpig, tiitg, sgitg);
}

kernel void mm_register_gate_up_q8_0(DENSE_BINDINGS(float, float), DENSE_UP, DENSE_GROUP) {
    q8_register_projection<true>(w + w_off, up + u_off, xin, y, n_in, n_out, m, tgpig, tiitg, sgitg);
}

// Keep each Q8_0 scale out of the inner matrix product. Accumulate
// signed bytes into one float tile per block, scale the 32-term dot
// once, and fold 16 partials in the same order as short_tile.
template<bool Gate, bool Gelu = false>
inline void q8_short_blocks(threadgroup float2* sums, device const uchar* w, device const uchar* up,
                            device const float* x, device float* y, uint ni, uint no, uint m,
                            uint2 group, ushort tid, ushort sg) {
    constexpr ushort S = 16, N = Gate ? 1 : 2;
    uint first = group.x * 8 * N;
    uint start = group.y * 8;
    if (first >= no || start >= m) return;
    ushort lane = tid % 32;
    ushort row = short_row(lane);
    ushort pair = short_pair(lane);
    uint nb = ni / 32;
    device const BlkQ8_0* banks[2];
    device const float* token[2];
    for (ushort a = 0; a < 2; ++a) {
        const uint c = min(first + (a % N) * 8 + row, no - 1);
        banks[a] = (device const BlkQ8_0*)(a < N ? w : up) + (ulong)c * nb;
        token[a] = x + (ulong)min(start + pair + a, m - 1) * ni + (row / 2) * 8 + (row % 2) * 2;
    }
    float2 acc[2] = {};
    for (uint k = sg; k < nb; k += S) {
        float4 values[2];
        for (ushort t = 0; t < 2; ++t) {
            device const float2* px = (device const float2*)(token[t] + k * 32);
            values[t] = float4(px[0], px[2]);
        }
        #pragma clang loop unroll(full)
        for (ushort a = 0; a < 2; ++a) {
            device const BlkQ8_0* block = banks[a] + k;
            device const char2* codes = (device const char2*)(block->qs + pair * 4);
            simdgroup_float8x8 dot32 = make_filled_simdgroup_matrix<float,8>(0.f);
            #pragma clang loop unroll(full)
            for (ushort r = 0; r < 4; ++r) {
                simdgroup_float8x8 l, rhs;
                l.thread_elements()[0] = float(codes[(r / 2) * 2][r % 2]);
                l.thread_elements()[1] = float(codes[(r / 2) * 2 + 1][r % 2]);
                rhs.thread_elements()[0] = values[0][r];
                rhs.thread_elements()[1] = values[1][r];
                simdgroup_multiply_accumulate(dot32, l, rhs, dot32);
            }
            float2 partial(dot32.thread_elements()[0], dot32.thread_elements()[1]);
            acc[a] = fma(float2(block->d), partial, acc[a]);
        }
    }
    sums[sg * 64 + lane] = acc[0];
    sums[sg * 64 + lane + 32] = acc[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint c = first + sg * 8 + row;
    uint t = start + pair;
    if (sg >= N || c >= no || t >= m) return;
    float2 val = 0.f, other = 0.f;
    for (ushort g = 0; g < S; ++g) {
        ushort base = g * 64 + sg * 32 + lane;
        val += sums[base];
        if (Gate) other += sums[base + 32];
    }
    if (Gelu) val = float2(gemma_product(val.x, other.x), gemma_product(val.y, other.y));
    else if (Gate) val = (val / (1.f + exp(-val))) * other;
    y[(ulong)t * no + c] = val.x;
    if (t + 1 < m) y[(ulong)(t + 1) * no + c] = val.y;
}
kernel void short_q8_block(DENSE_BINDINGS(float, float), DENSE_GROUP) {
    threadgroup float2 sums[16 * 64];
    q8_short_blocks<false>(sums, w + w_off, w, xin, y, n_in, n_out, m, tgpig, tiitg, sgitg);
}
template<bool Gelu>
kernel void q8_short_pair(DENSE_BINDINGS(float, float), DENSE_UP, DENSE_GROUP) {
    threadgroup float2 sums[16 * 64];
    q8_short_blocks<true, Gelu>(sums, w + w_off, up + u_off, xin, y, n_in, n_out, m, tgpig, tiitg, sgitg);
}
using q8_short_pair_t = decltype(q8_short_pair<false>);
template [[host_name("short_q8_block_swiglu")]] kernel q8_short_pair_t q8_short_pair<false>;
template [[host_name("short_q8_block_geglu")]] kernel q8_short_pair_t q8_short_pair<true>;

// Two rows share the dequantized weights. Within each SIMD group,
// groups of 8 or 16 lanes reduce four consecutive inputs per step.
template<bool Gate>
inline void q5_pair(device const uchar* w, device const uchar* up,
                    device const float* x, device float* y,
                    uint ni, uint no, uint tid) {
    const ushort width = ni % 256 == 0 ? 16 : 8;
    const uint row = tid / width;
    const ushort lane = tid % width;
    if (row >= no) return;
    const uint blocks = ni / 32;
    const ushort part = lane % 8;
    const ushort off = 4 * (part % 4);
    constexpr ushort rows = Gate ? 2 : 1;
    float2 acc[rows] = {};
    #pragma clang loop unroll_count(4)
    for (uint b = lane / 8; b < blocks; b += width / 8) {
        device const float4* src = (device const float4*)(x + 32 * b) + part;
        const float4 a = src[0], c = src[ni / 4];
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < rows; ++i) {
            device const uchar* p = (i ? up : w) + ((ulong)row * blocks + b) * 22;
            uint bits = load_nibble_word(p + 6 + off) >> (part >= 4 ? 4 : 0);
            uint high = load_nibble_word(p + 2) >> (4 * part);
            float4 v = unpack_q5_0(bits, high) * half_at(p);
            acc[i] += float2(dot(v, a), dot(v, c));
        }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < rows; ++i) {
        if (width == 16) acc[i] += simd_shuffle_down(acc[i], 8);
        acc[i] += simd_shuffle_down(acc[i], 4);
        acc[i] += simd_shuffle_down(acc[i], 2);
        acc[i] += simd_shuffle_down(acc[i], 1);
    }
    if (lane == 0) {
        y[row] = Gate ? gemma_product(acc[0].x, acc[rows - 1].x) : acc[0].x;
        y[no + row] = Gate ? gemma_product(acc[0].y, acc[rows - 1].y) : acc[0].y;
    }
}

kernel void short_pair_q5_0(DENSE_BINDINGS(float, float), uint tid [[thread_position_in_grid]]) {
    q5_pair<false>(w + w_off, w, xin, y, n_in, n_out, tid);
}

kernel void short_pair_geglu_q5_0(DENSE_BINDINGS(float, float), DENSE_UP, uint tid [[thread_position_in_grid]]) {
    q5_pair<true>(w + w_off, up + u_off, xin, y, n_in, n_out, tid);
}

// Two prompt tokens still favor independent Q4_K matvecs. Four
// SIMD groups cover eight outputs of one token, including a short tail.
kernel void short_pair_q4_k(DENSE_BINDINGS(float, float), DENSE_GROUP) {
    const uint first = tgpig.x * 8 + sgitg * 2;
    if (first >= n_out || tgpig.y >= m) return;
    const uint nb = n_in / 256;
    device const uchar* row = w + w_off + (ulong)first * nb * 144;
    device const float* input = xin + (ulong)tgpig.y * n_in;
    device float* dst = y + (ulong)tgpig.y * n_out + first;
    dot_projection_q4_k(row, nb, 2, min(2u, n_out - first), input, input, false, dst, tiitg % 32);
}

// Keep a common row stride and reduction for standalone projections
// and the gate/up pair, including partial groups of output channels.
template<typename Block, ushort Values>
kernel void short_mm(DENSE_BINDINGS(float, float), DENSE_GROUP, ushort groups [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[16 * 2 * 2 * 64];
    short_projection<Block, false>(partial, w + w_off, w + w_off, xin, y,
        n_in, n_out, m, (n_in / Values) * sizeof(Block), tgpig, tiitg, sgitg, groups);
}

template<typename Block, ushort Values, bool Gelu = false>
kernel void short_gate_up(DENSE_BINDINGS(float, float), DENSE_UP, DENSE_GROUP, ushort groups [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[16 * 2 * 2 * 64];
    short_projection<Block, true, Gelu>(partial, w + w_off, up + u_off, xin, y,
        n_in, n_out, m, (n_in / Values) * sizeof(Block), tgpig, tiitg, sgitg, groups);
}

kernel void short_gate_up_q4_k_wide(DENSE_BINDINGS(float, float), DENSE_UP, DENSE_GROUP) {
    threadgroup float2 partial[16 * 4 * 32];
    short_tile<ShortQ4K<true>, 1, true, 4>((threadgroup float*)partial, w + w_off, up + u_off,
        xin, y, n_in, n_out, m, (n_in / 256) * sizeof(BlkQ4K), tgpig, tiitg, sgitg);
}

using short_mm_t = decltype(short_mm<ShortQ4K<false>, 256>);
template [[host_name("short_mm_f32")]] kernel short_mm_t short_mm<float, 1>;
template [[host_name("short_mm_q4_k")]] kernel short_mm_t short_mm<ShortQ4K<false>, 256>;
template [[host_name("short_mm_q4_k_prompt")]] kernel short_mm_t short_mm<ShortQ4K<true>, 256>;
template [[host_name("short_mm_q5_k")]] kernel short_mm_t short_mm<BlkQ5K, 256>;
template [[host_name("short_mm_q6_k")]] kernel short_mm_t short_mm<BlkQ6K, 256>;
template [[host_name("short_mm_iq4_nl")]] kernel short_mm_t short_mm<BlkIQ4NL, 32>;
template [[host_name("short_mm_q5_0")]] kernel short_mm_t short_mm<BlkQ5_0, 32>;
template [[host_name("short_mm_q2_k")]] kernel short_mm_t short_mm<BlkQ2K, 256>;
template [[host_name("short_mm_q3_k")]] kernel short_mm_t short_mm<BlkQ3K, 256>;
template [[host_name("short_mm_q8_0")]] kernel short_mm_t short_mm<BlkQ8_0, 32>;

using short_gate_up_t = decltype(short_gate_up<ShortQ4K<false>, 256>);
template [[host_name("short_gate_up_q4_k")]] kernel short_gate_up_t short_gate_up<ShortQ4K<false>, 256>;
template [[host_name("short_geglu_q4_k")]] kernel short_gate_up_t short_gate_up<ShortQ4K<false>, 256, true>;
template [[host_name("short_geglu_q4_k_prompt")]] kernel short_gate_up_t short_gate_up<ShortQ4K<true>, 256, true>;
template [[host_name("short_gate_up_q4_k_prompt")]] kernel short_gate_up_t short_gate_up<ShortQ4K<true>, 256>;
template [[host_name("short_gate_up_q5_k")]] kernel short_gate_up_t short_gate_up<BlkQ5K, 256>;
template [[host_name("short_gate_up_q6_k")]] kernel short_gate_up_t short_gate_up<BlkQ6K, 256>;
template [[host_name("short_geglu_q6_k")]] kernel short_gate_up_t short_gate_up<BlkQ6K, 256, true>;
template [[host_name("short_geglu_q8_0")]] kernel short_gate_up_t short_gate_up<BlkQ8_0, 32, true>;
template [[host_name("short_gate_up_iq4_nl")]] kernel short_gate_up_t short_gate_up<BlkIQ4NL, 32>;
template [[host_name("short_gate_up_q5_0")]] kernel short_gate_up_t short_gate_up<BlkQ5_0, 32>;
template [[host_name("short_geglu_q5_0")]] kernel short_gate_up_t short_gate_up<BlkQ5_0, 32, true>;
template [[host_name("short_gate_up_q2_k")]] kernel short_gate_up_t short_gate_up<BlkQ2K, 256>;
template [[host_name("short_gate_up_q3_k")]] kernel short_gate_up_t short_gate_up<BlkQ3K, 256>;
template [[host_name("short_gate_up_q8_0")]] kernel short_gate_up_t short_gate_up<BlkQ8_0, 32>;

// Stage consecutive eight-value rows. MMA reads the weight matrix
// directly and transposes the activation tile and final store.
inline half2x4 dense_load_x(device const float* x) {
    return half2x4(*(device const float2x4*)x);
}
inline half2x4 dense_load_x(device const half* x) {
    return *(device const half2x4*)x;
}

template<ushort Rows, typename Block, typename Cache, typename Input>
inline void dense_stage(threadgroup half* tile, device const Block* w,
                        device const Input* x, uint k, ushort tid, thread Cache& cache) {
    const uint stripe = 2 * k + (tid & 1);
    half4x4 a;
    constexpr uint stripes = DenseBlock<Block>::values / 16;
    dense_unpack(w + stripe / stripes, stripe % stripes, cache, a);
    const ushort dst = 8 * (tid / 2) + 1024 * (tid & 1);
    *(threadgroup half2x4*)(tile + dst) = half2x4(a[0], a[1]);
    *(threadgroup half2x4*)(tile + dst + 512) = half2x4(a[2], a[3]);
    constexpr ushort parts = 128 / Rows;
    // Each thread loads either one or two groups of eight channels.
    constexpr ushort values_per_thread = 32 / parts;
    const ushort index = 8 * (tid / parts) + Rows * values_per_thread * (tid % parts);
    *(threadgroup half2x4*)(tile + 2048 + index) = dense_load_x(x + k * 32);
    if (Rows == 64) {
        *(threadgroup half2x4*)(tile + 2048 + index + 512) = dense_load_x(x + k * 32 + 8);
    }
}

// Unroll both elements so the accumulators stay in registers.
template<bool Gelu = false>
inline void gate_product(thread simdgroup_float8x8& gate, thread simdgroup_float8x8& up) {
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 2; ++i) {
        const float g = gate.thread_elements()[i];
        const float u = up.thread_elements()[i];
        gate.thread_elements()[i] = Gelu ? gemma_product(g, u) : (g / (1.0f + exp(-g))) * u;
    }
}

inline void dense_store(device float* dst, uint stride, thread simdgroup_float8x8& values) {
    simdgroup_store(values, dst, stride, 0, true);
}

// The next projection stages activations in half. Convert each product
// once, before the store, so every down-projection tile can load it directly.
inline void dense_store(device half* dst, uint stride, thread simdgroup_float8x8& values) {
    simdgroup_half8x8 packed;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 2; ++i) packed.thread_elements()[i] = half(values.thread_elements()[i]);
    simdgroup_store(packed, dst, stride, 0, true);
}

template<typename Block, typename Cache, bool Gate, ushort Rows, bool Gelu = false, typename Input, typename Output>
inline void dense_tile(
    device const uchar* weights, device const Input* x, device Output* y,
    uint n_in, uint n_out, uint m, device const uchar* up, uint2 group,
    ushort tid, ushort sg, threadgroup half* scratch, uint steps = 0)
{
    constexpr ushort columns = Gate ? 32 : 64;
    // For a partial 32-row tile, all four SIMD groups span the live
    // tokens. Keep the same coalesced loads and row stride but skip
    // every 8-row matrix multiply that would produce only padding.
    constexpr ushort staged = Rows <= 32 ? 32 : 64;
    constexpr ushort parts = 128 / staged;
    constexpr ushort groups_x = Rows < 32 ? 4 : 2;
    constexpr ushort tiles_x = 8 / groups_x;
    constexpr ushort tiles_y = Rows < 32 ? Rows / 8 : Rows / 16;
    constexpr ushort span = 2048 + staged * 32;
    const uint col = group.x * columns;
    const uint row = group.y * staged;
    const ushort nr = min(uint(Rows), m - row);
    const ushort nc = min(uint(columns), n_out - col);
    // Interleave equal-sized gate and up strips in each SIMD group.
    constexpr ushort strip = 4 * tiles_x;
    const ushort wr = tid / 2;
    const ushort wi = Gate ? ((wr % strip) + (wr / (2 * strip)) * strip) : wr;
    device const uchar* src = (Gate && (wr & strip)) ? up : weights;
    device const Block* w = (device const Block*)src + (ulong)(col + min(wi, ushort(nc - 1))) * (n_in / DenseBlock<Block>::values);
    x += (ulong)(row + min(ushort(tid / parts), ushort(nr - 1))) * n_in + (32 / parts) * (tid % parts);

    simdgroup_float8x8 mc[tiles_x * tiles_y];
    for (ushort i = 0; i < tiles_x * tiles_y; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    // Each stage holds 64 x 32 weights and staged x 32 activations.
    // Only the swap needs a threadgroup barrier, so staging can overlap MMA.
    Cache cache;
    dense_stage<staged>(scratch, w, x, 0, tid, cache);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint limit = steps ? steps : n_in / 32;
    #pragma clang loop unroll_count(2)
    for (uint k = 0; k < limit; ++k) {
        if (k + 1 < limit) dense_stage<staged>(scratch + (1 - (k & 1)) * span, w, x, k + 1, tid, cache);
        threadgroup const half* current = scratch + (k & 1) * span;
        threadgroup const half* a = current + 64 * tiles_x * (sg % groups_x);
        threadgroup const half* b = current + 2048 + 64 * tiles_y * (sg / groups_x);
        #pragma clang loop unroll(full)
        for (ushort step = 0; step < 4; ++step) {
            simdgroup_half8x8 ma[tiles_x], mb[tiles_y];
            simdgroup_barrier(mem_flags::mem_none);
            for (ushort i = 0; i < tiles_x; ++i) simdgroup_load(ma[i], a + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (ushort i = 0; i < tiles_y; ++i) simdgroup_load(mb[i], b + 64 * i, 8, 0, true);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < tiles_x * tiles_y; ++i) {
                simdgroup_multiply_accumulate(mc[i], ma[i % tiles_x], mb[i / tiles_x], mc[i]);
            }
            a += 512;
            b += 8 * staged;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    constexpr ushort tiles = Gate ? tiles_x / 2 : tiles_x;
    const ushort c0 = 8 * tiles * (sg % groups_x);
    const ushort r0 = 8 * tiles_y * (sg / groups_x);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tiles_y * tiles; ++i) {
        const ushort z = (i / tiles) * tiles_x + i % tiles;
        if (Gate) gate_product<Gelu>(mc[z], mc[z + tiles]);
        const ushort c = c0 + 8 * (i % tiles);
        const ushort r = r0 + 8 * (i / tiles);
        if (c + 8 <= nc && r + 8 <= nr) {
            dense_store(y + col + c + (ulong)(row + r) * n_out, n_out, mc[z]);
        } else {
            // Each lane owns a channel and two consecutive tokens. Tail
            // stores need no staging or synchronization with other groups.
            const ushort channel = c + short_row(tid % 32);
            for (ushort e = 0; e < 2; ++e) {
                const ushort token = r + short_pair(tid % 32) + e;
                if (channel < nc && token < nr) {
                    y[(ulong)(row + token) * n_out + col + channel] = Output(mc[z].thread_elements()[e]);
                }
            }
        }
    }
}

template<typename Block, typename Cache, bool Gate, bool Gelu = false, typename Input, typename Output>
inline void dense_projection(
    device const uchar* weights, device const Input* x, device Output* y,
    uint n_in, uint n_out, uint m, device const uchar* up, uint2 group,
    ushort tid, ushort sg, threadgroup half* scratch, uint steps = 0)
{
    const uint remaining = m - 32 * group.y;
    if (remaining <= 8) {
        dense_tile<Block, Cache, Gate, 8, Gelu>(weights, x, y, n_in, n_out, m, up, group, tid, sg, scratch, steps);
    } else if (remaining <= 16) {
        dense_tile<Block, Cache, Gate, 16, Gelu>(weights, x, y, n_in, n_out, m, up, group, tid, sg, scratch, steps);
    } else if (remaining <= 24) {
        dense_tile<Block, Cache, Gate, 24, Gelu>(weights, x, y, n_in, n_out, m, up, group, tid, sg, scratch, steps);
    } else {
        dense_tile<Block, Cache, Gate, 32, Gelu>(weights, x, y, n_in, n_out, m, up, group, tid, sg, scratch, steps);
    }
}

// A short projection with 4096 outputs has only 64 threadgroups. Split
// the reduction across the grid's z dimension at superblock boundaries.
// The row strides still describe the original, unpartitioned matrices.
template<typename Block, typename Cache>
kernel void dense_split_k(
    DENSE_BINDINGS(float, float),
    uint3 group [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float scratch[3072];
    const uint blocks = n_in / 256;
    const uint first = blocks * group.z / grid.z;
    const uint end = blocks * (group.z + 1) / grid.z;
    dense_projection<Block, Cache, false>(
        w + w_off + first * (256 / DenseBlock<Block>::values) * sizeof(Block), xin + 256 * first,
        y + (ulong)group.z * m * n_out, n_in, n_out, m, w, group.xy, tid, sg,
        (threadgroup half*)scratch, (end - first) * 8);
}

using dense_split_t = decltype(dense_split_k<BlkQ4K, DenseQ4>);
template [[host_name("dense_split_q4_k")]] kernel dense_split_t dense_split_k<BlkQ4K, DenseQ4>;
template [[host_name("dense_split_iq4_nl")]] kernel dense_split_t dense_split_k<BlkIQ4NL, DenseIQ>;
template [[host_name("dense_split_q2_k")]] kernel dense_split_t dense_split_k<BlkQ2K, StripeQ2>;
template [[host_name("dense_split_q3_k")]] kernel dense_split_t dense_split_k<BlkQ3K, StripeQ3>;
template [[host_name("dense_split_q5_k")]] kernel dense_split_t dense_split_k<BlkQ5K, DenseQ5>;
template [[host_name("dense_split_q6_k")]] kernel dense_split_t dense_split_k<BlkQ6K, DenseQ6>;

// Each thread writes only the first slice of its own output columns.
kernel void dense_sum_parts(
    device float4* values [[buffer(0)]],
    constant uint& stride [[buffer(1)]],
    constant uint& parts [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= stride) return;
    float4 sum = values[i];
    for (uint z = 1; z < parts; ++z) sum += values[z * stride + i];
    values[i] = sum;
}

// Dense FFN only. A 64-token group reuses dequantized weights across
// four activation tiles per SIMD group. A short tail needs only two.
// Keep the grid stride at 64 for the half-precision FFN. At the end
// of the grid stage only 32 rows if they suffice. Otherwise keep the
// 64-row staging layout but skip the last 16 rows of MMA when possible.
template<typename Block, typename Cache, bool Gate, bool Gelu = false, typename Input, typename Output>
inline void dense_ffn_projection(
    device const uchar* weights, device const Input* x, device Output* y,
    uint n_in, uint n_out, uint m, device const uchar* up, uint2 group,
    ushort tid, ushort sg, threadgroup half* scratch)
{
    const uint remaining = m - 64 * group.y;
    if (remaining <= 32) {
        group.y *= 2;
        dense_projection<Block, Cache, Gate, Gelu>(weights, x, y, n_in, n_out, m, up, group, tid, sg, scratch);
    } else if (remaining <= 48) {
        dense_tile<Block, Cache, Gate, 48, Gelu>(weights, x, y, n_in, n_out, m, up, group, tid, sg, scratch);
    } else {
        dense_tile<Block, Cache, Gate, 64, Gelu>(weights, x, y, n_in, n_out, m, up, group, tid, sg, scratch);
    }
}

template<typename Block, typename Cache, bool Gelu = false>
kernel void dense_gate_up(DENSE_BINDINGS(float, float), DENSE_UP, DENSE_GROUP) {
    threadgroup float scratch[3072];
    dense_projection<Block, Cache, true, Gelu>(
        w + w_off, xin, y, n_in, n_out, m, up + u_off, tgpig, tiitg, sgitg, (threadgroup half*)scratch);
}

using dense_gate_up_t = decltype(dense_gate_up<BlkQ4K, DenseQ4>);
template [[host_name("mmllp_gate_up_q4_k")]] kernel dense_gate_up_t dense_gate_up<BlkQ4K, DenseQ4>;
template [[host_name("mmllp_gate_up_iq4_nl")]] kernel dense_gate_up_t dense_gate_up<BlkIQ4NL, DenseIQ>;
template [[host_name("mmllp_geglu_gate_up_q5_0")]] kernel dense_gate_up_t dense_gate_up<BlkQ5_0, DenseQ50, true>;
template [[host_name("mmllp_gate_up_q2_k")]] kernel dense_gate_up_t dense_gate_up<BlkQ2K, StripeQ2>;
template [[host_name("mmllp_gate_up_q3_k")]] kernel dense_gate_up_t dense_gate_up<BlkQ3K, StripeQ3>;
template [[host_name("mmllp_gate_up_q5_k")]] kernel dense_gate_up_t dense_gate_up<BlkQ5K, DenseQ5>;
template [[host_name("mmllp_gate_up_q6_k")]] kernel dense_gate_up_t dense_gate_up<BlkQ6K, DenseQ6>;

template<typename Block, typename Cache, bool Gelu = false>
kernel void dense_product(DENSE_BINDINGS(float, half), DENSE_UP, DENSE_GROUP) {
    threadgroup float scratch[4096];
    dense_ffn_projection<Block, Cache, true, Gelu>(
        w + w_off, xin, y, n_in, n_out, m, up + u_off, tgpig, tiitg, sgitg, (threadgroup half*)scratch);
}

using dense_product_t = decltype(dense_product<BlkQ4K, DenseQ4>);
template [[host_name("mmllp_product_q4_k")]] kernel dense_product_t dense_product<BlkQ4K, DenseQ4>;
template [[host_name("mmllp_product_iq4_nl")]] kernel dense_product_t dense_product<BlkIQ4NL, DenseIQ>;
template [[host_name("mmllp_product_q8_0")]] kernel dense_product_t dense_product<BlkQ8_0, DenseQ8>;
template [[host_name("mmllp_product_q2_k")]] kernel dense_product_t dense_product<BlkQ2K, StripeQ2>;
template [[host_name("mmllp_product_q3_k")]] kernel dense_product_t dense_product<BlkQ3K, StripeQ3>;
template [[host_name("mmllp_geglu_product_q4_k")]] kernel dense_product_t dense_product<BlkQ4K, DenseQ4, true>;
template [[host_name("mmllp_geglu_product_q5_0")]] kernel dense_product_t dense_product<BlkQ5_0, DenseQ50, true>;
template [[host_name("mmllp_product_q5_k")]] kernel dense_product_t dense_product<BlkQ5K, DenseQ5>;
template [[host_name("mmllp_product_q6_k")]] kernel dense_product_t dense_product<BlkQ6K, DenseQ6>;

template<typename Block, typename Cache>
kernel void dense_down(DENSE_BINDINGS(half, float), DENSE_GROUP) {
    threadgroup float scratch[4096];
    dense_ffn_projection<Block, Cache, false>(
        w + w_off, xin, y, n_in, n_out, m, w, tgpig, tiitg, sgitg, (threadgroup half*)scratch);
}

using dense_down_t = decltype(dense_down<BlkQ4K, DenseQ4>);
template [[host_name("mmllp_down_q4_k")]] kernel dense_down_t dense_down<BlkQ4K, DenseQ4>;
template [[host_name("mmllp_down_iq4_nl")]] kernel dense_down_t dense_down<BlkIQ4NL, DenseIQ>;
template [[host_name("mmllp_down_q8_0")]] kernel dense_down_t dense_down<BlkQ8_0, DenseQ8>;
template [[host_name("mmllp_down_q2_k")]] kernel dense_down_t dense_down<BlkQ2K, StripeQ2>;
template [[host_name("mmllp_down_q3_k")]] kernel dense_down_t dense_down<BlkQ3K, StripeQ3>;
template [[host_name("mmllp_down_q5_k")]] kernel dense_down_t dense_down<BlkQ5K, DenseQ5>;
template [[host_name("mmllp_down_q6_k")]] kernel dense_down_t dense_down<BlkQ6K, DenseQ6>;

template<typename Block, typename Cache>
kernel void dense_mm(DENSE_BINDINGS(float, float), DENSE_GROUP) {
    threadgroup float scratch[3072];
    dense_projection<Block, Cache, false>(
        w + w_off, xin, y, n_in, n_out, m, w, tgpig, tiitg, sgitg, (threadgroup half*)scratch);
}

using dense_mm_t = decltype(dense_mm<BlkQ4K, DenseQ4>);
template [[host_name("mmllp_q4_k")]] kernel dense_mm_t dense_mm<BlkQ4K, DenseQ4>;
template [[host_name("mmllp_iq4_nl")]] kernel dense_mm_t dense_mm<BlkIQ4NL, DenseIQ>;
template [[host_name("mmllp_q5_0")]] kernel dense_mm_t dense_mm<BlkQ5_0, DenseQ50>;
template [[host_name("mmllp_q2_k")]] kernel dense_mm_t dense_mm<BlkQ2K, StripeQ2>;
template [[host_name("mmllp_q3_k")]] kernel dense_mm_t dense_mm<BlkQ3K, StripeQ3>;
template [[host_name("mmllp_q5_k")]] kernel dense_mm_t dense_mm<BlkQ5K, DenseQ5>;
template [[host_name("mmllp_q6_k")]] kernel dense_mm_t dense_mm<BlkQ6K, DenseQ6>;

#define STAGE_BLOCK_2(b_arg, blk_arg) do {                            \
    const uint stage_b_ = (b_arg);                                    \
    const uint stage_blk_ = (blk_arg);                                \
    const uint b = stage_b_;                                          \
    const uint blk = stage_blk_;                                      \
        threadgroup half* sa = sab[b];                                \
        threadgroup half* sb = sa + 64 * NK;                          \
        uint chunk0 = blk * (NK / 16);                                \
        for (short c = 0; c < NK / 32; c++) {                         \
            half4x4 temp_a;                                           \
            uint cg = chunk0 + il0 * (NK / 32) + c;                   \
            dqll_q8_0(bx0 + cg / 2, (short)(cg % 2), temp_a);         \
            const short kc = il0 * (NK / 32) + c;                     \
            _Pragma("clang loop unroll(full)")                        \
            for (short i = 0; i < 16; i++) {                          \
                const short sx = 2 * kc + i / 8;                      \
                const short sy = (tiitg / 2) / 8;                     \
                const short lx = (tiitg / 2) % 8;                     \
                const short ly = i % 8;                               \
                const short ib = 8 * sx + sy;                         \
                *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4]; \
            }                                                         \
        }                                                             \
        device const float* byk = by + (ulong)blk * NK;               \
        for (short c = 0; c < NK / 32; c++) {                         \
            const short sx = tiitg % 4 + 4 * c;                       \
            const short sy = (tiitg / 4) / 8;                         \
            const short ly = (tiitg / 4) % 8;                         \
            const short ib = 4 * sx + sy;                             \
            *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =          \
                half2x4(*(device const float2x4*)(byk + 32 * c));     \
        }                                                             \
} while (0)

// Software-pipelined variant of mmll_q8_0: the same double-buffered staging
// as mmllp_q4_k, format-swapped (32-value blocks, 34 bytes each, NL=2
// 16-element chunks per block). One threadgroup barrier per K-block; the
// i+1 dequant hides behind the block-i MMA.
kernel void mmllp_q8_0(
    device const uchar* w [[buffer(0)]],
    device const float* xin [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n_in [[buffer(3)]],
    constant uint& n_out [[buffer(4)]],
    constant ulong& w_off [[buffer(5)]],
    constant uint& m [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    constexpr short NK = 32;
    threadgroup float shmem_f[3072];
    threadgroup half* sab[2] = {
        (threadgroup half*)shmem_f,
        (threadgroup half*)shmem_f + 96 * NK,
    };
    const uint r0 = tgpig.x * 64;
    const uint r1 = tgpig.y * 32;
    const short nr0 = (n_out - r0 < 64) ? (short)(n_out - r0) : 64;
    const short nr1 = (m - r1 < 32) ? (short)(m - r1) : 32;
    const short lr0 = ((short)(tiitg / 2) < nr0) ? (short)(tiitg / 2) : nr0 - 1;
    const short lr1 = ((short)(tiitg / 4) < nr1) ? (short)(tiitg / 4) : nr1 - 1;
    const short il0 = tiitg % 2;
    const ulong nb01 = (ulong)((n_in / 32) * 34);
    device const BlkQ8_0* bx0 =
        (device const BlkQ8_0*)(w + w_off + nb01 * (r0 + lr0));
    const short iy = 8 * (tiitg % 4);
    device const float* by = xin + (ulong)(r1 + lr1) * n_in + iy;
    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }
    const uint nblk = n_in / NK;
    // Dequant + stage one K-block into buffer set b.
    STAGE_BLOCK_2(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint blk = 0; blk < nblk; blk++) {
        const uint cur = blk & 1;
        if (blk + 1 < nblk) {
            // Shadow-stage the next block; its device loads overlap the MMA.
            STAGE_BLOCK_2(1 - cur, blk + 1);
        }
        threadgroup const half* sa = sab[cur];
        threadgroup const half* sb = sa + 64 * NK;
        threadgroup const half* lsma = sa + 4 * 64 * (sgitg % 2);
        threadgroup const half* lsmb = sb + 2 * 64 * (sgitg / 2);
        _Pragma("clang loop unroll(full)")
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 8; i++) {
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            }
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (r0 + 64 <= n_out && r1 + 32 <= m) {
        device float* C = y + (r0 + 32 * (sgitg & 1))
            + (ulong)(r1 + 16 * (sgitg >> 1)) * n_out;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (ulong)n_out * (i / 4),
                            n_out, 0, false);
        }
    } else {
        threadgroup float* temp_str = shmem_f + sgitg * 64;
        for (short i = 0; i < 8; i++) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(mc[i], temp_str, 8, 0, false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const short cc0 = 8 * (i % 4) + 32 * (sgitg & 1);
            const short rr0 = 8 * (i / 4) + 16 * (sgitg >> 1);
            for (short e = tiitg % 32; e < 64; e += 32) {
                const short cc = cc0 + (e % 8);
                const short rr = rr0 + (e / 8);
                if (cc < nr0 && rr < nr1) {
                    y[(ulong)(r1 + rr) * n_out + r0 + cc] = temp_str[e];
                }
            }
        }
    }
}

#define STAGE_BLOCK_3(b_arg, blk_arg) do {                            \
    const uint stage_b_ = (b_arg);                                    \
    const uint stage_blk_ = (blk_arg);                                \
    const uint b = stage_b_;                                          \
    const uint blk = stage_blk_;                                      \
        threadgroup half* sa = sab[b];                                \
        threadgroup half* sb = sa + 64 * NK;                          \
        uint chunk0 = blk * (NK / 16);                                \
        for (short c = 0; c < NK / 32; c++) {                         \
            half4x4 temp_a;                                           \
            uint cg = chunk0 + il0 * (NK / 32) + c;                   \
            dqll_q5_k(bx0 + cg / 16, (short)(cg % 16), temp_a);       \
            const short kc = il0 * (NK / 32) + c;                     \
            _Pragma("clang loop unroll(full)")                        \
            for (short i = 0; i < 16; i++) {                          \
                const short sx = 2 * kc + i / 8;                      \
                const short sy = (tiitg / 2) / 8;                     \
                const short lx = (tiitg / 2) % 8;                     \
                const short ly = i % 8;                               \
                const short ib = 8 * sx + sy;                         \
                *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4]; \
            }                                                         \
        }                                                             \
        device const float* byk = by + (ulong)blk * NK;               \
        for (short c = 0; c < NK / 32; c++) {                         \
            const short sx = tiitg % 4 + 4 * c;                       \
            const short sy = (tiitg / 4) / 8;                         \
            const short ly = (tiitg / 4) % 8;                         \
            const short ib = 4 * sx + sy;                             \
            *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =          \
                half2x4(*(device const float2x4*)(byk + 32 * c));     \
        }                                                             \
} while (0)

#define STAGE_BLOCK_Q6K(b_arg, blk_arg) do {                          \
    const uint stage_b_ = (b_arg);                                    \
    const uint stage_blk_ = (blk_arg);                                \
    const uint b = stage_b_;                                          \
    const uint blk = stage_blk_;                                      \
        threadgroup half* sa = sab[b];                                \
        threadgroup half* sb = sa + 64 * NK;                          \
        uint chunk0 = blk * (NK / 16);                                \
        for (short c = 0; c < NK / 32; c++) {                         \
            half4x4 temp_a;                                           \
            uint cg = chunk0 + il0 * (NK / 32) + c;                   \
            dqll_q6_k(bx0 + cg / 16, (short)(cg % 16), temp_a);       \
            const short kc = il0 * (NK / 32) + c;                     \
            _Pragma("clang loop unroll(full)")                        \
            for (short i = 0; i < 16; i++) {                          \
                const short sx = 2 * kc + i / 8;                      \
                const short sy = (tiitg / 2) / 8;                     \
                const short lx = (tiitg / 2) % 8;                     \
                const short ly = i % 8;                               \
                const short ib = 8 * sx + sy;                         \
                *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4]; \
            }                                                         \
        }                                                             \
        device const float* byk = by + (ulong)blk * NK;               \
        for (short c = 0; c < NK / 32; c++) {                         \
            const short sx = tiitg % 4 + 4 * c;                       \
            const short sy = (tiitg / 4) / 8;                         \
            const short ly = (tiitg / 4) % 8;                         \
            const short ib = 4 * sx + sy;                             \
            *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =          \
                half2x4(*(device const float2x4*)(byk + 32 * c));     \
        }                                                             \
} while (0)

#undef DENSE_BINDINGS
#undef DENSE_UP
#undef DENSE_GROUP

// 64-row tile variant of the LL mm: each threadgroup computes 64 out x 64
// rows, so the dequant cost and the two per-iteration barriers amortise
// over twice the FLOPs (A staging is per out-row, barriers per iteration).
// Same K-loop structure otherwise; each simdgroup owns a 32 out x 32 row
// strip (mc[16]). q4_k only - the format the 30B experts/projections use.
// Measured SLOWER than mmll_q4_k on the 30B forms (10.8 vs 11.3-11.9
// TFLOPS): fewer threadgroups loses more than the amortisation wins.
kernel void mmllr64_q4_k(
    device const uchar* w [[buffer(0)]],
    device const float* xin [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n_in [[buffer(3)]],
    constant uint& n_out [[buffer(4)]],
    constant ulong& w_off [[buffer(5)]],
    constant uint& m [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    constexpr short NK = 32;
    threadgroup float shmem_f[2048];
    threadgroup half* sa = (threadgroup half*)shmem_f;              // 64 x NK
    threadgroup half* sb = (threadgroup half*)shmem_f + 64 * NK;    // 64 x NK
    const uint r0 = tgpig.x * 64;
    const uint r1 = tgpig.y * 64;
    const short nr0 = (n_out - r0 < 64) ? (short)(n_out - r0) : 64;
    const short nr1 = (m - r1 < 64) ? (short)(m - r1) : 64;
    const short lr0 = ((short)(tiitg / 2) < nr0) ? (short)(tiitg / 2) : nr0 - 1;
    const short il0 = tiitg % 2;
    const ulong nb01 = (ulong)((n_in / 256) * 144);
    device const BlkQ4K* bx0 =
        (device const BlkQ4K*)(w + w_off + nb01 * (r0 + lr0));
    const short iy = 8 * (tiitg % 4);
    device const float* by = xin + (ulong)r1 * n_in + iy;
    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[4];
    simdgroup_float8x8 mc[16];
    for (short i = 0; i < 16; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }
    uint chunk0 = 0;
    for (uint loop_k = 0; loop_k < n_in; loop_k += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // A staging: identical to the 32-row kernel (64 out rows x NK).
        for (short c = 0; c < NK / 32; c++) {
            half4x4 temp_a;
            uint cg = chunk0 + il0 * (NK / 32) + c;
            dqll_q4_k(bx0 + cg / 16, (short)(cg % 16), temp_a);
            const short kc = il0 * (NK / 32) + c;
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 16; i++) {
                const short sx = 2 * kc + i / 8;
                const short sy = (tiitg / 2) / 8;
                const short lx = (tiitg / 2) % 8;
                const short ly = i % 8;
                const short ib = 8 * sx + sy;
                *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4];
            }
        }
        // B staging: 64 rows x NK in two 32-row passes.
        for (short rr = 0; rr < 2; rr++) {
            const short lr1 = tiitg / 4 + 32 * rr;
            if (lr1 < nr1) {
                device const float* byr = by + (ulong)lr1 * n_in;
                for (short c = 0; c < NK / 32; c++) {
                    const short sx = tiitg % 4 + 4 * c;
                    const short sy = (tiitg / 4) / 8 + 4 * rr;
                    const short ly = (tiitg / 4) % 8;
                    const short ib = 4 * sx + sy;
                    *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =
                        half2x4(*(device const float2x4*)(byr + 32 * c));
                }
            }
        }
        chunk0 += NK / 16;
        by += NK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Each simdgroup: 32 out strip x 32 row strip.
        threadgroup const half* lsma = sa + 4 * 64 * (sgitg % 2);
        threadgroup const half* lsmb = sb + 4 * 64 * (sgitg / 2);
        _Pragma("clang loop unroll(full)")
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            }
            for (short i = 0; i < 4; i++) {
                simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 16; i++) {
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            }
            lsma += 8 * 64;
            lsmb += 16 * 64;
        }
    }
    if (r0 + 64 <= n_out && r1 + 64 <= m) {
        device float* C = y + (r0 + 32 * (sgitg & 1))
            + (ulong)(r1 + 32 * (sgitg >> 1)) * n_out;
        for (short i = 0; i < 16; i++) {
            simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (ulong)n_out * (i / 4),
                            n_out, 0, false);
        }
    } else {
        threadgroup float* temp_str = shmem_f + sgitg * 64;
        for (short i = 0; i < 16; i++) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(mc[i], temp_str, 8, 0, false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const short cc0 = 8 * (i % 4) + 32 * (sgitg & 1);
            const short rr0 = 8 * (i / 4) + 32 * (sgitg >> 1);
            for (short e = tiitg % 32; e < 64; e += 32) {
                const short cc = cc0 + (e % 8);
                const short rr = rr0 + (e / 8);
                if (cc < nr0 && rr < nr1) {
                    y[(ulong)(r1 + rr) * n_out + r0 + cc] = temp_str[e];
                }
            }
        }
    }
}

DEFINE_MM_LL_NK(mmll_q8_0, BlkQ8_0, 2, dqll_q8_0, (n_in / 32) * 34, 32)
DEFINE_MM_LL_NK(mmll_q5_0, BlkQ5_0, 2, dqll_q5_0, (n_in / 32) * 22, 32)
DEFINE_MM_LL_NK(mmll_iq4_nl, BlkIQ4NL, 2, dqll_iq4_nl, (n_in / 32) * 18, 32)
DEFINE_MM_LL_NK(mmll_q2_k, BlkQ2K, 16, dqll_q2_k, (n_in / 256) * 84, 32)
DEFINE_MM_LL_NK(mmll_q3_k, BlkQ3K, 16, dqll_q3_k, (n_in / 256) * 110, 32)
DEFINE_MM_LL_NK(mmll_q4_k, BlkQ4K, 16, dqll_q4_k, (n_in / 256) * 144, 32)
DEFINE_MM_LL_NK(mmll_q5_k, BlkQ5K, 16, dqll_q5_k, (n_in / 256) * 176, 32)
DEFINE_MM_LL_NK(mmll_q6_k, BlkQ6K, 16, dqll_q6_k, (n_in / 256) * 210, 32)
DEFINE_MM_LL_NK(mmll_f32, BlkF32, 1, dqll_f32, (ulong)n_in * 4, 32)
DEFINE_MM_LL_NK(mm64ll_q8_0, BlkQ8_0, 2, dqll_q8_0, (n_in / 32) * 34, 64)
DEFINE_MM_LL_NK(mm64ll_q5_0, BlkQ5_0, 2, dqll_q5_0, (n_in / 32) * 22, 64)
DEFINE_MM_LL_NK(mm64ll_iq4_nl, BlkIQ4NL, 2, dqll_iq4_nl, (n_in / 32) * 18, 64)
DEFINE_MM_LL_NK(mm64ll_q2_k, BlkQ2K, 16, dqll_q2_k, (n_in / 256) * 84, 64)
DEFINE_MM_LL_NK(mm64ll_q3_k, BlkQ3K, 16, dqll_q3_k, (n_in / 256) * 110, 64)
DEFINE_MM_LL_NK(mm64ll_q4_k, BlkQ4K, 16, dqll_q4_k, (n_in / 256) * 144, 64)
DEFINE_MM_LL_NK(mm64ll_q5_k, BlkQ5K, 16, dqll_q5_k, (n_in / 256) * 176, 64)
DEFINE_MM_LL_NK(mm64ll_q6_k, BlkQ6K, 16, dqll_q6_k, (n_in / 256) * 210, 64)
DEFINE_MM_LL_NK(mm64ll_f32, BlkF32, 1, dqll_f32, (ulong)n_in * 4, 64)

// Generic software-pipelined plain mm (double-buffered A/B staging, NK=32).
#define DEFINE_MM_LL_PIPE(NAME, BLOCK_T, NL, DQ, ROW_BYTES)                    \
kernel void NAME(                                                              \
    device const uchar* w [[buffer(0)]],                                       \
    device const float* xin [[buffer(1)]],                                     \
    device float* y [[buffer(2)]],                                             \
    constant uint& n_in [[buffer(3)]],                                         \
    constant uint& n_out [[buffer(4)]],                                        \
    constant ulong& w_off [[buffer(5)]],                                       \
    constant uint& m [[buffer(6)]],                                            \
    uint2 tgpig [[threadgroup_position_in_grid]],                              \
    ushort tiitg [[thread_index_in_threadgroup]],                              \
    ushort sgitg [[simdgroup_index_in_threadgroup]])                           \
{                                                                              \
    constexpr short NK = 32;                                                   \
    threadgroup float shmem_f[3072];                                           \
    threadgroup half* sab[2] = {                                               \
        (threadgroup half*)shmem_f,                                            \
        (threadgroup half*)shmem_f + 96 * NK,                                  \
    };                                                                         \
    const uint r0 = tgpig.x * 64;                                              \
    const uint r1 = tgpig.y * 32;                                              \
    const short nr0 = (n_out - r0 < 64) ? (short)(n_out - r0) : 64;            \
    const short nr1 = (m - r1 < 32) ? (short)(m - r1) : 32;                    \
    const short lr0 = ((short)(tiitg / 2) < nr0) ? (short)(tiitg / 2) : nr0 - 1; \
    const short lr1 = ((short)(tiitg / 4) < nr1) ? (short)(tiitg / 4) : nr1 - 1; \
    const short il0 = tiitg % 2;                                               \
    const ulong nb01 = (ulong)(ROW_BYTES);                                     \
    device const BLOCK_T* bx0 =                                                \
        (device const BLOCK_T*)(w + w_off + nb01 * (r0 + lr0));                \
    const short iy = 8 * (tiitg % 4);                                          \
    device const float* by = xin + (ulong)(r1 + lr1) * n_in + iy;              \
    simdgroup_half8x8 ma[4];                                                   \
    simdgroup_half8x8 mb[2];                                                   \
    simdgroup_float8x8 mc[8];                                                  \
    for (short i = 0; i < 8; i++) {                                            \
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);                   \
    }                                                                          \
    const uint nblk = n_in / NK;                                               \
    {                                                                          \
        threadgroup half* sa = sab[0];                                         \
        threadgroup half* sb = sa + 64 * NK;                                   \
        for (short c = 0; c < NK / 32; c++) {                                  \
            half4x4 temp_a;                                                    \
            uint cg = il0 * (NK / 32) + c;                                     \
            DQ(bx0 + cg / NL, (short)(cg % NL), temp_a);                       \
            const short kc = il0 * (NK / 32) + c;                              \
            _Pragma("clang loop unroll(full)")                                 \
            for (short i = 0; i < 16; i++) {                                   \
                const short sx = 2 * kc + i / 8;                               \
                const short sy = (tiitg / 2) / 8;                              \
                const short lx = (tiitg / 2) % 8;                              \
                const short ly = i % 8;                                        \
                const short ib = 8 * sx + sy;                                  \
                *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4];          \
            }                                                                  \
        }                                                                      \
        for (short c = 0; c < NK / 32; c++) {                                  \
            const short sx = tiitg % 4 + 4 * c;                                \
            const short sy = (tiitg / 4) / 8;                                  \
            const short ly = (tiitg / 4) % 8;                                  \
            const short ib = 4 * sx + sy;                                      \
            *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =                   \
                half2x4(*(device const float2x4*)(by + 32 * c));               \
        }                                                                      \
    }                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    for (uint blk = 0; blk < nblk; blk++) {                                    \
        const uint cur = blk & 1;                                              \
        if (blk + 1 < nblk) {                                                  \
            const uint nb_i = 1 - cur;                                         \
            const uint nblk_i = blk + 1;                                       \
            threadgroup half* sa = sab[nb_i];                                  \
            threadgroup half* sb = sa + 64 * NK;                               \
            uint chunk0 = nblk_i * (NK / 16);                                  \
            for (short c = 0; c < NK / 32; c++) {                              \
                half4x4 temp_a;                                                \
                uint cg = chunk0 + il0 * (NK / 32) + c;                        \
                DQ(bx0 + cg / NL, (short)(cg % NL), temp_a);                   \
                const short kc = il0 * (NK / 32) + c;                          \
                _Pragma("clang loop unroll(full)")                             \
                for (short i = 0; i < 16; i++) {                               \
                    const short sx = 2 * kc + i / 8;                           \
                    const short sy = (tiitg / 2) / 8;                          \
                    const short lx = (tiitg / 2) % 8;                          \
                    const short ly = i % 8;                                    \
                    const short ib = 8 * sx + sy;                              \
                    *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4];      \
                }                                                              \
            }                                                                  \
            device const float* byk = by + (ulong)nblk_i * NK;                 \
            for (short c = 0; c < NK / 32; c++) {                              \
                const short sx = tiitg % 4 + 4 * c;                            \
                const short sy = (tiitg / 4) / 8;                              \
                const short ly = (tiitg / 4) % 8;                              \
                const short ib = 4 * sx + sy;                                  \
                *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =               \
                    half2x4(*(device const float2x4*)(byk + 32 * c));          \
            }                                                                  \
        }                                                                      \
        threadgroup const half* sa = sab[cur];                                 \
        threadgroup const half* sb = sa + 64 * NK;                             \
        threadgroup const half* lsma = sa + 4 * 64 * (sgitg % 2);              \
        threadgroup const half* lsmb = sb + 2 * 64 * (sgitg / 2);              \
        _Pragma("clang loop unroll(full)")                                     \
        for (short ik = 0; ik < NK / 8; ik++) {                                \
            simdgroup_barrier(mem_flags::mem_none);                            \
            for (short i = 0; i < 4; i++) {                                    \
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);             \
            }                                                                  \
            simdgroup_barrier(mem_flags::mem_none);                            \
            for (short i = 0; i < 2; i++) {                                    \
                simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);             \
            }                                                                  \
            simdgroup_barrier(mem_flags::mem_none);                            \
            _Pragma("clang loop unroll(full)")                                 \
            for (short i = 0; i < 8; i++) {                                    \
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]); \
            }                                                                  \
            lsma += 8 * 64;                                                    \
            lsmb += 4 * 64;                                                    \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
    }                                                                          \
    if (r0 + 64 <= n_out && r1 + 32 <= m) {                                    \
        device float* C = y + (r0 + 32 * (sgitg & 1))                          \
            + (ulong)(r1 + 16 * (sgitg >> 1)) * n_out;                         \
        for (short i = 0; i < 8; i++) {                                        \
            simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (ulong)n_out * (i / 4), \
                            n_out, 0, false);                                  \
        }                                                                      \
    } else {                                                                   \
        threadgroup float* temp_str = shmem_f + sgitg * 64;                    \
        for (short i = 0; i < 8; i++) {                                        \
            threadgroup_barrier(mem_flags::mem_threadgroup);                   \
            simdgroup_store(mc[i], temp_str, 8, 0, false);                     \
            threadgroup_barrier(mem_flags::mem_threadgroup);                   \
            const short cc0 = 8 * (i % 4) + 32 * (sgitg & 1);                  \
            const short rr0 = 8 * (i / 4) + 16 * (sgitg >> 1);                 \
            for (short e = tiitg % 32; e < 64; e += 32) {                      \
                const short cc = cc0 + (e % 8);                                \
                const short rr = rr0 + (e / 8);                                \
                if (cc < nr0 && rr < nr1) {                                    \
                    y[(ulong)(r1 + rr) * n_out + r0 + cc] = temp_str[e];       \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}


struct MmQkvArgs {
    uint n_in;
    uint n_q;
    uint n_k;
    uint n_v;
    ulong wq_off;
    ulong wk_off;
    ulong wv_off;
    ulong q_off;
    ulong k_off;
    ulong v_off;
    uint m;
    uint pad;
};

kernel void mm_register_qkv_q8_0(
    device const uchar* wq [[buffer(0)]],
    device const uchar* wk [[buffer(1)]],
    device const uchar* wv [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device uchar* y [[buffer(4)]],
    constant MmQkvArgs& args [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint col = group.x * 64;
    const bool q = col < args.n_q;
    const bool v = col >= args.n_q + args.n_k;
    device const uchar* weights = q ? wq + args.wq_off : v ? wv + args.wv_off : wk + args.wk_off;
    const uint no = q ? args.n_q : v ? args.n_v : args.n_k;
    const ulong off = q ? args.q_off : v ? args.v_off : args.k_off;
    group.x -= (q ? 0 : v ? args.n_q + args.n_k : args.n_q) / 64;
    q8_register_projection<false>(weights, weights, x, (device float*)(y + off),
                                   args.n_in, no, args.m, group, tid, sg);
}

// Fused multi-projection prefill matmul (wq + wk + wv, or wqkv + zgate when
// n_v == 0): grid.x spans ceil((n_q + n_k + n_v) / 64) output column tiles.
// Because n_q, n_k, and n_v are multiples of 64, each threadgroup belongs
// strictly to Q, K, or V, reading shared activations xin once in a single
// launch and writing directly into the planar Q, K, V sub-regions in y.
#define DEFINE_MM_QKV_LL_NK(NAME, BLOCK_T, NL, DQ, ROW_BYTES, NK)              \
kernel void NAME(                                                              \
    device const uchar* w_q [[buffer(0)]],                                     \
    device const uchar* w_k [[buffer(1)]],                                     \
    device const uchar* w_v [[buffer(2)]],                                     \
    device const float* xin [[buffer(3)]],                                     \
    device float* y [[buffer(4)]],                                             \
    constant MmQkvArgs& args [[buffer(5)]],                                    \
    uint2 tgpig [[threadgroup_position_in_grid]],                              \
    ushort tiitg [[thread_index_in_threadgroup]],                              \
    ushort sgitg [[simdgroup_index_in_threadgroup]])                           \
{                                                                              \
    threadgroup float shmem_f[(48 * NK) < 1536 ? 1536 : (48 * NK)];            \
    threadgroup half* sa = (threadgroup half*)shmem_f;                         \
    threadgroup half* sb = (threadgroup half*)shmem_f + 64 * NK;               \
    const uint n_in = args.n_in;                                               \
    const uint m = args.m;                                                     \
    const uint r0_global = tgpig.x * 64;                                       \
    const uint r1 = tgpig.y * 32;                                              \
    device const uchar* w = w_q;                                               \
    ulong w_off = args.wq_off;                                                 \
    device float* y_out = (device float*)((device uchar*)y + args.q_off);      \
    uint n_out = args.n_q;                                                     \
    uint r0 = r0_global;                                                       \
    if (r0_global >= args.n_q) {                                               \
        if (r0_global < args.n_q + args.n_k) {                                 \
            w = w_k;                                                           \
            w_off = args.wk_off;                                               \
            y_out = (device float*)((device uchar*)y + args.k_off);            \
            n_out = args.n_k;                                                  \
            r0 = r0_global - args.n_q;                                         \
        } else {                                                               \
            w = w_v;                                                           \
            w_off = args.wv_off;                                               \
            y_out = (device float*)((device uchar*)y + args.v_off);            \
            n_out = args.n_v;                                                  \
            r0 = r0_global - args.n_q - args.n_k;                              \
        }                                                                      \
    }                                                                          \
    const short nr0 = (n_out - r0 < 64) ? (short)(n_out - r0) : 64;            \
    const short nr1 = (m - r1 < 32) ? (short)(m - r1) : 32;                    \
    const short lr0 = ((short)(tiitg / 2) < nr0) ? (short)(tiitg / 2) : nr0 - 1; \
    const short lr1 = ((short)(tiitg / 4) < nr1) ? (short)(tiitg / 4) : nr1 - 1; \
    const short il0 = tiitg % 2;                                               \
    const ulong nb01 = (ulong)(ROW_BYTES);                                     \
    device const BLOCK_T* bx0 =                                                \
        (device const BLOCK_T*)(w + w_off + nb01 * (r0 + lr0));                \
    const short iy = 8 * (tiitg % 4);                                          \
    device const float* by = xin + (ulong)(r1 + lr1) * n_in + iy;              \
    simdgroup_half8x8 ma[4];                                                   \
    simdgroup_half8x8 mb[2];                                                   \
    simdgroup_float8x8 mc[8];                                                  \
    for (short i = 0; i < 8; i++) {                                            \
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);                   \
    }                                                                          \
    uint chunk0 = 0;                                                           \
    for (uint loop_k = 0; loop_k < n_in; loop_k += NK) {                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
        for (short c = 0; c < NK / 32; c++) {                                  \
            half4x4 temp_a;                                                    \
            uint cg = chunk0 + il0 * (NK / 32) + c;                            \
            DQ(bx0 + cg / NL, (short)(cg % NL), temp_a);                       \
            const short kc = il0 * (NK / 32) + c;                              \
            _Pragma("clang loop unroll(full)")                                 \
            for (short i = 0; i < 16; i++) {                                   \
                const short sx = 2 * kc + i / 8;                               \
                const short sy = (tiitg / 2) / 8;                              \
                const short lx = (tiitg / 2) % 8;                              \
                const short ly = i % 8;                                        \
                const short ib = 8 * sx + sy;                                  \
                *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4];          \
            }                                                                  \
        }                                                                      \
        for (short c = 0; c < NK / 32; c++) {                                  \
            const short sx = tiitg % 4 + 4 * c;                                \
            const short sy = (tiitg / 4) / 8;                                  \
            const short ly = (tiitg / 4) % 8;                                  \
            const short ib = 4 * sx + sy;                                      \
            *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =                   \
                half2x4(*(device const float2x4*)(by + 32 * c));               \
        }                                                                      \
        chunk0 += NK / 16;                                                     \
        by += NK;                                                              \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
        threadgroup const half* lsma = sa + 4 * 64 * (sgitg % 2);              \
        threadgroup const half* lsmb = sb + 2 * 64 * (sgitg / 2);              \
        _Pragma("clang loop unroll(full)")                                     \
        for (short ik = 0; ik < NK / 8; ik++) {                                \
            simdgroup_barrier(mem_flags::mem_none);                            \
            for (short i = 0; i < 4; i++) {                                    \
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);             \
            }                                                                  \
            simdgroup_barrier(mem_flags::mem_none);                            \
            for (short i = 0; i < 2; i++) {                                    \
                simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);             \
            }                                                                  \
            simdgroup_barrier(mem_flags::mem_none);                            \
            _Pragma("clang loop unroll(full)")                                 \
            for (short i = 0; i < 8; i++) {                                    \
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]); \
            }                                                                  \
            lsma += 8 * 64;                                                    \
            lsmb += 4 * 64;                                                    \
        }                                                                      \
    }                                                                          \
    if (r0 + 64 <= n_out && r1 + 32 <= m) {                                    \
        device float* C = y_out + (r0 + 32 * (sgitg & 1))                      \
            + (ulong)(r1 + 16 * (sgitg >> 1)) * n_out;                         \
        for (short i = 0; i < 8; i++) {                                        \
            simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (ulong)n_out * (i / 4), \
                            n_out, 0, false);                                  \
        }                                                                      \
    } else {                                                                   \
        threadgroup float* temp_str = shmem_f + sgitg * 64;                    \
        for (short i = 0; i < 8; i++) {                                        \
            threadgroup_barrier(mem_flags::mem_threadgroup);                   \
            simdgroup_store(mc[i], temp_str, 8, 0, false);                     \
            threadgroup_barrier(mem_flags::mem_threadgroup);                   \
            const short cc0 = 8 * (i % 4) + 32 * (sgitg & 1);                  \
            const short rr0 = 8 * (i / 4) + 16 * (sgitg >> 1);                 \
            for (short e = tiitg % 32; e < 64; e += 32) {                      \
                const short cc = cc0 + (e % 8);                                \
                const short rr = rr0 + (e / 8);                                \
                if (cc < nr0 && rr < nr1) {                                    \
                    y_out[(ulong)(r1 + rr) * n_out + r0 + cc] = temp_str[e];   \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

// Software-pipelined QKV matmul (double-buffered K-loop for Q4_K and Q8_0).
#define DEFINE_MM_QKV_PIPE(NAME, BLOCK_T, STAGE_MACRO, ROW_BYTES)              \
kernel void NAME(                                                              \
    device const uchar* w_q [[buffer(0)]],                                     \
    device const uchar* w_k [[buffer(1)]],                                     \
    device const uchar* w_v [[buffer(2)]],                                     \
    device const float* xin [[buffer(3)]],                                     \
    device float* y [[buffer(4)]],                                             \
    constant MmQkvArgs& args [[buffer(5)]],                                    \
    uint2 tgpig [[threadgroup_position_in_grid]],                              \
    ushort tiitg [[thread_index_in_threadgroup]],                              \
    ushort sgitg [[simdgroup_index_in_threadgroup]])                           \
{                                                                              \
    constexpr short NK = 32;                                                   \
    threadgroup float shmem_f[3072];                                           \
    threadgroup half* sab[2] = {                                               \
        (threadgroup half*)shmem_f,                                            \
        (threadgroup half*)shmem_f + 96 * NK,                                  \
    };                                                                         \
    const uint n_in = args.n_in;                                               \
    const uint m = args.m;                                                     \
    const uint r0_global = tgpig.x * 64;                                       \
    const uint r1 = tgpig.y * 32;                                              \
    device const uchar* w = w_q;                                               \
    ulong w_off = args.wq_off;                                                 \
    device float* y_out = (device float*)((device uchar*)y + args.q_off);      \
    uint n_out = args.n_q;                                                     \
    uint r0 = r0_global;                                                       \
    if (r0_global >= args.n_q) {                                               \
        if (r0_global < args.n_q + args.n_k) {                                 \
            w = w_k;                                                           \
            w_off = args.wk_off;                                               \
            y_out = (device float*)((device uchar*)y + args.k_off);            \
            n_out = args.n_k;                                                  \
            r0 = r0_global - args.n_q;                                         \
        } else {                                                               \
            w = w_v;                                                           \
            w_off = args.wv_off;                                               \
            y_out = (device float*)((device uchar*)y + args.v_off);            \
            n_out = args.n_v;                                                  \
            r0 = r0_global - args.n_q - args.n_k;                              \
        }                                                                      \
    }                                                                          \
    const short nr0 = (n_out - r0 < 64) ? (short)(n_out - r0) : 64;            \
    const short nr1 = (m - r1 < 32) ? (short)(m - r1) : 32;                    \
    const short lr0 = ((short)(tiitg / 2) < nr0) ? (short)(tiitg / 2) : nr0 - 1; \
    const short lr1 = ((short)(tiitg / 4) < nr1) ? (short)(tiitg / 4) : nr1 - 1; \
    const short il0 = tiitg % 2;                                               \
    const ulong nb01 = (ulong)(ROW_BYTES);                                     \
    device const BLOCK_T* bx0 =                                                \
        (device const BLOCK_T*)(w + w_off + nb01 * (r0 + lr0));                \
    const short iy = 8 * (tiitg % 4);                                          \
    device const float* by = xin + (ulong)(r1 + lr1) * n_in + iy;              \
    simdgroup_half8x8 ma[4];                                                   \
    simdgroup_half8x8 mb[2];                                                   \
    simdgroup_float8x8 mc[8];                                                  \
    for (short i = 0; i < 8; i++) {                                            \
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);                   \
    }                                                                          \
    const uint nblk = n_in / NK;                                               \
    STAGE_MACRO(0, 0);                                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    for (uint blk = 0; blk < nblk; blk++) {                                    \
        const uint cur = blk & 1;                                              \
        if (blk + 1 < nblk) {                                                  \
            STAGE_MACRO(1 - cur, blk + 1);                                     \
        }                                                                      \
        threadgroup const half* sa = sab[cur];                                 \
        threadgroup const half* sb = sa + 64 * NK;                             \
        threadgroup const half* lsma = sa + 4 * 64 * (sgitg % 2);              \
        threadgroup const half* lsmb = sb + 2 * 64 * (sgitg / 2);              \
        _Pragma("clang loop unroll(full)")                                     \
        for (short ik = 0; ik < NK / 8; ik++) {                                \
            simdgroup_barrier(mem_flags::mem_none);                            \
            for (short i = 0; i < 4; i++) {                                    \
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);             \
            }                                                                  \
            simdgroup_barrier(mem_flags::mem_none);                            \
            for (short i = 0; i < 2; i++) {                                    \
                simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);             \
            }                                                                  \
            simdgroup_barrier(mem_flags::mem_none);                            \
            _Pragma("clang loop unroll(full)")                                 \
            for (short i = 0; i < 8; i++) {                                    \
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]); \
            }                                                                  \
            lsma += 8 * 64;                                                    \
            lsmb += 4 * 64;                                                    \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
    }                                                                          \
    if (r0 + 64 <= n_out && r1 + 32 <= m) {                                    \
        device float* C = y_out + (r0 + 32 * (sgitg & 1))                      \
            + (ulong)(r1 + 16 * (sgitg >> 1)) * n_out;                         \
        for (short i = 0; i < 8; i++) {                                        \
            simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (ulong)n_out * (i / 4), \
                            n_out, 0, false);                                  \
        }                                                                      \
    } else {                                                                   \
        threadgroup float* temp_str = shmem_f + sgitg * 64;                    \
        for (short i = 0; i < 8; i++) {                                        \
            threadgroup_barrier(mem_flags::mem_threadgroup);                   \
            simdgroup_store(mc[i], temp_str, 8, 0, false);                     \
            threadgroup_barrier(mem_flags::mem_threadgroup);                   \
            const short cc0 = 8 * (i % 4) + 32 * (sgitg & 1);                  \
            const short rr0 = 8 * (i / 4) + 16 * (sgitg >> 1);                 \
            for (short e = tiitg % 32; e < 64; e += 32) {                      \
                const short cc = cc0 + (e % 8);                                \
                const short rr = rr0 + (e / 8);                                \
                if (cc < nr0 && rr < nr1) {                                    \
                    y_out[(ulong)(r1 + rr) * n_out + r0 + cc] = temp_str[e];   \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

DEFINE_MM_QKV_LL_NK(mmll_qkv_q8_0, BlkQ8_0, 2, dqll_q8_0, (n_in / 32) * 34, 32)
DEFINE_MM_QKV_LL_NK(mmll_qkv_q5_0, BlkQ5_0, 2, dqll_q5_0, (n_in / 32) * 22, 32)
DEFINE_MM_QKV_LL_NK(mmll_qkv_iq4_nl, BlkIQ4NL, 2, dqll_iq4_nl, (n_in / 32) * 18, 32)
DEFINE_MM_QKV_LL_NK(mmll_qkv_q2_k, BlkQ2K, 16, dqll_q2_k, (n_in / 256) * 84, 32)
DEFINE_MM_QKV_LL_NK(mmll_qkv_q3_k, BlkQ3K, 16, dqll_q3_k, (n_in / 256) * 110, 32)
DEFINE_MM_QKV_LL_NK(mmll_qkv_q4_k, BlkQ4K, 16, dqll_q4_k, (n_in / 256) * 144, 32)
DEFINE_MM_QKV_LL_NK(mmll_qkv_q5_k, BlkQ5K, 16, dqll_q5_k, (n_in / 256) * 176, 32)
DEFINE_MM_QKV_LL_NK(mmll_qkv_q6_k, BlkQ6K, 16, dqll_q6_k, (n_in / 256) * 210, 32)
DEFINE_MM_QKV_PIPE(mmllp_qkv_q4_k, BlkQ4K, STAGE_BLOCK_1, (n_in / 256) * 144)
DEFINE_MM_QKV_PIPE(mmllp_qkv_q8_0, BlkQ8_0, STAGE_BLOCK_2, (n_in / 32) * 34)
DEFINE_MM_QKV_PIPE(mmllp_qkv_q5_k, BlkQ5K, STAGE_BLOCK_3, (n_in / 256) * 176)
DEFINE_MM_QKV_PIPE(mmllp_qkv_q6_k, BlkQ6K, STAGE_BLOCK_Q6K, (n_in / 256) * 210)

#define DEFINE_MM_QKV_PIPE_GENERIC(NAME, BLOCK_T, NL, DQ, ROW_BYTES)           \
kernel void NAME(                                                              \
    device const uchar* w_q [[buffer(0)]],                                     \
    device const uchar* w_k [[buffer(1)]],                                     \
    device const uchar* w_v [[buffer(2)]],                                     \
    device const float* xin [[buffer(3)]],                                     \
    device float* y [[buffer(4)]],                                             \
    constant MmQkvArgs& args [[buffer(5)]],                                    \
    uint2 tgpig [[threadgroup_position_in_grid]],                              \
    ushort tiitg [[thread_index_in_threadgroup]],                              \
    ushort sgitg [[simdgroup_index_in_threadgroup]])                           \
{                                                                              \
    constexpr short NK = 32;                                                   \
    threadgroup float shmem_f[3072];                                           \
    threadgroup half* sab[2] = {                                               \
        (threadgroup half*)shmem_f,                                            \
        (threadgroup half*)shmem_f + 96 * NK,                                  \
    };                                                                         \
    const uint n_in = args.n_in;                                               \
    const uint m = args.m;                                                     \
    const uint r0_global = tgpig.x * 64;                                       \
    const uint r1 = tgpig.y * 32;                                              \
    device const uchar* w = w_q;                                               \
    ulong w_off = args.wq_off;                                                 \
    device float* y_out = (device float*)((device uchar*)y + args.q_off);      \
    uint n_out = args.n_q;                                                     \
    uint r0 = r0_global;                                                       \
    if (r0_global >= args.n_q) {                                               \
        if (r0_global < args.n_q + args.n_k) {                                 \
            w = w_k;                                                           \
            w_off = args.wk_off;                                               \
            y_out = (device float*)((device uchar*)y + args.k_off);            \
            n_out = args.n_k;                                                  \
            r0 = r0_global - args.n_q;                                         \
        } else {                                                               \
            w = w_v;                                                           \
            w_off = args.wv_off;                                               \
            y_out = (device float*)((device uchar*)y + args.v_off);            \
            n_out = args.n_v;                                                  \
            r0 = r0_global - args.n_q - args.n_k;                              \
        }                                                                      \
    }                                                                          \
    const short nr0 = (n_out - r0 < 64) ? (short)(n_out - r0) : 64;            \
    const short nr1 = (m - r1 < 32) ? (short)(m - r1) : 32;                    \
    const short lr0 = ((short)(tiitg / 2) < nr0) ? (short)(tiitg / 2) : nr0 - 1; \
    const short lr1 = ((short)(tiitg / 4) < nr1) ? (short)(tiitg / 4) : nr1 - 1; \
    const short il0 = tiitg % 2;                                               \
    const ulong nb01 = (ulong)(ROW_BYTES);                                     \
    device const BLOCK_T* bx0 =                                                \
        (device const BLOCK_T*)(w + w_off + nb01 * (r0 + lr0));                \
    const short iy = 8 * (tiitg % 4);                                          \
    device const float* by = xin + (ulong)(r1 + lr1) * n_in + iy;              \
    simdgroup_half8x8 ma[4];                                                   \
    simdgroup_half8x8 mb[2];                                                   \
    simdgroup_float8x8 mc[8];                                                  \
    for (short i = 0; i < 8; i++) {                                            \
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);                   \
    }                                                                          \
    const uint nblk = n_in / NK;                                               \
    {                                                                          \
        threadgroup half* sa = sab[0];                                         \
        threadgroup half* sb = sa + 64 * NK;                                   \
        for (short c = 0; c < NK / 32; c++) {                                  \
            half4x4 temp_a;                                                    \
            uint cg = il0 * (NK / 32) + c;                                     \
            DQ(bx0 + cg / NL, (short)(cg % NL), temp_a);                       \
            const short kc = il0 * (NK / 32) + c;                              \
            _Pragma("clang loop unroll(full)")                                 \
            for (short i = 0; i < 16; i++) {                                   \
                const short sx = 2 * kc + i / 8;                               \
                const short sy = (tiitg / 2) / 8;                              \
                const short lx = (tiitg / 2) % 8;                              \
                const short ly = i % 8;                                        \
                const short ib = 8 * sx + sy;                                  \
                *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4];          \
            }                                                                  \
        }                                                                      \
        for (short c = 0; c < NK / 32; c++) {                                  \
            const short sx = tiitg % 4 + 4 * c;                                \
            const short sy = (tiitg / 4) / 8;                                  \
            const short ly = (tiitg / 4) % 8;                                  \
            const short ib = 4 * sx + sy;                                      \
            *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =                   \
                half2x4(*(device const float2x4*)(by + 32 * c));               \
        }                                                                      \
    }                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    for (uint blk = 0; blk < nblk; blk++) {                                    \
        const uint cur = blk & 1;                                              \
        if (blk + 1 < nblk) {                                                  \
            const uint nb_i = 1 - cur;                                         \
            const uint nblk_i = blk + 1;                                       \
            threadgroup half* sa = sab[nb_i];                                  \
            threadgroup half* sb = sa + 64 * NK;                               \
            uint chunk0 = nblk_i * (NK / 16);                                  \
            for (short c = 0; c < NK / 32; c++) {                              \
                half4x4 temp_a;                                                \
                uint cg = chunk0 + il0 * (NK / 32) + c;                        \
                DQ(bx0 + cg / NL, (short)(cg % NL), temp_a);                   \
                const short kc = il0 * (NK / 32) + c;                          \
                _Pragma("clang loop unroll(full)")                             \
                for (short i = 0; i < 16; i++) {                               \
                    const short sx = 2 * kc + i / 8;                           \
                    const short sy = (tiitg / 2) / 8;                          \
                    const short lx = (tiitg / 2) % 8;                          \
                    const short ly = i % 8;                                    \
                    const short ib = 8 * sx + sy;                              \
                    *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4];      \
                }                                                              \
            }                                                                  \
            device const float* byk = by + (ulong)nblk_i * NK;                 \
            for (short c = 0; c < NK / 32; c++) {                              \
                const short sx = tiitg % 4 + 4 * c;                            \
                const short sy = (tiitg / 4) / 8;                              \
                const short ly = (tiitg / 4) % 8;                              \
                const short ib = 4 * sx + sy;                                  \
                *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =               \
                    half2x4(*(device const float2x4*)(byk + 32 * c));          \
            }                                                                  \
        }                                                                      \
        threadgroup const half* sa = sab[cur];                                 \
        threadgroup const half* sb = sa + 64 * NK;                             \
        threadgroup const half* lsma = sa + 4 * 64 * (sgitg % 2);              \
        threadgroup const half* lsmb = sb + 2 * 64 * (sgitg / 2);              \
        _Pragma("clang loop unroll(full)")                                     \
        for (short ik = 0; ik < NK / 8; ik++) {                                \
            simdgroup_barrier(mem_flags::mem_none);                            \
            for (short i = 0; i < 4; i++) {                                    \
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);             \
            }                                                                  \
            simdgroup_barrier(mem_flags::mem_none);                            \
            for (short i = 0; i < 2; i++) {                                    \
                simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);             \
            }                                                                  \
            simdgroup_barrier(mem_flags::mem_none);                            \
            _Pragma("clang loop unroll(full)")                                 \
            for (short i = 0; i < 8; i++) {                                    \
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]); \
            }                                                                  \
            lsma += 8 * 64;                                                    \
            lsmb += 4 * 64;                                                    \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
    }                                                                          \
    if (r0 + 64 <= n_out && r1 + 32 <= m) {                                    \
        device float* C = y_out + (r0 + 32 * (sgitg & 1))                      \
            + (ulong)(r1 + 16 * (sgitg >> 1)) * n_out;                         \
        for (short i = 0; i < 8; i++) {                                        \
            simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (ulong)n_out * (i / 4), \
                            n_out, 0, false);                                  \
        }                                                                      \
    } else {                                                                   \
        threadgroup float* temp_str = shmem_f + sgitg * 64;                    \
        for (short i = 0; i < 8; i++) {                                        \
            threadgroup_barrier(mem_flags::mem_threadgroup);                   \
            simdgroup_store(mc[i], temp_str, 8, 0, false);                     \
            threadgroup_barrier(mem_flags::mem_threadgroup);                   \
            const short cc0 = 8 * (i % 4) + 32 * (sgitg & 1);                  \
            const short rr0 = 8 * (i / 4) + 16 * (sgitg >> 1);                 \
            for (short e = tiitg % 32; e < 64; e += 32) {                      \
                const short cc = cc0 + (e % 8);                                \
                const short rr = rr0 + (e / 8);                                \
                if (cc < nr0 && rr < nr1) {                                    \
                    y_out[(ulong)(r1 + rr) * n_out + r0 + cc] = temp_str[e];   \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

DEFINE_MM_QKV_PIPE_GENERIC(mmllp_qkv_q2_k, BlkQ2K, 16, dqll_q2_k, (n_in / 256) * 84)
DEFINE_MM_QKV_PIPE_GENERIC(mmllp_qkv_q3_k, BlkQ3K, 16, dqll_q3_k, (n_in / 256) * 110)

// Generalized mixed-format pipelined QKV (or GDN wqkv + zgate when n_v == 0):
// `args.pad` encodes `(fmt_q) | (fmt_k << 8) | (fmt_v << 16)` using `dq_fmt`
// IDs (`0=Q4_K, 1=Q5_K, 2=Q6_K, 3=Q8_0, 4=Q2_K, 5=Q3_K`). Because n_q and n_k
// are multiples of 64, `fmt` is strictly uniform per threadgroup!
inline ulong qkv_mixed_row_bytes(uint fmt, uint n_in) {
    switch (fmt) {
        case 0: return (ulong)(n_in / 256) * 144;
        case 1: return (ulong)(n_in / 256) * 176;
        case 2: return (ulong)(n_in / 256) * 210;
        case 3: return (ulong)(n_in / 32) * 34;
        case 4: return (ulong)(n_in / 256) * 84;
        default: return (ulong)(n_in / 256) * 110;
    }
}

inline void dqll_mixed(uint fmt, device const uchar* bx0, uint cg, thread half4x4& out) {
    switch (fmt) {
        case 0: dqll_q4_k((device const BlkQ4K*)bx0 + cg / 16, (short)(cg % 16), out); break;
        case 1: dqll_q5_k((device const BlkQ5K*)bx0 + cg / 16, (short)(cg % 16), out); break;
        case 2: dqll_q6_k((device const BlkQ6K*)bx0 + cg / 16, (short)(cg % 16), out); break;
        case 3: dqll_q8_0((device const BlkQ8_0*)bx0 + cg / 2, (short)(cg % 2), out); break;
        case 4: dqll_q2_k((device const BlkQ2K*)bx0 + cg / 16, (short)(cg % 16), out); break;
        default: dqll_q3_k((device const BlkQ3K*)bx0 + cg / 16, (short)(cg % 16), out); break;
    }
}

kernel void mmllp_qkv_mixed(
    device const uchar* w_q [[buffer(0)]],
    device const uchar* w_k [[buffer(1)]],
    device const uchar* w_v [[buffer(2)]],
    device const float* xin [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant MmQkvArgs& args [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    constexpr short NK = 32;
    threadgroup float shmem_f[3072];
    threadgroup half* sab[2] = {
        (threadgroup half*)shmem_f,
        (threadgroup half*)shmem_f + 96 * NK,
    };
    const uint n_in = args.n_in;
    const uint m = args.m;
    const uint r0_global = tgpig.x * 64;
    const uint r1 = tgpig.y * 32;
    device const uchar* w = w_q;
    ulong w_off = args.wq_off;
    device float* y_out = (device float*)((device uchar*)y + args.q_off);
    uint n_out = args.n_q;
    uint r0 = r0_global;
    uint fmt = args.pad & 0xFFu;
    if (r0_global >= args.n_q) {
        if (r0_global < args.n_q + args.n_k) {
            w = w_k;
            w_off = args.wk_off;
            y_out = (device float*)((device uchar*)y + args.k_off);
            n_out = args.n_k;
            r0 = r0_global - args.n_q;
            fmt = (args.pad >> 8) & 0xFFu;
        } else {
            w = w_v;
            w_off = args.wv_off;
            y_out = (device float*)((device uchar*)y + args.v_off);
            n_out = args.n_v;
            r0 = r0_global - args.n_q - args.n_k;
            fmt = (args.pad >> 16) & 0xFFu;
        }
    }
    const short nr0 = (n_out - r0 < 64) ? (short)(n_out - r0) : 64;
    const short nr1 = (m - r1 < 32) ? (short)(m - r1) : 32;
    const short lr0 = ((short)(tiitg / 2) < nr0) ? (short)(tiitg / 2) : nr0 - 1;
    const short lr1 = ((short)(tiitg / 4) < nr1) ? (short)(tiitg / 4) : nr1 - 1;
    const short il0 = tiitg % 2;
    const ulong nb01 = qkv_mixed_row_bytes(fmt, n_in);
    device const uchar* bx0 = w + w_off + nb01 * (r0 + lr0);
    const short iy = 8 * (tiitg % 4);
    device const float* by = xin + (ulong)(r1 + lr1) * n_in + iy;
    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }
    const uint nblk = n_in / NK;
#define STAGE_ANY(b_idx, blk_idx)                                               \
    do {                                                                        \
        threadgroup half* sa = sab[b_idx];                                      \
        threadgroup half* sb = sa + 64 * NK;                                    \
        uint chunk0 = (blk_idx) * (NK / 16);                                    \
        for (short c = 0; c < NK / 32; c++) {                                   \
            half4x4 temp_a;                                                     \
            uint cg = chunk0 + il0 * (NK / 32) + c;                             \
            dqll_mixed(fmt, bx0, cg, temp_a);                                   \
            const short kc = il0 * (NK / 32) + c;                               \
            _Pragma("clang loop unroll(full)")                                  \
            for (short i = 0; i < 16; i++) {                                    \
                const short sx = 2 * kc + i / 8;                                \
                const short sy = (tiitg / 2) / 8;                               \
                const short lx = (tiitg / 2) % 8;                               \
                const short ly = i % 8;                                         \
                const short ib = 8 * sx + sy;                                   \
                *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4];           \
            }                                                                   \
        }                                                                       \
        device const float* byk = by + (ulong)(blk_idx) * NK;                   \
        for (short c = 0; c < NK / 32; c++) {                                   \
            const short sx = tiitg % 4 + 4 * c;                                 \
            const short sy = (tiitg / 4) / 8;                                   \
            const short ly = (tiitg / 4) % 8;                                   \
            const short ib = 4 * sx + sy;                                       \
            *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =                    \
                half2x4(*(device const float2x4*)(byk + 32 * c));               \
        }                                                                       \
    } while (0)
    STAGE_ANY(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint blk = 0; blk < nblk; blk++) {
        const uint cur = blk & 1;
        if (blk + 1 < nblk) {
            STAGE_ANY(1 - cur, blk + 1);
        }
        threadgroup const half* sa = sab[cur];
        threadgroup const half* sb = sa + 64 * NK;
        threadgroup const half* lsma = sa + 4 * 64 * (sgitg % 2);
        threadgroup const half* lsmb = sb + 2 * 64 * (sgitg / 2);
        _Pragma("clang loop unroll(full)")
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 8; i++) {
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            }
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef STAGE_ANY
    if (r0 + 64 <= n_out && r1 + 32 <= m) {
        device float* C = y_out + (r0 + 32 * (sgitg & 1))
            + (ulong)(r1 + 16 * (sgitg >> 1)) * n_out;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (ulong)n_out * (i / 4),
                            n_out, 0, false);
        }
    } else {
        threadgroup float* temp_str = shmem_f + sgitg * 64;
        for (short i = 0; i < 8; i++) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(mc[i], temp_str, 8, 0, false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const short cc0 = 8 * (i % 4) + 32 * (sgitg & 1);
            const short rr0 = 8 * (i / 4) + 16 * (sgitg >> 1);
            for (short e = tiitg % 32; e < 64; e += 32) {
                const short cc = cc0 + (e % 8);
                const short rr = rr0 + (e / 8);
                if (cc < nr0 && rr < nr1) {
                    y_out[(ulong)(r1 + rr) * n_out + r0 + cc] = temp_str[e];
                }
            }
        }
    }
}

// Mixed-format pipelined QKV: q/k on Q4_K, v on Q6_K. Qwen3-8B-Q4_K_M keeps
// attn_v on Q6_K for half its layers, which used to break the type-equality
// guard and cost three separate mm dispatches there. The region branch is
// uniform per threadgroup, so the Q6_K stage path only runs on v tiles.
kernel void mmllp_qkv_q4k_q6k(
    device const uchar* w_q [[buffer(0)]],
    device const uchar* w_k [[buffer(1)]],
    device const uchar* w_v [[buffer(2)]],
    device const float* xin [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant MmQkvArgs& args [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    constexpr short NK = 32;
    threadgroup float shmem_f[3072];
    threadgroup half* sab[2] = {
        (threadgroup half*)shmem_f,
        (threadgroup half*)shmem_f + 96 * NK,
    };
    const uint n_in = args.n_in;
    const uint m = args.m;
    const uint r0_global = tgpig.x * 64;
    const uint r1 = tgpig.y * 32;
    device const uchar* w = w_q;
    ulong w_off = args.wq_off;
    device float* y_out = (device float*)((device uchar*)y + args.q_off);
    uint n_out = args.n_q;
    uint r0 = r0_global;
    bool is_v = false;
    if (r0_global >= args.n_q) {
        if (r0_global < args.n_q + args.n_k) {
            w = w_k;
            w_off = args.wk_off;
            y_out = (device float*)((device uchar*)y + args.k_off);
            n_out = args.n_k;
            r0 = r0_global - args.n_q;
        } else {
            w = w_v;
            w_off = args.wv_off;
            y_out = (device float*)((device uchar*)y + args.v_off);
            n_out = args.n_v;
            r0 = r0_global - args.n_q - args.n_k;
            is_v = true;
        }
    }
    const short nr0 = (n_out - r0 < 64) ? (short)(n_out - r0) : 64;
    const short nr1 = (m - r1 < 32) ? (short)(m - r1) : 32;
    const short lr0 = ((short)(tiitg / 2) < nr0) ? (short)(tiitg / 2) : nr0 - 1;
    const short lr1 = ((short)(tiitg / 4) < nr1) ? (short)(tiitg / 4) : nr1 - 1;
    const short il0 = tiitg % 2;
    const ulong nb01 = (ulong)((n_in / 256) * (is_v ? 210 : 144));
    device const uchar* bx0 = w + w_off + nb01 * (r0 + lr0);
    const short iy = 8 * (tiitg % 4);
    device const float* by = xin + (ulong)(r1 + lr1) * n_in + iy;
    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }
    const uint nblk = n_in / NK;
    // Dequant + stage one K-block into buffer set b; format follows is_v.
#define STAGE_MIXED(b, blk)                                                     \
    do {                                                                        \
        threadgroup half* sa = sab[b];                                          \
        threadgroup half* sb = sa + 64 * NK;                                    \
        uint chunk0 = (blk) * (NK / 16);                                        \
        for (short c = 0; c < NK / 32; c++) {                                   \
            half4x4 temp_a;                                                     \
            uint cg = chunk0 + il0 * (NK / 32) + c;                             \
            if (is_v) {                                                         \
                dqll_q6_k((device const BlkQ6K*)bx0 + cg / 16,                  \
                          (short)(cg % 16), temp_a);                            \
            } else {                                                            \
                dqll_q4_k((device const BlkQ4K*)bx0 + cg / 16,                  \
                          (short)(cg % 16), temp_a);                            \
            }                                                                   \
            const short kc = il0 * (NK / 32) + c;                               \
            _Pragma("clang loop unroll(full)")                                  \
            for (short i = 0; i < 16; i++) {                                    \
                const short sx = 2 * kc + i / 8;                                \
                const short sy = (tiitg / 2) / 8;                               \
                const short lx = (tiitg / 2) % 8;                               \
                const short ly = i % 8;                                         \
                const short ib = 8 * sx + sy;                                   \
                *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4];           \
            }                                                                   \
        }                                                                       \
        device const float* byk = by + (ulong)(blk) * NK;                       \
        for (short c = 0; c < NK / 32; c++) {                                   \
            const short sx = tiitg % 4 + 4 * c;                                 \
            const short sy = (tiitg / 4) / 8;                                   \
            const short ly = (tiitg / 4) % 8;                                   \
            const short ib = 4 * sx + sy;                                       \
            *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =                    \
                half2x4(*(device const float2x4*)(byk + 32 * c));               \
        }                                                                       \
    } while (0)
    STAGE_MIXED(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint blk = 0; blk < nblk; blk++) {
        const uint cur = blk & 1;
        if (blk + 1 < nblk) {
            STAGE_MIXED(1 - cur, blk + 1);
        }
        threadgroup const half* sa = sab[cur];
        threadgroup const half* sb = sa + 64 * NK;
        threadgroup const half* lsma = sa + 4 * 64 * (sgitg % 2);
        threadgroup const half* lsmb = sb + 2 * 64 * (sgitg / 2);
        _Pragma("clang loop unroll(full)")
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 8; i++) {
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            }
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef STAGE_MIXED
    if (r0 + 64 <= n_out && r1 + 32 <= m) {
        device float* C = y_out + (r0 + 32 * (sgitg & 1))
            + (ulong)(r1 + 16 * (sgitg >> 1)) * n_out;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (ulong)n_out * (i / 4),
                            n_out, 0, false);
        }
    } else {
        threadgroup float* temp_str = shmem_f + sgitg * 64;
        for (short i = 0; i < 8; i++) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(mc[i], temp_str, 8, 0, false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const short cc0 = 8 * (i % 4) + 32 * (sgitg & 1);
            const short rr0 = 8 * (i / 4) + 16 * (sgitg >> 1);
            for (short e = tiitg % 32; e < 64; e += 32) {
                const short cc = cc0 + (e % 8);
                const short rr = rr0 + (e / 8);
                if (cc < nr0 && rr < nr1) {
                    y_out[(ulong)(r1 + rr) * n_out + r0 + cc] = temp_str[e];
                }
            }
        }
    }
}

// The grouped (expert-indexed) form of the llama-structure mm: same inner
// tile, plus the MmGroup indirection of DEFINE_MM_ID. Grid z picks the
// group; a threadgroup whose token tile lies past its group's rows exits
// whole before the first barrier (uniform), like the old kernel.
// Tail stores use disjoint 64-float scratch slices per SIMD group. Only
// entering/leaving that scratch needs a whole-threadgroup barrier: inside
// the eight stores, synchronize the owning SIMD group instead. This matters
// for MoE's short expert batches, where most tiles take the tail branch.
#define DEFINE_MM_ID_LL_NK(NAME, BLOCK_T, NL, DQ, ROW_BYTES, GATHER, NK, SWIGLU, DUAL) \
kernel void NAME(                                                              \
    device const uchar* w [[buffer(0)]],                                       \
    device const float* x [[buffer(1)]],                                       \
    device float* y [[buffer(2)]],                                             \
    constant uint& n_in [[buffer(3)]],                                         \
    constant uint& n_out [[buffer(4)]],                                        \
    constant ulong& w_off [[buffer(5)]],                                       \
    device const MmGroup* table [[buffer(6)]],                                 \
    constant ulong& estride [[buffer(7)]],                                     \
    device const uint* tok [[buffer(8)]],                                      \
    device const float* up_in [[buffer(9)]],                                   \
    device const uchar* w2 [[buffer(10)]],                                     \
    constant ulong& w2_off [[buffer(11)]],                                     \
    constant uint& b_stride [[buffer(12)]],                                    \
    uint3 tg [[threadgroup_position_in_grid]],                                 \
    uint3 tgd [[threadgroups_per_grid]],                                       \
    ushort tiitg [[thread_index_in_threadgroup]],                              \
    ushort sgitg [[simdgroup_index_in_threadgroup]])                           \
{                                                                              \
    MmGroup grp = table[tg.z];                                                 \
    for (uint r1 = tg.y * 32; r1 < grp.rows; r1 += tgd.y * 32) {               \
    threadgroup float shmem_f[(48 * NK) < 1536 ? 1536 : (48 * NK)];            \
    threadgroup half* sa = (threadgroup half*)shmem_f;                         \
    threadgroup half* sb = (threadgroup half*)shmem_f + 64 * NK;               \
    const uint r0 = tg.x * 64;                                                 \
    const uint m = grp.rows;                                                   \
    const uint bstr = SWIGLU ? b_stride : n_in;                                \
    device const float* xin = GATHER ? x : x + (ulong)grp.row0 * bstr;         \
    device float* yg = y + (ulong)grp.row0 * n_out;                            \
    const short nr0 = (n_out - r0 < 64) ? (short)(n_out - r0) : 64;            \
    const short nr1 = (m - r1 < 32) ? (short)(m - r1) : 32;                    \
    const short lr0 = ((short)(tiitg / 2) < nr0) ? (short)(tiitg / 2) : nr0 - 1; \
    const short lr1 = ((short)(tiitg / 4) < nr1) ? (short)(tiitg / 4) : nr1 - 1; \
    const short il0 = tiitg % 2;                                               \
    const ulong nb01 = (ulong)(ROW_BYTES);                                     \
    device const uchar* wt = w;                                                \
    ulong wof = w_off;                                                         \
    uint r0l = r0;                                                             \
    if (DUAL && r0 >= n_out / 2) {                                             \
        wt = w2;                                                               \
        wof = w2_off;                                                          \
        r0l = r0 - n_out / 2;                                                  \
    }                                                                          \
    device const BLOCK_T* bx0 = (device const BLOCK_T*)                        \
        (wt + wof + (ulong)grp.expert * estride + nb01 * (r0l + lr0));         \
    const short iy = 8 * (tiitg % 4);                                          \
    const ulong brow = GATHER ? (ulong)tok[grp.row0 + r1 + lr1]                \
                              : (ulong)(r1 + lr1);                             \
    device const float* by = xin + brow * bstr + iy;                           \
    device const float* by2 = up_in;                                           \
    if (SWIGLU) {                                                              \
        by2 = up_in + ((ulong)grp.row0 + brow) * bstr + iy;                    \
    }                                                                          \
    simdgroup_half8x8 ma[4];                                                   \
    simdgroup_half8x8 mb[2];                                                   \
    simdgroup_float8x8 mc[8];                                                  \
    for (short i = 0; i < 8; i++) {                                            \
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);                   \
    }                                                                          \
    uint chunk0 = 0;                                                           \
    for (uint loop_k = 0; loop_k < n_in; loop_k += NK) {                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
        for (short c = 0; c < NK / 32; c++) {                                  \
            half4x4 temp_a;                                                    \
            uint cg = chunk0 + il0 * (NK / 32) + c;                            \
            DQ(bx0 + cg / NL, (short)(cg % NL), temp_a);                       \
            const short kc = il0 * (NK / 32) + c;                              \
            _Pragma("clang loop unroll(full)")                                 \
            for (short i = 0; i < 16; i++) {                                   \
                const short sx = 2 * kc + i / 8;                               \
                const short sy = (tiitg / 2) / 8;                              \
                const short lx = (tiitg / 2) % 8;                              \
                const short ly = i % 8;                                        \
                const short ib = 8 * sx + sy;                                  \
                *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4];          \
            }                                                                  \
        }                                                                      \
        for (short c = 0; c < NK / 32; c++) {                                  \
            const short sx = tiitg % 4 + 4 * c;                                \
            const short sy = (tiitg / 4) / 8;                                  \
            const short ly = (tiitg / 4) % 8;                                  \
            const short ib = 4 * sx + sy;                                      \
            if (SWIGLU) {                                                      \
                float2x4 gv = *(device const float2x4*)(by + 32 * c);          \
                float2x4 uv = *(device const float2x4*)(by2 + 32 * c);         \
                half2x4 hv;                                                    \
                _Pragma("clang loop unroll(full)")                             \
                for (short q = 0; q < 2; q++) {                                \
                    float4 g = gv[q];                                          \
                    float4 u = uv[q];                                          \
                    hv[q] = half4(g / (1.0f + exp(-g)) * u);                   \
                }                                                              \
                *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) = hv;           \
            } else {                                                           \
                *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =               \
                    half2x4(*(device const float2x4*)(by + 32 * c));           \
            }                                                                  \
        }                                                                      \
        chunk0 += NK / 16;                                                     \
        by += NK;                                                              \
        if (SWIGLU) {                                                          \
            by2 += NK;                                                         \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
        threadgroup const half* lsma = sa + 4 * 64 * (sgitg % 2);              \
        threadgroup const half* lsmb = sb + 2 * 64 * (sgitg / 2);              \
        _Pragma("clang loop unroll(full)")                                     \
        for (short ik = 0; ik < NK / 8; ik++) {                                \
            simdgroup_barrier(mem_flags::mem_none);                            \
            for (short i = 0; i < 4; i++) {                                    \
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);             \
            }                                                                  \
            simdgroup_barrier(mem_flags::mem_none);                            \
            for (short i = 0; i < 2; i++) {                                    \
                simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);             \
            }                                                                  \
            simdgroup_barrier(mem_flags::mem_none);                            \
            _Pragma("clang loop unroll(full)")                                 \
            for (short i = 0; i < 8; i++) {                                    \
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]); \
            }                                                                  \
            lsma += 8 * 64;                                                    \
            lsmb += 4 * 64;                                                    \
        }                                                                      \
    }                                                                          \
    if (r0 + 64 <= n_out && r1 + 32 <= m) {                                    \
        device float* C = yg + (r0 + 32 * (sgitg & 1))                         \
            + (ulong)(r1 + 16 * (sgitg >> 1)) * n_out;                         \
        for (short i = 0; i < 8; i++) {                                        \
            simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (ulong)n_out * (i / 4), \
                            n_out, 0, false);                                  \
        }                                                                      \
    } else {                                                                   \
        threadgroup float* temp_str = shmem_f + sgitg * 64;                    \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
        for (short i = 0; i < 8; i++) {                                        \
            simdgroup_barrier(mem_flags::mem_threadgroup);                   \
            simdgroup_store(mc[i], temp_str, 8, 0, false);                     \
            simdgroup_barrier(mem_flags::mem_threadgroup);                   \
            const short cc0 = 8 * (i % 4) + 32 * (sgitg & 1);                  \
            const short rr0 = 8 * (i / 4) + 16 * (sgitg >> 1);                 \
            for (short e = tiitg % 32; e < 64; e += 32) {                      \
                const short cc = cc0 + (e % 8);                                \
                const short rr = rr0 + (e / 8);                                \
                if (cc < nr0 && rr < nr1) {                                    \
                    yg[(ulong)(r1 + rr) * n_out + r0 + cc] = temp_str[e];      \
                }                                                              \
            }                                                                  \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
    }                                                                          \
    }                                                                          \
}

DEFINE_MM_ID_LL_NK(mmll_id_q8_0, BlkQ8_0, 2, dqll_q8_0, (n_in / 32) * 34, 0, 32, 0, 0)
DEFINE_MM_ID_LL_NK(mmllg_id_q8_0, BlkQ8_0, 2, dqll_q8_0, (n_in / 32) * 34, 1, 32, 0, 0)
DEFINE_MM_ID_LL_NK(mmll_id_q2_k, BlkQ2K, 16, dqll_q2_k, (n_in / 256) * 84, 0, 32, 0, 0)
DEFINE_MM_ID_LL_NK(mmllg_id_q2_k, BlkQ2K, 16, dqll_q2_k, (n_in / 256) * 84, 1, 32, 0, 0)
DEFINE_MM_ID_LL_NK(mmll_id_q3_k, BlkQ3K, 16, dqll_q3_k, (n_in / 256) * 110, 0, 32, 0, 0)
DEFINE_MM_ID_LL_NK(mmllg_id_q3_k, BlkQ3K, 16, dqll_q3_k, (n_in / 256) * 110, 1, 32, 0, 0)
DEFINE_MM_ID_LL_NK(mmll_id_q4_k, BlkQ4K, 16, dqll_q4_k, (n_in / 256) * 144, 0, 32, 0, 0)
DEFINE_MM_ID_LL_NK(mmllg_id_q4_k, BlkQ4K, 16, dqll_q4_k, (n_in / 256) * 144, 1, 32, 0, 0)
DEFINE_MM_ID_LL_NK(mmll_id_q5_k, BlkQ5K, 16, dqll_q5_k, (n_in / 256) * 176, 0, 32, 0, 0)
DEFINE_MM_ID_LL_NK(mmllg_id_q5_k, BlkQ5K, 16, dqll_q5_k, (n_in / 256) * 176, 1, 32, 0, 0)
DEFINE_MM_ID_LL_NK(mmll_id_q6_k, BlkQ6K, 16, dqll_q6_k, (n_in / 256) * 210, 0, 32, 0, 0)
DEFINE_MM_ID_LL_NK(mmllg_id_q6_k, BlkQ6K, 16, dqll_q6_k, (n_in / 256) * 210, 1, 32, 0, 0)
DEFINE_MM_ID_LL_NK(mm64llg_id_q8_0, BlkQ8_0, 2, dqll_q8_0, (n_in / 32) * 34, 1, 64, 0, 0)
DEFINE_MM_ID_LL_NK(mm64llg_id_q2_k, BlkQ2K, 16, dqll_q2_k, (n_in / 256) * 84, 1, 64, 0, 0)
DEFINE_MM_ID_LL_NK(mm64llg_id_q3_k, BlkQ3K, 16, dqll_q3_k, (n_in / 256) * 110, 1, 64, 0, 0)
DEFINE_MM_ID_LL_NK(mm64llg_id_q4_k, BlkQ4K, 16, dqll_q4_k, (n_in / 256) * 144, 1, 64, 0, 0)
DEFINE_MM_ID_LL_NK(mm64llg_id_q5_k, BlkQ5K, 16, dqll_q5_k, (n_in / 256) * 176, 1, 64, 0, 0)
DEFINE_MM_ID_LL_NK(mm64llg_id_q6_k, BlkQ6K, 16, dqll_q6_k, (n_in / 256) * 210, 1, 64, 0, 0)
DEFINE_MM_ID_LL_NK(mm64ll_id_q8_0, BlkQ8_0, 2, dqll_q8_0, (n_in / 32) * 34, 0, 64, 0, 0)
DEFINE_MM_ID_LL_NK(mm64ll_id_q2_k, BlkQ2K, 16, dqll_q2_k, (n_in / 256) * 84, 0, 64, 0, 0)
DEFINE_MM_ID_LL_NK(mm64ll_id_q3_k, BlkQ3K, 16, dqll_q3_k, (n_in / 256) * 110, 0, 64, 0, 0)
DEFINE_MM_ID_LL_NK(mm64ll_id_q4_k, BlkQ4K, 16, dqll_q4_k, (n_in / 256) * 144, 0, 64, 0, 0)
DEFINE_MM_ID_LL_NK(mm64ll_id_q5_k, BlkQ5K, 16, dqll_q5_k, (n_in / 256) * 176, 0, 64, 0, 0)
DEFINE_MM_ID_LL_NK(mm64ll_id_q6_k, BlkQ6K, 16, dqll_q6_k, (n_in / 256) * 210, 0, 64, 0, 0)
DEFINE_MM_ID_LL_NK(mmll_id_q5_0, BlkQ5_0, 2, dqll_q5_0, (n_in / 32) * 22, 0, 32, 0, 0)
DEFINE_MM_ID_LL_NK(mmll_id_iq4_nl, BlkIQ4NL, 2, dqll_iq4_nl, (n_in / 32) * 18, 0, 32, 0, 0)
DEFINE_MM_ID_LL_NK(mmllg_id_q5_0, BlkQ5_0, 2, dqll_q5_0, (n_in / 32) * 22, 1, 32, 0, 0)
DEFINE_MM_ID_LL_NK(mmllg_id_iq4_nl, BlkIQ4NL, 2, dqll_iq4_nl, (n_in / 32) * 18, 1, 32, 0, 0)
DEFINE_MM_ID_LL_NK(mm64ll_id_q5_0, BlkQ5_0, 2, dqll_q5_0, (n_in / 32) * 22, 0, 64, 0, 0)
DEFINE_MM_ID_LL_NK(mm64ll_id_iq4_nl, BlkIQ4NL, 2, dqll_iq4_nl, (n_in / 32) * 18, 0, 64, 0, 0)
DEFINE_MM_ID_LL_NK(mm64llg_id_q5_0, BlkQ5_0, 2, dqll_q5_0, (n_in / 32) * 22, 1, 64, 0, 0)
DEFINE_MM_ID_LL_NK(mm64llg_id_iq4_nl, BlkIQ4NL, 2, dqll_iq4_nl, (n_in / 32) * 18, 1, 64, 0, 0)

// Down-projection with swiglu folded into the B staging: gate and up stay
// raw in y, the mm applies silu(g)*u while loading activations. Removes the
// standalone swiglu pass and one full-device barrier per MoE layer.
DEFINE_MM_ID_LL_NK(mmlls_id_q4_k, BlkQ4K, 16, dqll_q4_k, (n_in / 256) * 144, 0, 32, 1, 0)
// Fused gate+up in ONE dispatch: out cols [0, n_out/2) read expert weights
// from w (gate), the upper half from w2 (up) - one B staging per K step
// instead of two dispatches each re-reading the activations.
DEFINE_MM_ID_LL_NK(mmllgd_id_q4_k, BlkQ4K, 16, dqll_q4_k, (n_in / 256) * 144, 1, 32, 0, 1)

// Specialized BN=16 grouped MoE tile (64 output cols x 16 token rows per
// threadgroup). When average tokens per active expert <= 24, BN=32 wastes up
// to half of simdgroup_matrix slots and forces tail stores. With BN=16, each
// pair of SIMD groups owns one 8x8 token-row tile (mb[1], mc[4] per SIMD
// group), cutting wasted MMA work and B-staging bandwidth in half on sparse
// expert batches (PP128-PP512).
#define DEFINE_MM_ID_LL_BN16(NAME, BLOCK_T, NL, DQ, ROW_BYTES, GATHER, NK, SWIGLU) \
kernel void NAME(                                                              \
    device const uchar* w [[buffer(0)]],                                       \
    device const float* x [[buffer(1)]],                                       \
    device float* y [[buffer(2)]],                                             \
    constant uint& n_in [[buffer(3)]],                                         \
    constant uint& n_out [[buffer(4)]],                                        \
    constant ulong& w_off [[buffer(5)]],                                       \
    device const MmGroup* table [[buffer(6)]],                                 \
    constant ulong& estride [[buffer(7)]],                                     \
    device const uint* tok [[buffer(8)]],                                      \
    device const float* up_in [[buffer(9)]],                                   \
    device const uchar* w2 [[buffer(10)]],                                     \
    constant ulong& w2_off [[buffer(11)]],                                     \
    constant uint& b_stride [[buffer(12)]],                                    \
    uint3 tg [[threadgroup_position_in_grid]],                                 \
    uint3 tgd [[threadgroups_per_grid]],                                       \
    ushort tiitg [[thread_index_in_threadgroup]],                              \
    ushort sgitg [[simdgroup_index_in_threadgroup]])                           \
{                                                                              \
    MmGroup grp = table[tg.z];                                                 \
    for (uint r1 = tg.y * 16; r1 < grp.rows; r1 += tgd.y * 16) {               \
    threadgroup float shmem_f[(48 * NK) < 1536 ? 1536 : (48 * NK)];            \
    threadgroup half* sa = (threadgroup half*)shmem_f;                         \
    threadgroup half* sb = (threadgroup half*)shmem_f + 64 * NK;               \
    const uint r0 = tg.x * 64;                                                 \
    const uint m = grp.rows;                                                   \
    const uint bstr = SWIGLU ? b_stride : n_in;                                \
    device const float* xin = GATHER ? x : x + (ulong)grp.row0 * bstr;         \
    device float* yg = y + (ulong)grp.row0 * n_out;                            \
    const short nr0 = (n_out - r0 < 64) ? (short)(n_out - r0) : 64;            \
    const short nr1 = (m - r1 < 16) ? (short)(m - r1) : 16;                    \
    const short lr0 = ((short)(tiitg / 2) < nr0) ? (short)(tiitg / 2) : nr0 - 1; \
    const short lr1 = ((short)(tiitg / 4) < nr1) ? (short)(tiitg / 4) : nr1 - 1; \
    const short il0 = tiitg % 2;                                               \
    const ulong nb01 = (ulong)(ROW_BYTES);                                     \
    device const BLOCK_T* bx0 = (device const BLOCK_T*)                        \
        (w + w_off + (ulong)grp.expert * estride + nb01 * (r0 + lr0));         \
    const short iy = 8 * (tiitg % 4);                                          \
    const ulong brow = GATHER ? (ulong)tok[grp.row0 + r1 + lr1]                \
                              : (ulong)(r1 + lr1);                             \
    device const float* by = xin + brow * bstr + iy;                           \
    device const float* by2 = up_in;                                           \
    if (SWIGLU) {                                                              \
        by2 = up_in + ((ulong)grp.row0 + brow) * bstr + iy;                    \
    }                                                                          \
    simdgroup_half8x8 ma[4];                                                   \
    simdgroup_half8x8 mb[1];                                                   \
    simdgroup_float8x8 mc[4];                                                  \
    for (short i = 0; i < 4; i++) {                                            \
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);                   \
    }                                                                          \
    uint chunk0 = 0;                                                           \
    for (uint loop_k = 0; loop_k < n_in; loop_k += NK) {                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
        for (short c = 0; c < NK / 32; c++) {                                  \
            half4x4 temp_a;                                                    \
            uint cg = chunk0 + il0 * (NK / 32) + c;                            \
            DQ(bx0 + cg / NL, (short)(cg % NL), temp_a);                       \
            const short kc = il0 * (NK / 32) + c;                              \
            _Pragma("clang loop unroll(full)")                                 \
            for (short i = 0; i < 16; i++) {                                   \
                const short sx = 2 * kc + i / 8;                               \
                const short sy = (tiitg / 2) / 8;                              \
                const short lx = (tiitg / 2) % 8;                              \
                const short ly = i % 8;                                        \
                const short ib = 8 * sx + sy;                                  \
                *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4];          \
            }                                                                  \
        }                                                                      \
        if (tiitg < 64) {                                                      \
            for (short c = 0; c < NK / 32; c++) {                              \
                const short sx = tiitg % 4 + 4 * c;                            \
                const short sy = (tiitg / 4) / 8;                              \
                const short ly = (tiitg / 4) % 8;                              \
                const short ib = 2 * sx + sy;                                  \
                if (SWIGLU) {                                                  \
                    float2x4 gv = *(device const float2x4*)(by + 32 * c);      \
                    float2x4 uv = *(device const float2x4*)(by2 + 32 * c);     \
                    half2x4 hv;                                                \
                    _Pragma("clang loop unroll(full)")                         \
                    for (short q = 0; q < 2; q++) {                            \
                        float4 g = gv[q];                                      \
                        float4 u = uv[q];                                      \
                        hv[q] = half4(g / (1.0f + exp(-g)) * u);               \
                    }                                                          \
                    *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) = hv;       \
                } else {                                                       \
                    *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =           \
                        half2x4(*(device const float2x4*)(by + 32 * c));       \
                }                                                              \
            }                                                                  \
        }                                                                      \
        chunk0 += NK / 16;                                                     \
        by += NK;                                                              \
        if (SWIGLU) {                                                          \
            by2 += NK;                                                         \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
        threadgroup const half* lsma = sa + 4 * 64 * (sgitg % 2);              \
        threadgroup const half* lsmb = sb + 64 * (sgitg / 2);                  \
        _Pragma("clang loop unroll(full)")                                     \
        for (short ik = 0; ik < NK / 8; ik++) {                                \
            simdgroup_barrier(mem_flags::mem_none);                            \
            for (short i = 0; i < 4; i++) {                                    \
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);             \
            }                                                                  \
            simdgroup_barrier(mem_flags::mem_none);                            \
            simdgroup_load(mb[0], lsmb, 8, 0, false);                          \
            simdgroup_barrier(mem_flags::mem_none);                            \
            _Pragma("clang loop unroll(full)")                                 \
            for (short i = 0; i < 4; i++) {                                    \
                simdgroup_multiply_accumulate(mc[i], mb[0], ma[i], mc[i]);     \
            }                                                                  \
            lsma += 8 * 64;                                                    \
            lsmb += 2 * 64;                                                    \
        }                                                                      \
    }                                                                          \
    if (r0 + 64 <= n_out && r1 + 16 <= m) {                                    \
        device float* C = yg + (r0 + 32 * (sgitg & 1))                         \
            + (ulong)(r1 + 8 * (sgitg >> 1)) * n_out;                          \
        for (short i = 0; i < 4; i++) {                                        \
            simdgroup_store(mc[i], C + 8 * i, n_out, 0, false);                \
        }                                                                      \
    } else {                                                                   \
        threadgroup float* temp_str = shmem_f + sgitg * 64;                    \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
        for (short i = 0; i < 4; i++) {                                        \
            simdgroup_barrier(mem_flags::mem_threadgroup);                   \
            simdgroup_store(mc[i], temp_str, 8, 0, false);                     \
            simdgroup_barrier(mem_flags::mem_threadgroup);                   \
            const short cc0 = 8 * i + 32 * (sgitg & 1);                        \
            const short rr0 = 8 * (sgitg >> 1);                                \
            for (short e = tiitg % 32; e < 64; e += 32) {                      \
                const short cc = cc0 + (e % 8);                                \
                const short rr = rr0 + (e / 8);                                \
                if (cc < nr0 && rr < nr1) {                                    \
                    yg[(ulong)(r1 + rr) * n_out + r0 + cc] = temp_str[e];      \
                }                                                              \
            }                                                                  \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
    }                                                                          \
    }                                                                          \
}

#define STAGE_BLOCK_4_BN16(b_arg, blk_arg, swiglu) do {                         \
    const uint stage_b_ = (b_arg);                                              \
    const uint stage_blk_ = (blk_arg);                                          \
    const uint b = stage_b_;                                                    \
    const uint blk = stage_blk_;                                                \
        threadgroup half* sa = sab[b];                                          \
        threadgroup half* sb = sa + 64 * NK;                                    \
        uint chunk0 = blk * (NK / 16);                                          \
        for (short c = 0; c < NK / 32; c++) {                                   \
            half4x4 temp_a;                                                     \
            uint cg = chunk0 + il0 * (NK / 32) + c;                             \
            dqll_q4_k(bx0 + cg / 16, (short)(cg % 16), temp_a);                 \
            const short kc = il0 * (NK / 32) + c;                               \
            _Pragma("clang loop unroll(full)")                                  \
            for (short i = 0; i < 16; i++) {                                    \
                const short sx = 2 * kc + i / 8;                                \
                const short sy = (tiitg / 2) / 8;                               \
                const short lx = (tiitg / 2) % 8;                               \
                const short ly = i % 8;                                         \
                const short ib = 8 * sx + sy;                                   \
                *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4];           \
            }                                                                   \
        }                                                                       \
        if (tiitg < 64) {                                                       \
            device const float* byk = by + (ulong)blk * NK;                     \
            device const float* by2k = by2 + (ulong)blk * NK;                   \
            for (short c = 0; c < NK / 32; c++) {                               \
                const short sx = tiitg % 4 + 4 * c;                             \
                const short sy = (tiitg / 4) / 8;                               \
                const short ly = (tiitg / 4) % 8;                               \
                const short ib = 2 * sx + sy;                                   \
                if (swiglu) {                                                   \
                    float2x4 gv = *(device const float2x4*)(byk + 32 * c);      \
                    float2x4 uv = *(device const float2x4*)(by2k + 32 * c);     \
                    half2x4 hv;                                                 \
                    _Pragma("clang loop unroll(full)")                          \
                    for (short q = 0; q < 2; q++) {                             \
                        float4 g = gv[q];                                       \
                        float4 u = uv[q];                                       \
                        hv[q] = half4(g / (1.0f + exp(-g)) * u);                \
                    }                                                           \
                    *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) = hv;        \
                } else {                                                        \
                    *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =            \
                        half2x4(*(device const float2x4*)(byk + 32 * c));       \
                }                                                               \
            }                                                                   \
        }                                                                       \
} while (0)

#define DEFINE_MM_ID_PIPE_Q4K_BN16(NAME, GATHER, SWIGLU)                       \
kernel void NAME(                                                              \
    device const uchar* w [[buffer(0)]],                                       \
    device const float* x [[buffer(1)]],                                       \
    device float* y [[buffer(2)]],                                             \
    constant uint& n_in [[buffer(3)]],                                         \
    constant uint& n_out [[buffer(4)]],                                        \
    constant ulong& w_off [[buffer(5)]],                                       \
    device const MmGroup* table [[buffer(6)]],                                 \
    constant ulong& estride [[buffer(7)]],                                     \
    device const uint* tok [[buffer(8)]],                                      \
    device const float* up_in [[buffer(9)]],                                   \
    device const uchar* w2 [[buffer(10)]],                                     \
    constant ulong& w2_off [[buffer(11)]],                                     \
    constant uint& b_stride [[buffer(12)]],                                    \
    uint3 tg [[threadgroup_position_in_grid]],                                 \
    uint3 tgd [[threadgroups_per_grid]],                                       \
    ushort tiitg [[thread_index_in_threadgroup]],                              \
    ushort sgitg [[simdgroup_index_in_threadgroup]])                           \
{                                                                              \
    MmGroup grp = table[tg.z];                                                 \
    for (uint r1 = tg.y * 16; r1 < grp.rows; r1 += tgd.y * 16) {               \
    constexpr short NK = 32;                                                   \
    threadgroup float shmem_f[2560];                                           \
    threadgroup half* sab[2] = {                                               \
        (threadgroup half*)shmem_f,                                            \
        (threadgroup half*)shmem_f + 80 * NK,                                  \
    };                                                                         \
    const uint r0 = tg.x * 64;                                                 \
    const uint m = grp.rows;                                                   \
    const uint bstr = SWIGLU ? b_stride : n_in;                                \
    device const float* xin = GATHER ? x : x + (ulong)grp.row0 * bstr;         \
    device float* yg = y + (ulong)grp.row0 * n_out;                            \
    const short nr0 = (n_out - r0 < 64) ? (short)(n_out - r0) : 64;            \
    const short nr1 = (m - r1 < 16) ? (short)(m - r1) : 16;                    \
    const short lr0 = ((short)(tiitg / 2) < nr0) ? (short)(tiitg / 2) : nr0 - 1; \
    const short lr1 = ((short)(tiitg / 4) < nr1) ? (short)(tiitg / 4) : nr1 - 1; \
    const short il0 = tiitg % 2;                                               \
    const ulong nb01 = (ulong)((n_in / 256) * 144);                            \
    device const BlkQ4K* bx0 = (device const BlkQ4K*)                          \
        (w + w_off + (ulong)grp.expert * estride + nb01 * (r0 + lr0));         \
    const short iy = 8 * (tiitg % 4);                                          \
    const ulong brow = GATHER ? (ulong)tok[grp.row0 + r1 + lr1]                \
                              : (ulong)(r1 + lr1);                             \
    device const float* by = xin + brow * bstr + iy;                           \
    device const float* by2 = up_in;                                           \
    if (SWIGLU) {                                                              \
        by2 = up_in + ((ulong)grp.row0 + brow) * bstr + iy;                    \
    }                                                                          \
    simdgroup_half8x8 ma[4];                                                   \
    simdgroup_half8x8 mb[1];                                                   \
    simdgroup_float8x8 mc[4];                                                  \
    for (short i = 0; i < 4; i++) {                                            \
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);                   \
    }                                                                          \
    const uint nblk = n_in / NK;                                               \
    STAGE_BLOCK_4_BN16(0, 0, SWIGLU);                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    for (uint blk = 0; blk < nblk; blk++) {                                    \
        const uint cur = blk & 1;                                              \
        if (blk + 1 < nblk) {                                                  \
            STAGE_BLOCK_4_BN16(1 - cur, blk + 1, SWIGLU);                      \
        }                                                                      \
        threadgroup const half* sa = sab[cur];                                 \
        threadgroup const half* sb = sa + 64 * NK;                             \
        threadgroup const half* lsma = sa + 4 * 64 * (sgitg % 2);              \
        threadgroup const half* lsmb = sb + 64 * (sgitg / 2);                  \
        _Pragma("clang loop unroll(full)")                                     \
        for (short ik = 0; ik < NK / 8; ik++) {                                \
            simdgroup_barrier(mem_flags::mem_none);                            \
            for (short i = 0; i < 4; i++) {                                    \
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);             \
            }                                                                  \
            simdgroup_barrier(mem_flags::mem_none);                            \
            simdgroup_load(mb[0], lsmb, 8, 0, false);                          \
            simdgroup_barrier(mem_flags::mem_none);                            \
            _Pragma("clang loop unroll(full)")                                 \
            for (short i = 0; i < 4; i++) {                                    \
                simdgroup_multiply_accumulate(mc[i], mb[0], ma[i], mc[i]);     \
            }                                                                  \
            lsma += 8 * 64;                                                    \
            lsmb += 2 * 64;                                                    \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
    }                                                                          \
    if (r0 + 64 <= n_out && r1 + 16 <= m) {                                    \
        device float* C = yg + (r0 + 32 * (sgitg & 1))                         \
            + (ulong)(r1 + 8 * (sgitg >> 1)) * n_out;                          \
        for (short i = 0; i < 4; i++) {                                        \
            simdgroup_store(mc[i], C + 8 * i, n_out, 0, false);                \
        }                                                                      \
    } else {                                                                   \
        threadgroup float* temp_str = shmem_f + sgitg * 64;                    \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
        for (short i = 0; i < 4; i++) {                                        \
            simdgroup_barrier(mem_flags::mem_threadgroup);                   \
            simdgroup_store(mc[i], temp_str, 8, 0, false);                     \
            simdgroup_barrier(mem_flags::mem_threadgroup);                   \
            const short cc0 = 8 * i + 32 * (sgitg & 1);                        \
            const short rr0 = 8 * (sgitg >> 1);                                \
            for (short e = tiitg % 32; e < 64; e += 32) {                      \
                const short cc = cc0 + (e % 8);                                \
                const short rr = rr0 + (e / 8);                                \
                if (cc < nr0 && rr < nr1) {                                    \
                    yg[(ulong)(r1 + rr) * n_out + r0 + cc] = temp_str[e];      \
                }                                                              \
            }                                                                  \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
    }                                                                          \
    }                                                                          \
}

DEFINE_MM_ID_LL_BN16(mmll_id_q8_0_bn16, BlkQ8_0, 2, dqll_q8_0, (n_in / 32) * 34, 0, 32, 0)
DEFINE_MM_ID_LL_BN16(mmllg_id_q8_0_bn16, BlkQ8_0, 2, dqll_q8_0, (n_in / 32) * 34, 1, 32, 0)
DEFINE_MM_ID_LL_BN16(mmll_id_q2_k_bn16, BlkQ2K, 16, dqll_q2_k, (n_in / 256) * 84, 0, 32, 0)
DEFINE_MM_ID_LL_BN16(mmllg_id_q2_k_bn16, BlkQ2K, 16, dqll_q2_k, (n_in / 256) * 84, 1, 32, 0)
DEFINE_MM_ID_LL_BN16(mmll_id_q3_k_bn16, BlkQ3K, 16, dqll_q3_k, (n_in / 256) * 110, 0, 32, 0)
DEFINE_MM_ID_LL_BN16(mmllg_id_q3_k_bn16, BlkQ3K, 16, dqll_q3_k, (n_in / 256) * 110, 1, 32, 0)
DEFINE_MM_ID_LL_BN16(mmll_id_q4_k_bn16, BlkQ4K, 16, dqll_q4_k, (n_in / 256) * 144, 0, 32, 0)
DEFINE_MM_ID_LL_BN16(mmllg_id_q4_k_bn16, BlkQ4K, 16, dqll_q4_k, (n_in / 256) * 144, 1, 32, 0)
DEFINE_MM_ID_LL_BN16(mmll_id_q5_k_bn16, BlkQ5K, 16, dqll_q5_k, (n_in / 256) * 176, 0, 32, 0)
DEFINE_MM_ID_LL_BN16(mmllg_id_q5_k_bn16, BlkQ5K, 16, dqll_q5_k, (n_in / 256) * 176, 1, 32, 0)
DEFINE_MM_ID_LL_BN16(mmll_id_q6_k_bn16, BlkQ6K, 16, dqll_q6_k, (n_in / 256) * 210, 0, 32, 0)
DEFINE_MM_ID_LL_BN16(mmllg_id_q6_k_bn16, BlkQ6K, 16, dqll_q6_k, (n_in / 256) * 210, 1, 32, 0)
DEFINE_MM_ID_LL_BN16(mmll_id_q5_0_bn16, BlkQ5_0, 2, dqll_q5_0, (n_in / 32) * 22, 0, 32, 0)
DEFINE_MM_ID_LL_BN16(mmll_id_iq4_nl_bn16, BlkIQ4NL, 2, dqll_iq4_nl, (n_in / 32) * 18, 0, 32, 0)
DEFINE_MM_ID_LL_BN16(mmllg_id_q5_0_bn16, BlkQ5_0, 2, dqll_q5_0, (n_in / 32) * 22, 1, 32, 0)
DEFINE_MM_ID_LL_BN16(mmllg_id_iq4_nl_bn16, BlkIQ4NL, 2, dqll_iq4_nl, (n_in / 32) * 18, 1, 32, 0)
DEFINE_MM_ID_LL_BN16(mmlls_id_q4_k_bn16, BlkQ4K, 16, dqll_q4_k, (n_in / 256) * 144, 0, 32, 1)
DEFINE_MM_ID_PIPE_Q4K_BN16(mmllpg_id_q4_k_bn16, 1, 0)
DEFINE_MM_ID_PIPE_Q4K_BN16(mmllps_id_q4_k_bn16, 0, 1)

// One descriptor can end in a partial tile. Choose the number of token
// columns before entering the K loop so every matrix index is constant
// after unrolling, including for the last few hits of a sparse expert.
#define MMID_DEQUANT(T, FN)                                                     \
inline void mmid_dequant(device const T* w, short i, thread half4x4& dst) {     \
    FN(w, i, dst);                                                             \
}
MMID_DEQUANT(BlkQ2K, dqll_q2_k)
MMID_DEQUANT(BlkQ3K, dqll_q3_k)
MMID_DEQUANT(BlkQ4K, dqll_q4_k)
MMID_DEQUANT(BlkQ5K, dqll_q5_k)
MMID_DEQUANT(BlkQ6K, dqll_q6_k)
MMID_DEQUANT(BlkQ8_0, dqll_q8_0)
MMID_DEQUANT(BlkQ5_0, dqll_q5_0)
MMID_DEQUANT(BlkIQ4NL, dqll_iq4_nl)
#undef MMID_DEQUANT

// Share a block's scales and packed bit planes across K steps.
// The 32-element formats have no reusable planes.
struct DirectStripe {};
template<typename Block> struct MmidCache { using Type = DirectStripe; };
template<> struct MmidCache<BlkQ4K> { using Type = DenseQ4; };
template<> struct MmidCache<BlkQ6K> { using Type = DenseQ6; };

template<typename Block>
inline void dense_unpack(device const Block* block, ushort stripe,
                         thread DirectStripe& cache, thread half4x4& values) {
    mmid_dequant(block, short(stripe), values);
}

template<> struct MmidCache<BlkQ2K> { using Type = StripeQ2; };
template<> struct MmidCache<BlkQ3K> { using Type = StripeQ3; };

struct StripeQ5 { uint4 header, data, high; };
template<> struct MmidCache<BlkQ5K> { using Type = StripeQ5; };
inline void dense_unpack(device const BlkQ5K* block, ushort stripe,
                         thread StripeQ5& cache, thread half4x4& values) {
    if (stripe < 2) {
        cache.header = *(device const uint4*)block;
        cache.high = *(device const uint4*)(block->qh + 16 * (stripe & 1));
    }
    const half2 dm = as_type<half2>(cache.header.x);
    const uint shift = ((stripe / 2) % 4) * 8;
    const uint s = cache.header.y >> shift;
    const uint m = cache.header.z >> shift;
    const uint v = cache.header.w >> shift;
    const uint scale = stripe < 8 ? s & 63 : (v & 15) | ((s >> 2) & 48);
    const uint bias = stripe < 8 ? m & 63 : ((v >> 4) & 15) | ((m >> 2) & 48);
    if ((stripe & 2) == 0) {
        device const uchar* q = block->qs + (stripe / 4) * 32 + (stripe & 1) * 16;
        cache.data = *(device const uint4*)q;
    }
    const bool hi = (stripe & 2) != 0;
    const float d = float(dm.x) * float(scale);
    const float offset = float(dm.y) * float(bias);
    const uint4 bytes = ((cache.data >> (hi ? 4 : 0)) & 0x0f0f0f0fu)
                      | (((cache.high >> (stripe / 2)) & 0x01010101u) << 4);
    for (ushort i = 0; i < 4; ++i) values[i] = half4(d * unpack_u8x4(bytes[i], 0.h) - offset);
}

// 128 threads stage the 64 x 32 weights. Four lanes per live token load
// its activations. A cached stripe lives only for this token tile.
template<ushort Width, ushort NL, bool Swiglu, typename Block>
inline void mmid_stage(threadgroup half* tile, device const Block* w,
                       device const float* x, device const float* up,
                       uint k, ushort tid, thread typename MmidCache<Block>::Type& cache) {
    const uint stripe = 2 * k + (tid & 1);
    half4x4 values;
    dense_unpack(w + stripe / NL, stripe % NL, cache, values);
    const ushort dst = 8 * (tid / 2) + 1024 * (tid & 1);
    *(threadgroup half2x4*)(tile + dst) = half2x4(values[0], values[1]);
    *(threadgroup half2x4*)(tile + dst + 512) = half2x4(values[2], values[3]);
    if (tid < Width * 4) {
        const ushort col = tid / 4;
        const ushort offset = 64 * (4 * (tid % 4) + col / 8) + 8 * (col % 8);
        const float2x4 g = *(device const float2x4*)(x + k * 32);
        half2x4 b;
        if (Swiglu) {
            const float2x4 u = *(device const float2x4*)(up + k * 32);
            for (short i = 0; i < 2; ++i) {
                b[i] = half4(g[i] / (1.f + exp(-g[i])) * u[i]);
            }
        } else {
            b = half2x4(g);
        }
        *(threadgroup half2x4*)(tile + 2048 + offset) = b;
    }
}

// A 32-column tile splits both dimensions over four SIMD groups. On a
// narrow tile all four groups work on different weight rows instead.
template<ushort Width, ushort NL, bool Swiglu, bool Gate, typename Block>
inline void mmid_tile(threadgroup float* scratch, device const uchar* weights,
                      device const uchar* second, uint row_bytes,
                      device const float* x, device const float* up,
                      device float* y, uint n_in, uint n_out,
                      ushort rows, ushort cols, ushort tid, ushort sg) {
    constexpr ushort A = Width == 32 ? 4 : 2;
    // A 17-24 token group still uses one strip per SIMD group.
    // Keeping all three 8-token blocks together avoids padding to 32.
    constexpr ushort B = Width == 32 ? 2 : Width / 8;
    const ushort a0 = Width == 32 ? 4 * (sg & 1) : 2 * sg;
    const ushort b0 = Width == 32 ? 2 * (sg >> 1) : 0;
    threadgroup half* tile = (threadgroup half*)scratch;
    simdgroup_float8x8 c[A * B];
    for (short i = 0; i < A * B; ++i) {
        c[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }
    // Each SIMD group owns A weight tiles. With Gate enabled the
    // second half projects up for the same neurons as the first half.
    constexpr ushort half_rows = 4 * A;
    const ushort wr = tid / 2;
    const ushort neuron = Gate ? wr % half_rows + half_rows * (wr / (2 * half_rows)) : wr;
    device const uchar* src = Gate && (wr & half_rows) ? second : weights;
    device const Block* w = (device const Block*)
        (src + (ulong)min(neuron, ushort(rows - 1)) * row_bytes);
    typename MmidCache<Block>::Type cache;
    const uint blocks = n_in / 32;
    mmid_stage<Width, NL, Swiglu>(tile, w, x, up, 0, tid, cache);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < blocks; ++k) {
        if (k + 1 < blocks) {
            mmid_stage<Width, NL, Swiglu>(tile + ((k + 1) & 1) * 3072, w, x, up,
                                          k + 1, tid, cache);
        }
        threadgroup const half* cur = tile + (k & 1) * 3072;
        threadgroup const half* sa = cur + 64 * a0;
        threadgroup const half* sb = cur + 2048 + 64 * b0;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            simdgroup_half8x8 a[A], b[B];
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < A; ++i) {
                simdgroup_load(a[i], sa + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < B; ++i) {
                simdgroup_load(b[i], sb + 64 * i, 8, 0, true);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma clang loop unroll(full)
            for (short i = 0; i < A * B; ++i) {
                simdgroup_multiply_accumulate(c[i], a[i % A], b[i / A], c[i]);
            }
            sa += 512;
            sb += 256;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Keep the barrier schedule uniform over the threadgroup. Full
    // tiles go straight to the output. Each SIMD group has a private
    // 8 x 8 scratch tile for individually masked stores at either edge.
    threadgroup float* tmp = scratch + sg * 64;
    #pragma clang loop unroll(full)
    for (short z = 0; z < (Gate ? A / 2 : A) * B; ++z) {
        constexpr short step = Gate ? A / 2 : A;
        const ushort i = z % step + (z / step) * A;
        if (Gate) gate_product(c[i], c[i + step]);
        const ushort r = 8 * ((Gate ? a0 / 2 : a0) + z % step);
        const ushort t = 8 * (b0 + z / step);
        if (rows == (Gate ? 32 : 64) && cols == Width) {
            simdgroup_store(c[i], y + (ulong)t * n_out + r, n_out, 0, true);
        } else {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(c[i], tmp, 8, 0, true);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (ushort j = tid % 32; j < 64; j += 32) {
                if (r + j % 8 < rows && t + j / 8 < cols) {
                    y[(ulong)(t + j / 8) * n_out + r + j % 8] = tmp[j];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#define DEFINE_MM_ID_PIPE(NAME, BLOCK_T, NL, ROW_BYTES, GATHER, SWIGLU, GATE)         \
kernel void NAME(                                                                     \
    device const uchar* w [[buffer(0)]],                                              \
    device const float* x [[buffer(1)]],                                              \
    device float* y [[buffer(2)]],                                                    \
    constant uint& n_in [[buffer(3)]],                                                \
    constant uint& n_out [[buffer(4)]],                                               \
    constant ulong& w_off [[buffer(5)]],                                              \
    device const MmGroup* table [[buffer(6)]],                                        \
    constant ulong& estride [[buffer(7)]],                                            \
    device const uint* tok [[buffer(8)]],                                             \
    device const float* up_in [[buffer(9)]],                                          \
    device const uchar* w2 [[buffer(10)]],                                            \
    constant ulong& w2_off [[buffer(11)]],                                            \
    constant uint& b_stride [[buffer(12)]],                                           \
    uint3 tg [[threadgroup_position_in_grid]],                                        \
    uint3 tgd [[threadgroups_per_grid]],                                              \
    ushort tiitg [[thread_index_in_threadgroup]],                                     \
    ushort sgitg [[simdgroup_index_in_threadgroup]])                                  \
{                                                                                     \
    threadgroup float scratch[3072];                                                  \
    const MmGroup grp = table[tg.z];                                                  \
    constexpr ushort block_rows = GATE ? 32 : 64;                                     \
    const uint r0 = tg.x * block_rows;                                                \
    const ushort rows = min(uint(block_rows), n_out - r0);                            \
    const uint stride = SWIGLU ? b_stride : n_in;                                     \
    const uint row_bytes = ROW_BYTES;                                                 \
    const ulong offset = (ulong)grp.expert * estride + (ulong)row_bytes * r0;         \
    device const uchar* weights = w + w_off + offset;                                 \
    device const uchar* second = GATE ? w2 + w2_off + offset : weights;               \
    for (uint r1 = tg.y * 32; r1 < grp.rows; r1 += tgd.y * 32) {                      \
        const ushort cols = min(32u, grp.rows - r1);                                  \
        const uint t = grp.row0 + r1 + min(uint(tiitg / 4), uint(cols) - 1);          \
        const ulong pos = (ulong)(GATHER ? tok[t] : t) * stride + 8 * (tiitg % 4);    \
        device const float* input = x + pos;                                          \
        device const float* up = SWIGLU ? up_in + pos : up_in;                        \
        device float* output = y + (ulong)(grp.row0 + r1) * n_out + r0;               \
        if (MMID_NARROW && cols <= 8) {                                               \
            mmid_tile<8, NL, SWIGLU, GATE, BLOCK_T>(scratch, weights, second,         \
                row_bytes, input, up, output, n_in, n_out, rows, cols, tiitg, sgitg); \
        } else if (MMID_NARROW && cols <= 16) {                                       \
            mmid_tile<16, NL, SWIGLU, GATE, BLOCK_T>(scratch, weights, second,        \
                row_bytes, input, up, output, n_in, n_out, rows, cols, tiitg, sgitg); \
        } else if (MMID_NARROW && cols <= 24) {                                       \
            mmid_tile<24, NL, SWIGLU, GATE, BLOCK_T>(scratch, weights, second,        \
                row_bytes, input, up, output, n_in, n_out, rows, cols, tiitg, sgitg); \
        } else {                                                                      \
            mmid_tile<32, NL, SWIGLU, GATE, BLOCK_T>(scratch, weights, second,        \
                row_bytes, input, up, output, n_in, n_out, rows, cols, tiitg, sgitg); \
        }                                                                             \
    }                                                                                 \
}

#define DEFINE_MM_ID_PIPE_BN16(NAME, BLOCK_T, NL, DQ, ROW_BYTES, GATHER, SWIGLU) \
kernel void NAME(                                                              \
    device const uchar* w [[buffer(0)]],                                       \
    device const float* x [[buffer(1)]],                                       \
    device float* y [[buffer(2)]],                                             \
    constant uint& n_in [[buffer(3)]],                                         \
    constant uint& n_out [[buffer(4)]],                                        \
    constant ulong& w_off [[buffer(5)]],                                       \
    device const MmGroup* table [[buffer(6)]],                                 \
    constant ulong& estride [[buffer(7)]],                                     \
    device const uint* tok [[buffer(8)]],                                      \
    device const float* up_in [[buffer(9)]],                                   \
    device const uchar* w2 [[buffer(10)]],                                     \
    constant ulong& w2_off [[buffer(11)]],                                     \
    constant uint& b_stride [[buffer(12)]],                                    \
    uint3 tg [[threadgroup_position_in_grid]],                                 \
    uint3 tgd [[threadgroups_per_grid]],                                       \
    ushort tiitg [[thread_index_in_threadgroup]],                              \
    ushort sgitg [[simdgroup_index_in_threadgroup]])                           \
{                                                                              \
    MmGroup grp = table[tg.z];                                                 \
    for (uint r1 = tg.y * 16; r1 < grp.rows; r1 += tgd.y * 16) {               \
    constexpr short NK = 32;                                                   \
    threadgroup float shmem_f[2560];                                           \
    threadgroup half* sab[2] = {                                               \
        (threadgroup half*)shmem_f,                                            \
        (threadgroup half*)shmem_f + 80 * NK,                                  \
    };                                                                         \
    const uint r0 = tg.x * 64;                                                 \
    const uint m = grp.rows;                                                   \
    const uint bstr = SWIGLU ? b_stride : n_in;                                \
    device const float* xin = GATHER ? x : x + (ulong)grp.row0 * bstr;         \
    device float* yg = y + (ulong)grp.row0 * n_out;                            \
    const short nr0 = (n_out - r0 < 64) ? (short)(n_out - r0) : 64;            \
    const short nr1 = (m - r1 < 16) ? (short)(m - r1) : 16;                    \
    const short lr0 = ((short)(tiitg / 2) < nr0) ? (short)(tiitg / 2) : nr0 - 1; \
    const short lr1 = ((short)(tiitg / 4) < nr1) ? (short)(tiitg / 4) : nr1 - 1; \
    const short il0 = tiitg % 2;                                               \
    const ulong nb01 = (ulong)(ROW_BYTES);                                     \
    device const BLOCK_T* bx0 = (device const BLOCK_T*)                        \
        (w + w_off + (ulong)grp.expert * estride + nb01 * (r0 + lr0));         \
    const short iy = 8 * (tiitg % 4);                                          \
    const ulong brow = GATHER ? (ulong)tok[grp.row0 + r1 + lr1]                \
                              : (ulong)(r1 + lr1);                             \
    device const float* by = xin + brow * bstr + iy;                           \
    device const float* by2 = up_in;                                           \
    if (SWIGLU) {                                                              \
        by2 = up_in + ((ulong)grp.row0 + brow) * bstr + iy;                    \
    }                                                                          \
    simdgroup_half8x8 ma[4];                                                   \
    simdgroup_half8x8 mb[1];                                                   \
    simdgroup_float8x8 mc[4];                                                  \
    for (short i = 0; i < 4; i++) {                                            \
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);                   \
    }                                                                          \
    const uint nblk = n_in / NK;                                               \
    {                                                                          \
        threadgroup half* sa = sab[0];                                         \
        threadgroup half* sb = sa + 64 * NK;                                   \
        for (short c = 0; c < NK / 32; c++) {                                  \
            half4x4 temp_a;                                                    \
            uint cg = il0 * (NK / 32) + c;                                     \
            DQ(bx0 + cg / NL, (short)(cg % NL), temp_a);                       \
            const short kc = il0 * (NK / 32) + c;                              \
            _Pragma("clang loop unroll(full)")                                 \
            for (short i = 0; i < 16; i++) {                                   \
                const short sx = 2 * kc + i / 8;                               \
                const short sy = (tiitg / 2) / 8;                              \
                const short lx = (tiitg / 2) % 8;                              \
                const short ly = i % 8;                                        \
                const short ib = 8 * sx + sy;                                  \
                *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4];          \
            }                                                                  \
        }                                                                      \
        if (tiitg < 64) {                                                      \
            for (short c = 0; c < NK / 32; c++) {                              \
                const short sx = tiitg % 4 + 4 * c;                            \
                const short sy = (tiitg / 4) / 8;                              \
                const short ly = (tiitg / 4) % 8;                              \
                const short ib = 2 * sx + sy;                                  \
                if (SWIGLU) {                                                  \
                    float2x4 gv = *(device const float2x4*)(by + 32 * c);      \
                    float2x4 uv = *(device const float2x4*)(by2 + 32 * c);     \
                    half2x4 hv;                                                \
                    _Pragma("clang loop unroll(full)")                         \
                    for (short q = 0; q < 2; q++) {                            \
                        float4 g = gv[q];                                      \
                        float4 u = uv[q];                                      \
                        hv[q] = half4(g / (1.0f + exp(-g)) * u);               \
                    }                                                          \
                    *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) = hv;       \
                } else {                                                       \
                    *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =           \
                        half2x4(*(device const float2x4*)(by + 32 * c));      \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    for (uint blk = 0; blk < nblk; blk++) {                                    \
        const uint cur = blk & 1;                                              \
        if (blk + 1 < nblk) {                                                  \
            const uint nb_i = 1 - cur;                                         \
            const uint nblk_i = blk + 1;                                       \
            threadgroup half* sa = sab[nb_i];                                  \
            threadgroup half* sb = sa + 64 * NK;                               \
            uint chunk0 = nblk_i * (NK / 16);                                  \
            for (short c = 0; c < NK / 32; c++) {                              \
                half4x4 temp_a;                                                \
                uint cg = chunk0 + il0 * (NK / 32) + c;                        \
                DQ(bx0 + cg / NL, (short)(cg % NL), temp_a);                   \
                const short kc = il0 * (NK / 32) + c;                          \
                _Pragma("clang loop unroll(full)")                             \
                for (short i = 0; i < 16; i++) {                               \
                    const short sx = 2 * kc + i / 8;                           \
                    const short sy = (tiitg / 2) / 8;                          \
                    const short lx = (tiitg / 2) % 8;                          \
                    const short ly = i % 8;                                    \
                    const short ib = 8 * sx + sy;                              \
                    *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4];      \
                }                                                              \
            }                                                                  \
            if (tiitg < 64) {                                                  \
                device const float* byk = by + (ulong)nblk_i * NK;             \
                device const float* by2k = by2 + (ulong)nblk_i * NK;           \
                for (short c = 0; c < NK / 32; c++) {                          \
                    const short sx = tiitg % 4 + 4 * c;                        \
                    const short sy = (tiitg / 4) / 8;                          \
                    const short ly = (tiitg / 4) % 8;                          \
                    const short ib = 2 * sx + sy;                              \
                    if (SWIGLU) {                                              \
                        float2x4 gv = *(device const float2x4*)(byk + 32 * c); \
                        float2x4 uv = *(device const float2x4*)(by2k + 32 * c);\
                        half2x4 hv;                                            \
                        _Pragma("clang loop unroll(full)")                     \
                        for (short q = 0; q < 2; q++) {                        \
                            float4 g = gv[q];                                  \
                            float4 u = uv[q];                                  \
                            hv[q] = half4(g / (1.0f + exp(-g)) * u);           \
                        }                                                      \
                        *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) = hv;   \
                    } else {                                                   \
                        *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =       \
                            half2x4(*(device const float2x4*)(byk + 32 * c));  \
                    }                                                          \
                }                                                              \
            }                                                                  \
        }                                                                      \
        threadgroup const half* sa = sab[cur];                                 \
        threadgroup const half* sb = sa + 64 * NK;                             \
        threadgroup const half* lsma = sa + 4 * 64 * (sgitg % 2);              \
        threadgroup const half* lsmb = sb + 64 * (sgitg / 2);                  \
        _Pragma("clang loop unroll(full)")                                     \
        for (short ik = 0; ik < NK / 8; ik++) {                                \
            simdgroup_barrier(mem_flags::mem_none);                            \
            for (short i = 0; i < 4; i++) {                                    \
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);             \
            }                                                                  \
            simdgroup_barrier(mem_flags::mem_none);                            \
            simdgroup_load(mb[0], lsmb, 8, 0, false);                          \
            simdgroup_barrier(mem_flags::mem_none);                            \
            _Pragma("clang loop unroll(full)")                                 \
            for (short i = 0; i < 4; i++) {                                    \
                simdgroup_multiply_accumulate(mc[i], mb[0], ma[i], mc[i]);     \
            }                                                                  \
            lsma += 8 * 64;                                                    \
            lsmb += 2 * 64;                                                    \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
    }                                                                          \
    if (r0 + 64 <= n_out && r1 + 16 <= m) {                                    \
        device float* C = yg + (r0 + 32 * (sgitg & 1))                         \
            + (ulong)(r1 + 8 * (sgitg >> 1)) * n_out;                          \
        for (short i = 0; i < 4; i++) {                                        \
            simdgroup_store(mc[i], C + 8 * i, n_out, 0, false);                \
        }                                                                      \
    } else {                                                                   \
        threadgroup float* temp_str = shmem_f + sgitg * 64;                    \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
        for (short i = 0; i < 4; i++) {                                        \
            simdgroup_barrier(mem_flags::mem_threadgroup);                     \
            simdgroup_store(mc[i], temp_str, 8, 0, false);                     \
            simdgroup_barrier(mem_flags::mem_threadgroup);                     \
            const short cc0 = 8 * i + 32 * (sgitg & 1);                        \
            const short rr0 = 8 * (sgitg >> 1);                                \
            for (short e = tiitg % 32; e < 64; e += 32) {                      \
                const short cc = cc0 + (e % 8);                                \
                const short rr = rr0 + (e / 8);                                \
                if (cc < nr0 && rr < nr1) {                                    \
                    yg[(ulong)(r1 + rr) * n_out + r0 + cc] = temp_str[e];      \
                }                                                              \
            }                                                                  \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
    }                                                                          \
    }                                                                          \
}

// BN=32 pipelined gather + swiglu-down + unpipelined swiglu-down fallbacks
DEFINE_MM_ID_PIPE(mmllpg_id_q2_k, BlkQ2K, 16, (n_in / 256) * 84, 1, 0, 0)
DEFINE_MM_ID_PIPE(mmllpg_id_q3_k, BlkQ3K, 16, (n_in / 256) * 110, 1, 0, 0)
DEFINE_MM_ID_PIPE(mmllpg_id_q4_k, BlkQ4K, 16, (n_in / 256) * 144, 1, 0, 0)
DEFINE_MM_ID_PIPE(mmllpg_id_q5_k, BlkQ5K, 16, (n_in / 256) * 176, 1, 0, 0)
DEFINE_MM_ID_PIPE(mmllpg_id_q6_k, BlkQ6K, 16, (n_in / 256) * 210, 1, 0, 0)
DEFINE_MM_ID_PIPE(mmllpg_id_q8_0, BlkQ8_0, 2, (n_in / 32) * 34, 1, 0, 0)
DEFINE_MM_ID_PIPE(mmllpg_id_q5_0, BlkQ5_0, 2, (n_in / 32) * 22, 1, 0, 0)

DEFINE_MM_ID_PIPE(mmllp_gate_up_id_q2_k, BlkQ2K, 16, (n_in / 256) * 84, 1, 0, 1)
DEFINE_MM_ID_PIPE(mmllp_gate_up_id_q4_k, BlkQ4K, 16, (n_in / 256) * 144, 1, 0, 1)
DEFINE_MM_ID_PIPE(mmllp_id_q3_k, BlkQ3K, 16, (n_in / 256) * 110, 0, 0, 0)
DEFINE_MM_ID_PIPE(mmllp_id_q4_k, BlkQ4K, 16, (n_in / 256) * 144, 0, 0, 0)
DEFINE_MM_ID_PIPE(mmllp_id_q5_k, BlkQ5K, 16, (n_in / 256) * 176, 0, 0, 0)
DEFINE_MM_ID_PIPE(mmllp_id_q6_k, BlkQ6K, 16, (n_in / 256) * 210, 0, 0, 0)
DEFINE_MM_ID_PIPE(mmllp_id_q8_0, BlkQ8_0, 2, (n_in / 32) * 34, 0, 0, 0)
DEFINE_MM_ID_PIPE(mmllp_id_q5_0, BlkQ5_0, 2, (n_in / 32) * 22, 0, 0, 0)
DEFINE_MM_ID_PIPE(mmllp_id_iq4_nl, BlkIQ4NL, 2, (n_in / 32) * 18, 0, 0, 0)

DEFINE_MM_ID_PIPE(mmllps_id_q2_k, BlkQ2K, 16, (n_in / 256) * 84, 0, 1, 0)
DEFINE_MM_ID_PIPE(mmllps_id_q3_k, BlkQ3K, 16, (n_in / 256) * 110, 0, 1, 0)
DEFINE_MM_ID_PIPE(mmllps_id_q4_k, BlkQ4K, 16, (n_in / 256) * 144, 0, 1, 0)
DEFINE_MM_ID_PIPE(mmllps_id_q5_k, BlkQ5K, 16, (n_in / 256) * 176, 0, 1, 0)
DEFINE_MM_ID_PIPE(mmllps_id_q6_k, BlkQ6K, 16, (n_in / 256) * 210, 0, 1, 0)
DEFINE_MM_ID_PIPE(mmllps_id_q8_0, BlkQ8_0, 2, (n_in / 32) * 34, 0, 1, 0)

DEFINE_MM_ID_LL_NK(mmlls_id_q2_k, BlkQ2K, 16, dqll_q2_k, (n_in / 256) * 84, 0, 32, 1, 0)
DEFINE_MM_ID_LL_NK(mmlls_id_q3_k, BlkQ3K, 16, dqll_q3_k, (n_in / 256) * 110, 0, 32, 1, 0)
DEFINE_MM_ID_LL_NK(mmlls_id_q5_k, BlkQ5K, 16, dqll_q5_k, (n_in / 256) * 176, 0, 32, 1, 0)
DEFINE_MM_ID_LL_NK(mmlls_id_q6_k, BlkQ6K, 16, dqll_q6_k, (n_in / 256) * 210, 0, 32, 1, 0)
DEFINE_MM_ID_LL_NK(mmlls_id_q8_0, BlkQ8_0, 2, dqll_q8_0, (n_in / 32) * 34, 0, 32, 1, 0)

// BN=16 pipelined gather + swiglu-down + unpipelined swiglu-down fallbacks
DEFINE_MM_ID_PIPE_BN16(mmllpg_id_q2_k_bn16, BlkQ2K, 16, dqll_q2_k, (n_in / 256) * 84, 1, 0)
DEFINE_MM_ID_PIPE_BN16(mmllpg_id_q3_k_bn16, BlkQ3K, 16, dqll_q3_k, (n_in / 256) * 110, 1, 0)
DEFINE_MM_ID_PIPE_BN16(mmllpg_id_q5_k_bn16, BlkQ5K, 16, dqll_q5_k, (n_in / 256) * 176, 1, 0)
DEFINE_MM_ID_PIPE_BN16(mmllpg_id_q6_k_bn16, BlkQ6K, 16, dqll_q6_k, (n_in / 256) * 210, 1, 0)
DEFINE_MM_ID_PIPE_BN16(mmllpg_id_q8_0_bn16, BlkQ8_0, 2, dqll_q8_0, (n_in / 32) * 34, 1, 0)

DEFINE_MM_ID_PIPE_BN16(mmllps_id_q2_k_bn16, BlkQ2K, 16, dqll_q2_k, (n_in / 256) * 84, 0, 1)
DEFINE_MM_ID_PIPE_BN16(mmllps_id_q3_k_bn16, BlkQ3K, 16, dqll_q3_k, (n_in / 256) * 110, 0, 1)
DEFINE_MM_ID_PIPE_BN16(mmllps_id_q5_k_bn16, BlkQ5K, 16, dqll_q5_k, (n_in / 256) * 176, 0, 1)
DEFINE_MM_ID_PIPE_BN16(mmllps_id_q6_k_bn16, BlkQ6K, 16, dqll_q6_k, (n_in / 256) * 210, 0, 1)
DEFINE_MM_ID_PIPE_BN16(mmllps_id_q8_0_bn16, BlkQ8_0, 2, dqll_q8_0, (n_in / 32) * 34, 0, 1)

DEFINE_MM_ID_LL_BN16(mmlls_id_q2_k_bn16, BlkQ2K, 16, dqll_q2_k, (n_in / 256) * 84, 0, 32, 1)
DEFINE_MM_ID_LL_BN16(mmlls_id_q3_k_bn16, BlkQ3K, 16, dqll_q3_k, (n_in / 256) * 110, 0, 32, 1)
DEFINE_MM_ID_LL_BN16(mmlls_id_q5_k_bn16, BlkQ5K, 16, dqll_q5_k, (n_in / 256) * 176, 0, 32, 1)
DEFINE_MM_ID_LL_BN16(mmlls_id_q6_k_bn16, BlkQ6K, 16, dqll_q6_k, (n_in / 256) * 210, 0, 32, 1)
DEFINE_MM_ID_LL_BN16(mmlls_id_q8_0_bn16, BlkQ8_0, 2, dqll_q8_0, (n_in / 32) * 34, 0, 32, 1)

// Store sin/cos once per position, before any per-layer rotation. The
// caller uses the model's base only for standard, unscaled frequencies.
kernel void rope_table(
    device float2* out [[buffer(0)]],
    constant float& theta [[buffer(1)]],
    constant uint& first [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint i [[thread_index_in_threadgroup]],
    uint pairs [[threads_per_threadgroup]])
{
    const float angle = float(first + row) * pow(theta, -float(i) / float(pairs));
    out[(ulong)row * pairs + i] = float2(sin(angle), cos(angle));
}

// Per-head RMSNorm + NEOX RoPE for freshly projected q/k, and the f16 store
// of k and v into the cache - everything decode needs between the qkv matmul
// and attention, so all of it can sit in the same command buffer.
//
// One SIMD group per head. A lane owns two NEOX pairs (p, p+32), which
// covers the 128-wide head exactly: elements p, p+64, p+32, p+96. The mean
// square folds with simd_sum. Heads are q first, then k (normed, roped,
// stored to cache), then v (stored only).
struct QkPrepArgs {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint kv_dim;
    float eps;
    uint pos;
    uint has_qk_norm;
    uint rot_dim;   // rotary width; == head_dim for full rope
    ulong k_base;
    ulong v_base;
    uint has_bias;
    uint rope_norm; // 1 = adjacent-pair NORM RoPE (Llama 3.x), 0 = split-half NeoX
};

// Rotary for one head already loaded as e[0..3].
// - NeoX (ROPE_NORM == 0): lane owns elements (lane, lane+32, lane+64, lane+96).
//   Full rotary (rot_h == 64): pairs (lane, lane+64) and (lane+32, lane+96).
//   Partial (rot_h == 32): pair (lane, lane+32) only.
// - NORM (ROPE_NORM != 0): lane owns adjacent pairs (2*lane, 2*lane+1) and
//   (64+2*lane, 64+2*lane+1). Pair 0 rotates with rope[lane] (always < rot_h),
//   pair 1 rotates with rope[lane+32] when rot_h == 64.
// Contract the cosine term in each component. Reassociating the second
// product can change which experts win a close routing decision.
#define QK_PREP_ROPE(ROT_H, ROPE_NORM)                                           \
    if ((ROPE_NORM) != 0) {                                                      \
        float2 r0 = rope[lane];                                                  \
        float t0 = precise::fma(e0, r0.y, -e1 * r0.x);                           \
        float t1 = precise::fma(e1, r0.y, e0 * r0.x);                            \
        e0 = t0; e1 = t1;                                                        \
        if ((ROT_H) == 64) {                                                     \
            float2 r1 = rope[lane + 32];                                         \
            float t2 = precise::fma(e2, r1.y, -e3 * r1.x);                       \
            float t3 = precise::fma(e3, r1.y, e2 * r1.x);                        \
            e2 = t2; e3 = t3;                                                    \
        }                                                                        \
    } else if ((ROT_H) == 64) {                                                  \
        float2 r0 = rope[lane];                                                  \
        float2 r1 = rope[lane + 32];                                             \
        float t0 = precise::fma(e0, r0.y, -e2 * r0.x);                           \
        float t2 = precise::fma(e2, r0.y, e0 * r0.x);                            \
        float t1 = precise::fma(e1, r1.y, -e3 * r1.x);                           \
        float t3 = precise::fma(e3, r1.y, e1 * r1.x);                            \
        e0 = t0; e2 = t2; e1 = t1; e3 = t3;                                      \
    } else {                                                                     \
        float2 r0 = rope[lane];                                                  \
        float t0 = precise::fma(e0, r0.y, -e1 * r0.x);                           \
        float t1 = precise::fma(e1, r0.y, e0 * r0.x);                            \
        e0 = t0; e1 = t1;                                                        \
    }

// Q/K normalization reduces contiguous float4 stripes, even for split-half
// rotation where each lane owns four nonadjacent elements.
template<typename Bias>
inline float qk_scale128(device const float* x, Bias bias, uint off,
                         bool has_bias, uint lane, float eps) {
    const uint i = 4 * lane;
    float4 v = *(device const float4*)(x + i);
    if (has_bias) {
        v += float4(bias[off + i], bias[off + i + 1], bias[off + i + 2], bias[off + i + 3]);
    }
    return rsqrt(simd_sum(dot(v, v)) / 128.f + eps);
}

// Round the normalized activation before applying its learned scale.
inline float qk_normalized(float x, float scale, float w) {
    return precise::fma(x, scale, 0.f) * w;
}

// NEOX models stage Q as half in tiled attention. Round at the same
// boundary in single-token, verification and batch paths. Interleaved
// rotary embeddings keep their full-precision query contract.
inline float qk_query(float value, uint rope_norm) {
    return rope_norm ? value : float(half(value));
}

// For a 64-element head each SIMD lane owns exactly one rotary pair.
// Q and K use the same layout in the one-row and batched encoders.
inline void qk_rotate64(device float* x, device half* keys,
                        constant QkPrepArgs& a, constant float* w,
                        constant float* bias, uint off, uint lane,
                        float2 rope, bool query) {
    const uint i = a.rope_norm ? 2 * lane : lane;
    const uint j = a.rope_norm ? i + 1 : lane + 32;
    float lo = x[i], hi = x[j];
    if (a.has_bias) {
        lo += bias[off + i];
        hi += bias[off + j];
    }
    if (a.has_qk_norm) {
        const float scale = rsqrt(simd_sum(lo * lo + hi * hi) / 64.f + a.eps);
        lo = qk_normalized(lo, scale, w[i]);
        hi = qk_normalized(hi, scale, w[j]);
    }
    const float p = precise::fma(lo, rope.y, -hi * rope.x);
    const float q = precise::fma(hi, rope.y, lo * rope.x);
    if (query) {
        x[i] = qk_query(p, a.rope_norm);
        x[j] = qk_query(q, a.rope_norm);
    } else {
        keys[i] = half(p);
        keys[j] = half(q);
    }
}

kernel void qk_prep(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device half* cache [[buffer(3)]],
    constant QkPrepArgs& a [[buffer(4)]],
    constant float* qw [[buffer(5)]],
    constant float* kw [[buffer(6)]],
    constant float2* rope [[buffer(7)]],
    constant float* qb [[buffer(8)]],
    constant float* kb [[buffer(9)]],
    constant float* vb [[buffer(10)]],
    uint hid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint hd = a.head_dim;
    uint rot_h = a.rot_dim / 2;
    if (hid >= a.n_heads + a.n_kv_heads) {
        // v head: optional bias, narrow to half and store.
        uint kvh = hid - a.n_heads - a.n_kv_heads;
        device const float* src = v + kvh * hd;
        device half* dst = cache + a.v_base + (ulong)a.pos * a.kv_dim + kvh * hd;
        for (uint e = lane; e < hd; e += 32) {
            float val = src[e];
            if (a.has_bias != 0) val += vb[kvh * hd + e];
            dst[e] = (half)val;
        }
        return;
    }
    bool is_q = hid < a.n_heads;
    device float* xh = is_q ? (q + hid * hd) : (k + (hid - a.n_heads) * hd);
    constant float* w = is_q ? qw : kw;
    constant float* bias = is_q ? qb : kb;
    uint boff = is_q ? hid * hd : (hid - a.n_heads) * hd;
    if (hd == 64) {
        device half* keys = cache + a.k_base + (ulong)a.pos * a.kv_dim;
        qk_rotate64(xh, keys + (is_q ? 0 : boff), a, w, bias, boff, lane, rope[lane], is_q);
        return;
    }
    uint i0 = a.rope_norm != 0 ? 2 * lane : lane;
    uint i1 = a.rope_norm != 0 ? 2 * lane + 1 : lane + 32;
    uint i2 = a.rope_norm != 0 ? 64 + 2 * lane : lane + 64;
    uint i3 = a.rope_norm != 0 ? 64 + 2 * lane + 1 : lane + 96;
    float e0 = xh[i0];
    float e1 = xh[i1];
    float e2 = xh[i2];
    float e3 = xh[i3];
    if (a.has_bias != 0) {
        e0 += bias[boff + i0];
        e1 += bias[boff + i1];
        e2 += bias[boff + i2];
        e3 += bias[boff + i3];
    }
    if (a.has_qk_norm != 0) {
        const float scale = qk_scale128(xh, bias, boff, a.has_bias, lane, a.eps);
        e0 = qk_normalized(e0, scale, w[i0]);
        e1 = qk_normalized(e1, scale, w[i1]);
        e2 = qk_normalized(e2, scale, w[i2]);
        e3 = qk_normalized(e3, scale, w[i3]);
    }
    QK_PREP_ROPE(rot_h, a.rope_norm)
    if (is_q) {
        xh[i0] = qk_query(e0, a.rope_norm);
        xh[i1] = qk_query(e1, a.rope_norm);
        xh[i2] = qk_query(e2, a.rope_norm);
        xh[i3] = qk_query(e3, a.rope_norm);
    } else {
        uint kvh = hid - a.n_heads;
        device half* dst = cache + a.k_base + (ulong)a.pos * a.kv_dim + kvh * hd;
        dst[i0] = (half)e0;
        dst[i1] = (half)e1;
        dst[i2] = (half)e2;
        dst[i3] = (half)e3;
    }
}

// The batched form of qk_prep for prefill: one threadgroup per (head, row),
// each row at its own position with its own rope table. Same math as the
// single-token kernel; the batch dimension only moves base pointers.
kernel void qk_prep_batch(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device half* cache [[buffer(3)]],
    constant QkPrepArgs& a [[buffer(4)]],
    constant float* qw [[buffer(5)]],
    constant float* kw [[buffer(6)]],
    device const float2* ropes [[buffer(7)]],
    constant float* qb [[buffer(8)]],
    constant float* kb [[buffer(9)]],
    constant float* vb [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint hid = tg.x;
    uint row = tg.y;
    uint hd = a.head_dim;
    uint rot_h = a.rot_dim / 2;
    uint q_dim = a.n_heads * hd;
    uint pos = a.pos + row; // a.pos carries the chunk base
    device const float2* rope = ropes + row * rot_h;
    if (hid >= a.n_heads + a.n_kv_heads) {
        uint kvh = hid - a.n_heads - a.n_kv_heads;
        device const float* src = v + row * a.kv_dim + kvh * hd;
        device half* dst = cache + a.v_base + (ulong)pos * a.kv_dim + kvh * hd;
        for (uint e = lane; e < hd; e += 32) {
            float val = src[e];
            if (a.has_bias != 0) val += vb[kvh * hd + e];
            dst[e] = (half)val;
        }
        return;
    }
    bool is_q = hid < a.n_heads;
    device float* xh = is_q
        ? (q + row * q_dim + hid * hd)
        : (k + row * a.kv_dim + (hid - a.n_heads) * hd);
    constant float* w = is_q ? qw : kw;
    constant float* bias = is_q ? qb : kb;
    uint boff = is_q ? hid * hd : (hid - a.n_heads) * hd;
    if (hd == 64) {
        device half* keys = cache + a.k_base + (ulong)pos * a.kv_dim;
        qk_rotate64(xh, keys + (is_q ? 0 : boff), a, w, bias, boff, lane, rope[lane], is_q);
        return;
    }
    uint i0 = a.rope_norm != 0 ? 2 * lane : lane;
    uint i1 = a.rope_norm != 0 ? 2 * lane + 1 : lane + 32;
    uint i2 = a.rope_norm != 0 ? 64 + 2 * lane : lane + 64;
    uint i3 = a.rope_norm != 0 ? 64 + 2 * lane + 1 : lane + 96;
    float e0 = xh[i0];
    float e1 = xh[i1];
    float e2 = xh[i2];
    float e3 = xh[i3];
    if (a.has_bias != 0) {
        e0 += bias[boff + i0];
        e1 += bias[boff + i1];
        e2 += bias[boff + i2];
        e3 += bias[boff + i3];
    }
    if (a.has_qk_norm != 0) {
        const float scale = qk_scale128(xh, bias, boff, a.has_bias, lane, a.eps);
        e0 = qk_normalized(e0, scale, w[i0]);
        e1 = qk_normalized(e1, scale, w[i1]);
        e2 = qk_normalized(e2, scale, w[i2]);
        e3 = qk_normalized(e3, scale, w[i3]);
    }
    QK_PREP_ROPE(rot_h, a.rope_norm)
    if (is_q) {
        xh[i0] = qk_query(e0, a.rope_norm);
        xh[i1] = qk_query(e1, a.rope_norm);
        xh[i2] = qk_query(e2, a.rope_norm);
        xh[i3] = qk_query(e3, a.rope_norm);
    } else {
        uint kvh = hid - a.n_heads;
        device half* dst = cache + a.k_base + (ulong)pos * a.kv_dim + kvh * hd;
        dst[i0] = (half)e0;
        dst[i1] = (half)e1;
        dst[i2] = (half)e2;
        dst[i3] = (half)e3;
    }
}

// The grouped tile-matmul: one dispatch runs EVERY expert group of a MoE
// prefill stage. Grid: (col tiles, row tiles up to the largest group,
// groups). A group table maps each z-slice to its expert's weights and its
// contiguous rows in the gathered activation buffer; threadgroups whose row
// tile lies past their group's rows exit whole (the guard is uniform per
// threadgroup, so the barriers inside never diverge).
//
// This replaces ~400 dispatches per layer-chunk with 3 - the driver's
// per-dispatch scheduling of those was measured at 3.4 s of an 8.8 s 235B
// prefill.
#define DEFINE_MM_ID(NAME, DQ16, ROW_BYTES)                                    \
kernel void NAME(                                                              \
    device const uchar* w [[buffer(0)]],                                       \
    device const float* x [[buffer(1)]],                                       \
    device float* y [[buffer(2)]],                                             \
    constant uint& n_in [[buffer(3)]],                                         \
    constant uint& n_out [[buffer(4)]],                                        \
    constant ulong& w_off [[buffer(5)]],                                       \
    device const MmGroup* table [[buffer(6)]],                                 \
    constant ulong& estride [[buffer(7)]],                                     \
    uint3 tg [[threadgroup_position_in_grid]],                                 \
    uint tid [[thread_index_in_threadgroup]],                                  \
    uint sg [[simdgroup_index_in_threadgroup]])                                \
{                                                                              \
    const uint BM = 32, BN = 32, BK = 32;                                      \
    MmGroup grp = table[tg.z];                                                 \
    uint j0 = tg.y * BN;                                                       \
    if (j0 >= grp.rows) {                                                      \
        return;                                                                \
    }                                                                          \
    uint i0 = tg.x * BM;                                                       \
    device const uchar* we = w + w_off + (ulong)grp.expert * estride;          \
    device const float* xg = x + (ulong)grp.row0 * n_in;                       \
    device float* yg = y + (ulong)grp.row0 * n_out;                            \
    threadgroup half As[BM * BK];                                              \
    threadgroup half Bs[BK * BN];                                              \
    threadgroup float Cs[BM * BN];                                             \
    simdgroup_float8x8 c[4];                                                   \
    for (uint t = 0; t < 4; t++) {                                             \
        c[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);                \
    }                                                                          \
    for (uint k0 = 0; k0 < n_in; k0 += BK) {                                   \
        for (uint idx = tid; idx < BM * BK / 16; idx += 128) {                 \
            uint row = idx / 2;                                                \
            uint part = idx % 2;                                               \
            uint ri = min(i0 + row, n_out - 1);                                \
            device const uchar* rp = we + (ulong)ri * (ROW_BYTES);             \
            DQ16(rp, k0 + part * 16, As + row * BK + part * 16);               \
        }                                                                      \
        for (uint idx = tid; idx < BN * (BK / 4); idx += 128) {                \
            uint j = idx % BN;                                                 \
            uint k4 = idx / BN;                                                \
            uint jj = j0 + j;                                                  \
            float4 xv = (jj < grp.rows)                                        \
                ? *(device const float4*)(xg + (ulong)jj * n_in + k0 + k4 * 4) \
                : float4(0.0f);                                                \
            Bs[(k4 * 4 + 0) * BN + j] = (half)xv.x;                            \
            Bs[(k4 * 4 + 1) * BN + j] = (half)xv.y;                            \
            Bs[(k4 * 4 + 2) * BN + j] = (half)xv.z;                            \
            Bs[(k4 * 4 + 3) * BN + j] = (half)xv.w;                            \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
        for (uint kk = 0; kk < BK; kk += 8) {                                  \
            simdgroup_half8x8 a;                                               \
            simdgroup_load(a, As + sg * 8 * BK + kk, BK);                      \
            for (uint t = 0; t < 4; t++) {                                     \
                simdgroup_half8x8 b;                                           \
                simdgroup_load(b, Bs + kk * BN + t * 8, BN);                   \
                simdgroup_multiply_accumulate(c[t], a, b, c[t]);               \
            }                                                                  \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
    }                                                                          \
    for (uint t = 0; t < 4; t++) {                                             \
        simdgroup_store(c[t], Cs + sg * 8 * BN + t * 8, BN);                   \
    }                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    for (uint idx = tid; idx < BM * BN; idx += 128) {                          \
        uint i = i0 + idx / BN;                                                \
        uint j = j0 + idx % BN;                                                \
        if (i < n_out && j < grp.rows) {                                       \
            yg[(ulong)j * n_out + i] = Cs[idx];                                \
        }                                                                      \
    }                                                                          \
}

DEFINE_MM_ID(mmid_q8_0, dq16_q8_0, (n_in / 32) * 34)
DEFINE_MM_ID(mmid_q2_k, dq16_q2_k, (n_in / 256) * 84)
DEFINE_MM_ID(mmid_q3_k, dq16_q3_k, (n_in / 256) * 110)
DEFINE_MM_ID(mmid_q4_k, dq16_q4_k, (n_in / 256) * 144)
DEFINE_MM_ID(mmid_q5_k, dq16_q5_k, (n_in / 256) * 176)
DEFINE_MM_ID(mmid_q6_k, dq16_q6_k, (n_in / 256) * 210)

// Decode attention for one query head, flash style: never materialise the
// score vector, keep a running max and denominator and rescale the
// accumulator when a new maximum arrives.
//
// The cache is half precision and the offsets into it are element indices,
// not buffer offsets: binding at an offset would drag in Metal's alignment
// rules for a number that depends on the session's context capacity.
//
// One threadgroup per query head, four SIMD groups inside it, and each SIMD
// group walks every fourth cached position. head_dim is 128, so a lane owns
// exactly four output dimensions and the whole accumulator lives in
// registers: no threadgroup traffic until the four groups merge at the end.
//
// The merge is the standard one: with per-group maxima m_s and sums d_s, the
// combined result is sum_s(acc_s * exp(m_s - M)) / sum_s(d_s * exp(m_s - M)).
constant constexpr uint ATTN_SIMDS = 4;
constant constexpr uint ATTN_LANE_DIMS = 4;

kernel void attend(
    device const half* k [[buffer(0)]],
    device const half* v [[buffer(1)]],
    device const float* q [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& kv_dim [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& n_pos [[buffer(6)]],
    constant uint& group [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant ulong& k_base [[buffer(9)]],
    constant ulong& v_base [[buffer(10)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float t_acc[ATTN_SIMDS * 128];
    threadgroup float t_max[ATTN_SIMDS];
    threadgroup float t_den[ATTN_SIMDS];

    uint kv_head = qh / group;
    device const float4* qh4 =
        (device const float4*)(q + qh * head_dim);
    float4 qv = qh4[lane];

    float run_max = -INFINITY;
    float run_den = 0.0f;
    float4 acc = float4(0.0f);

    for (uint t = sg; t < n_pos; t += ATTN_SIMDS) {
        ulong at = (ulong)t * kv_dim + (ulong)kv_head * head_dim;
        float4 kv4 = float4(((device const half4*)(k + k_base + at))[lane]);
        float s = simd_sum(dot(qv, kv4)) * scale;
        if (s > run_max) {
            float r = exp(run_max - s);
            // The first position starts from -inf, where the rescale is 0/0;
            // the denominator being zero is the marker for that.
            if (run_den > 0.0f) {
                acc *= r;
                run_den *= r;
            } else {
                acc = float4(0.0f);
            }
            run_max = s;
        }
        float p = exp(s - run_max);
        run_den += p;
        float4 vv4 = float4(((device const half4*)(v + v_base + at))[lane]);
        acc += p * vv4;
    }

    ((threadgroup float4*)(t_acc + sg * 128))[lane] = acc;
    if (lane == 0) {
        t_max[sg] = run_max;
        t_den[sg] = run_den;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < head_dim) {
        float m = -INFINITY;
        for (uint s = 0; s < ATTN_SIMDS; s++) m = max(m, t_max[s]);
        float num = 0.0f;
        float den = 0.0f;
        for (uint s = 0; s < ATTN_SIMDS; s++) {
            float wgt = t_den[s] > 0.0f ? exp(t_max[s] - m) : 0.0f;
            num += t_acc[s * 128 + tid] * wgt;
            den += t_den[s] * wgt;
        }
        out[qh * head_dim + tid] = num / max(den, FLT_MIN);
    }
}

kernel void attend_s8(
    device const half* k [[buffer(0)]],
    device const half* v [[buffer(1)]],
    device const float* q [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& kv_dim [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& n_pos [[buffer(6)]],
    constant uint& group [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant ulong& k_base [[buffer(9)]],
    constant ulong& v_base [[buffer(10)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float t_acc[8 * 128];
    threadgroup float t_max[8];
    threadgroup float t_den[8];

    uint kv_head = qh / group;
    device const float4* qh4 =
        (device const float4*)(q + qh * head_dim);
    float4 qv = qh4[lane];

    float run_max = -INFINITY;
    float run_den = 0.0f;
    float4 acc = float4(0.0f);

    for (uint t = sg; t < n_pos; t += 8u) {
        ulong at = (ulong)t * kv_dim + (ulong)kv_head * head_dim;
        float4 kv4 = float4(((device const half4*)(k + k_base + at))[lane]);
        float s = simd_sum(dot(qv, kv4)) * scale;
        if (s > run_max) {
            float r = exp(run_max - s);
            // The first position starts from -inf, where the rescale is 0/0;
            // the denominator being zero is the marker for that.
            if (run_den > 0.0f) {
                acc *= r;
                run_den *= r;
            } else {
                acc = float4(0.0f);
            }
            run_max = s;
        }
        float p = exp(s - run_max);
        run_den += p;
        float4 vv4 = float4(((device const half4*)(v + v_base + at))[lane]);
        acc += p * vv4;
    }

    ((threadgroup float4*)(t_acc + sg * 128))[lane] = acc;
    if (lane == 0) {
        t_max[sg] = run_max;
        t_den[sg] = run_den;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < head_dim) {
        float m = -INFINITY;
        for (uint s = 0; s < 8u; s++) m = max(m, t_max[s]);
        float num = 0.0f;
        float den = 0.0f;
        for (uint s = 0; s < 8u; s++) {
            float wgt = t_den[s] > 0.0f ? exp(t_max[s] - m) : 0.0f;
            num += t_acc[s * 128 + tid] * wgt;
            den += t_den[s] * wgt;
        }
        out[qh * head_dim + tid] = num / max(den, FLT_MIN);
    }
}

kernel void attend_s16(
    device const half* k [[buffer(0)]],
    device const half* v [[buffer(1)]],
    device const float* q [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& kv_dim [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& n_pos [[buffer(6)]],
    constant uint& group [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant ulong& k_base [[buffer(9)]],
    constant ulong& v_base [[buffer(10)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float t_acc[16 * 128];
    threadgroup float t_max[16];
    threadgroup float t_den[16];

    uint kv_head = qh / group;
    device const float4* qh4 =
        (device const float4*)(q + qh * head_dim);
    float4 qv = qh4[lane];

    float run_max = -INFINITY;
    float run_den = 0.0f;
    float4 acc = float4(0.0f);

    for (uint t = sg; t < n_pos; t += 16u) {
        ulong at = (ulong)t * kv_dim + (ulong)kv_head * head_dim;
        float4 kv4 = float4(((device const half4*)(k + k_base + at))[lane]);
        float s = simd_sum(dot(qv, kv4)) * scale;
        if (s > run_max) {
            float r = exp(run_max - s);
            // The first position starts from -inf, where the rescale is 0/0;
            // the denominator being zero is the marker for that.
            if (run_den > 0.0f) {
                acc *= r;
                run_den *= r;
            } else {
                acc = float4(0.0f);
            }
            run_max = s;
        }
        float p = exp(s - run_max);
        run_den += p;
        float4 vv4 = float4(((device const half4*)(v + v_base + at))[lane]);
        acc += p * vv4;
    }

    ((threadgroup float4*)(t_acc + sg * 128))[lane] = acc;
    if (lane == 0) {
        t_max[sg] = run_max;
        t_den[sg] = run_den;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < head_dim) {
        float m = -INFINITY;
        for (uint s = 0; s < 16u; s++) m = max(m, t_max[s]);
        float num = 0.0f;
        float den = 0.0f;
        for (uint s = 0; s < 16u; s++) {
            float wgt = t_den[s] > 0.0f ? exp(t_max[s] - m) : 0.0f;
            num += t_acc[s * 128 + tid] * wgt;
            den += t_den[s] * wgt;
        }
        out[qh * head_dim + tid] = num / max(den, FLT_MIN);
    }
}

kernel void attend_s32(
    device const half* k [[buffer(0)]],
    device const half* v [[buffer(1)]],
    device const float* q [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& kv_dim [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& n_pos [[buffer(6)]],
    constant uint& group [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant ulong& k_base [[buffer(9)]],
    constant ulong& v_base [[buffer(10)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float t_acc[32 * 128];
    threadgroup float t_max[32];
    threadgroup float t_den[32];

    uint kv_head = qh / group;
    device const float4* qh4 =
        (device const float4*)(q + qh * head_dim);
    float4 qv = qh4[lane];

    float run_max = -INFINITY;
    float run_den = 0.0f;
    float4 acc = float4(0.0f);

    for (uint t = sg; t < n_pos; t += 32u) {
        ulong at = (ulong)t * kv_dim + (ulong)kv_head * head_dim;
        float4 kv4 = float4(((device const half4*)(k + k_base + at))[lane]);
        float s = simd_sum(dot(qv, kv4)) * scale;
        if (s > run_max) {
            float r = exp(run_max - s);
            // The first position starts from -inf, where the rescale is 0/0;
            // the denominator being zero is the marker for that.
            if (run_den > 0.0f) {
                acc *= r;
                run_den *= r;
            } else {
                acc = float4(0.0f);
            }
            run_max = s;
        }
        float p = exp(s - run_max);
        run_den += p;
        float4 vv4 = float4(((device const half4*)(v + v_base + at))[lane]);
        acc += p * vv4;
    }

    ((threadgroup float4*)(t_acc + sg * 128))[lane] = acc;
    if (lane == 0) {
        t_max[sg] = run_max;
        t_den[sg] = run_den;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < head_dim) {
        float m = -INFINITY;
        for (uint s = 0; s < 32u; s++) m = max(m, t_max[s]);
        float num = 0.0f;
        float den = 0.0f;
        for (uint s = 0; s < 32u; s++) {
            float wgt = t_den[s] > 0.0f ? exp(t_max[s] - m) : 0.0f;
            num += t_acc[s * 128 + tid] * wgt;
            den += t_den[s] * wgt;
        }
        out[qh * head_dim + tid] = num / max(den, FLT_MIN);
    }
}

// Decode attention in llama.cpp's flash_attn_ext_vec structure (MIT): each
// SIMD group keeps FOUR positions in flight (ty picks the position, the 8
// tx lanes split the 128-wide head), the Q*K dot reduces over 8 lanes in 3
// shuffles instead of a full 32-lane simd_sum per position, and the online
// softmax rescales the accumulator once per 4-position block instead of on
// every new maximum. Bindings and grid identical to `attend` above; the
// cross-SIMD-group merge at the end is the same code.
kernel void attend_mv(
    device const half* k [[buffer(0)]],
    device const half* v [[buffer(1)]],
    device const float* q [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& kv_dim [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& first_pos [[buffer(6)]],
    constant uint& group [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant ulong& k_base [[buffer(9)]],
    constant ulong& v_base [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n_pos = first_pos + tg.y;
    const uint qh = tg.x;
    q += (ulong)tg.y * grid.x * head_dim;
    out += (ulong)tg.y * grid.x * head_dim;
    threadgroup float4 blocks[ATTN_SIMDS * 32];
    threadgroup float* t_acc = (threadgroup float*)blocks;
    threadgroup float t_max[ATTN_SIMDS];
    threadgroup float t_den[ATTN_SIMDS];

    const uint tx = lane % 8;
    const uint ty = lane / 8;

    uint kv_head = qh / group;
    device const float4* qh4 = (device const float4*)(q + qh * head_dim);
    if (n_pos <= 32) {
        // One SIMD group owns a complete 128-element query. Each lane
        // retains one score, then broadcasts its softmax weight.
        if (sg != 0) return;
        const uint index = kv_head * head_dim + lane * 4;
        const float4 query = qh4[lane];
        float score = -INFINITY;
        for (uint i = 0; i < n_pos; ++i) {
            const float4 key = float4(*(device const half4*)(k + k_base + index + (ulong)i * kv_dim));
            const float dot_qk = simd_sum(dot(key, query));
            if (i == lane) score = dot_qk * scale;
        }
        const float weight = exp(score - simd_max(score));
        const float sum = simd_sum(weight);
        float4 result = 0.f;
        for (uint i = 0; i < n_pos; ++i) {
            const float4 value = float4(*(device const half4*)(v + v_base + index + (ulong)i * kv_dim));
            result += value * simd_shuffle(weight, i);
        }
        ((device float4*)(out + qh * head_dim))[lane] = result * (1.f / sum);
        return;
    }
    if (n_pos <= 32 * ATTN_SIMDS) {
        // One SIMD group handles 32 positions. A lane retains one score
        // and broadcasts its softmax weight for the value accumulation.
        const uint start = sg * 32;
        const uint count = min(32u, n_pos - min(start, n_pos));
        const uint index = kv_head * head_dim + lane * 4;
        const float4 query = qh4[lane];
        float score = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32; ++i) {
            const uint pos = min(start + i, n_pos - 1);
            const float4 key = float4(*(device const half4*)(k + k_base + index + (ulong)pos * kv_dim));
            const float dot_qk = simd_sum(dot(key, query));
            if (i == lane && i < count) score = dot_qk * scale;
        }
        const float local_max = simd_max(score);
        const float weight = count == 0 ? 0.f : exp(score - local_max);
        const float sum = simd_sum(weight);
        float4 result = 0.f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32; ++i) {
            const uint pos = min(start + i, n_pos - 1);
            const float4 value = float4(*(device const half4*)(v + v_base + index + (ulong)pos * kv_dim));
            result += value * simd_shuffle(weight, i);
        }
        device float4* dst = (device float4*)(out + qh * head_dim);
        // Store the four partials of each float4 in adjacent lanes.
        // Empty groups carry zero mass and a negative infinity.
        blocks[lane * ATTN_SIMDS + sg] = result;
        if (lane == 0) {
            t_max[sg] = local_max;
            t_den[sg] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float block_max = lane < ATTN_SIMDS ? t_max[lane] : -INFINITY;
        const float scale_out = exp(block_max - simd_max(block_max));
        const float inv = 1.f / simd_sum(lane < ATTN_SIMDS ? t_den[lane] * scale_out : 0.f);
        // Eight columns per SIMD group. Combine (0+1)+(2+3), preserving
        // the previous reduction order without eight full-width sums.
        const ushort part = lane & 3;
        const uint column = sg * 8 + lane / 4;
        float4 total = blocks[sg * 32 + lane] * simd_shuffle(scale_out, part);
        total += simd_shuffle_xor(total, ushort(1));
        total += simd_shuffle_xor(total, ushort(2));
        if (part == 0) dst[column] = total * inv;
        return;
    }
    float4 qs[4];
    for (uint ii = 0; ii < 4; ii++) {
        qs[ii] = qh4[ii * 8 + tx];
    }

    float M = -3.0e38f / 2;
    float S = 0.0f;
    float4 lo[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};

    for (uint t0 = sg * 4; t0 < n_pos; t0 += ATTN_SIMDS * 4) {
        uint t = t0 + ty;
        bool valid = t < n_pos;
        uint tc = valid ? t : n_pos - 1;
        ulong at = (ulong)tc * kv_dim + (ulong)kv_head * head_dim;
        device const half4* kr = (device const half4*)(k + k_base + at);
        float partial = 0.0f;
        for (uint ii = 0; ii < 4; ii++) {
            partial += dot(qs[ii], float4(kr[ii * 8 + tx]));
        }
        partial += simd_shuffle_down(partial, 4);
        partial += simd_shuffle_down(partial, 2);
        partial += simd_shuffle_down(partial, 1);
        // Scores of the 4 in-flight positions, visible to every lane.
        float s0 = simd_shuffle(partial, 0) * scale;
        float s1 = simd_shuffle(partial, 8) * scale;
        float s2 = simd_shuffle(partial, 16) * scale;
        float s3 = simd_shuffle(partial, 24) * scale;
        if (t0 + 0 >= n_pos) s0 = -INFINITY;
        if (t0 + 1 >= n_pos) s1 = -INFINITY;
        if (t0 + 2 >= n_pos) s2 = -INFINITY;
        if (t0 + 3 >= n_pos) s3 = -INFINITY;

        float Mnew = max(M, max(max(s0, s1), max(s2, s3)));
        float ms = exp(M - Mnew);
        float vs0 = exp(s0 - Mnew);
        float vs1 = exp(s1 - Mnew);
        float vs2 = exp(s2 - Mnew);
        float vs3 = exp(s3 - Mnew);
        M = Mnew;
        S = S * ms + vs0 + vs1 + vs2 + vs3;

        float vsy = ty == 0 ? vs0 : (ty == 1 ? vs1 : (ty == 2 ? vs2 : vs3));
        device const half4* vr = (device const half4*)(v + v_base + at);
        for (uint ii = 0; ii < 4; ii++) {
            lo[ii] = lo[ii] * ms + vsy * float4(vr[ii * 8 + tx]);
        }
    }

    // Fold the four position streams: same tx, ty 1..3 into ty 0.
    for (uint ii = 0; ii < 4; ii++) {
        lo[ii].x += simd_shuffle_down(lo[ii].x, 16);
        lo[ii].y += simd_shuffle_down(lo[ii].y, 16);
        lo[ii].z += simd_shuffle_down(lo[ii].z, 16);
        lo[ii].w += simd_shuffle_down(lo[ii].w, 16);
        lo[ii].x += simd_shuffle_down(lo[ii].x, 8);
        lo[ii].y += simd_shuffle_down(lo[ii].y, 8);
        lo[ii].z += simd_shuffle_down(lo[ii].z, 8);
        lo[ii].w += simd_shuffle_down(lo[ii].w, 8);
    }
    if (ty == 0) {
        for (uint ii = 0; ii < 4; ii++) {
            ((threadgroup float4*)(t_acc + sg * 128))[ii * 8 + tx] = lo[ii];
        }
    }
    if (lane == 0) {
        t_max[sg] = M;
        t_den[sg] = S;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < head_dim) {
        float m = -INFINITY;
        for (uint s = 0; s < ATTN_SIMDS; s++) m = max(m, t_max[s]);
        float num = 0.0f;
        float den = 0.0f;
        for (uint s = 0; s < ATTN_SIMDS; s++) {
            float wgt = t_den[s] > 0.0f ? exp(t_max[s] - m) : 0.0f;
            num += t_acc[s * 128 + tid] * wgt;
            den += t_den[s] * wgt;
        }
        out[qh * head_dim + tid] = num / max(den, FLT_MIN);
    }
}

// Split each KV head's positions across several threadgroups. Up to four
// adjacent query heads share a single K/V load, with independent online
// softmax states. The caller never groups queries across KV boundaries.
template <ushort D, ushort H, bool Final, typename Vec, typename Key>
inline void attend_slice(
    device const Key* k, device const Key* v, device const Vec* q,
    device Vec* part_acc, uint kv_dim, uint n_pos, uint group, float scale,
    device float2* part_md, uint nsplit, uint gid, uint sg, uint lane,
    threadgroup Vec* sums, threadgroup float2* stats)
{
    constexpr ushort groups = 8;
    constexpr ushort width = sizeof(Vec) / sizeof(float);
    constexpr ushort vectors = D / (32 * width);
    const uint head = (gid / nsplit) * H;
    const uint sp = gid % nsplit;
    const uint per = (n_pos + nsplit - 1) / nsplit;
    const uint start = sp * per;
    const uint end = min(start + per, n_pos);
    const uint kv_head = head / group;

    Vec query[H][vectors], acc[H][vectors];
    float mx[H], den[H];
    for (ushort h = 0; h < H; ++h) {
        mx[h] = -INFINITY;
        den[h] = 0.0f;
        for (ushort i = 0; i < vectors; ++i) {
            query[h][i] = q[(head + h) * (D / width) + lane + 32 * i];
            acc[h][i] = Vec(0.0f);
        }
    }
    for (uint t = start + sg; t < end; t += groups) {
        const ulong at = (ulong)t * (kv_dim / width) + kv_head * (D / width) + lane;
        Vec key[vectors], val[vectors];
        for (ushort i = 0; i < vectors; ++i) {
            key[i] = Vec(k[at + 32 * i]);
            val[i] = Vec(v[at + 32 * i]);
        }
        #pragma clang loop unroll(full)
        for (ushort h = 0; h < H; ++h) {
            float dot_qk = dot(query[h][0], key[0]);
            for (ushort i = 1; i < vectors; ++i) dot_qk += dot(query[h][i], key[i]);
            const float score = simd_sum(dot_qk) * scale;
            const float next = max(mx[h], score);
            const float r = exp(mx[h] - next);
            const float p = exp(score - next);
            for (ushort i = 0; i < vectors; ++i) acc[h][i] = r * acc[h][i] + p * val[i];
            den[h] = r * den[h] + p;
            mx[h] = next;
        }
    }

    // Each SIMD group writes its own unnormalized partial. The first
    // H * vectors groups then reduce independent 32-lane stripes.
    for (ushort h = 0; h < H; ++h) {
        const uint idx = h * groups + sg;
        for (ushort i = 0; i < vectors; ++i) sums[idx * (D / width) + lane + 32 * i] = acc[h][i];
        if (lane == 0) stats[idx] = float2(mx[h], den[h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= H * vectors) return;

    const uint h = sg / vectors;
    const uint col = lane + 32 * (sg % vectors);
    const uint slot = (head + h) * nsplit + sp;
    const float2 md = lane < groups ? stats[h * groups + lane] : float2(-INFINITY, 0.0f);
    const float maximum = simd_max(md.x);
    const float weight = md.y > 0.0f ? exp(md.x - maximum) : 0.0f;
    Vec out = Vec(0.0f);
    float total = 0.0f;
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < groups; ++j) {
        const float w = simd_broadcast(weight, j);
        out += sums[(h * groups + j) * (D / width) + col] * w;
        total += simd_broadcast(md.y, j) * w;
    }
    if (Final) {
        part_acc[slot * (D / width) + col] = out / max(total, FLT_MIN);
    } else {
        part_acc[slot * (D / width) + col] = out;
        // A zero denominator marks an empty slice for attend_merge.
        if (col == 0) part_md[slot] = float2(maximum, total);
    }
}

#define ATTEND_SPLIT(NAME, D, H, V, K)                                                       \
kernel void NAME(                                                                            \
    device const half* k [[buffer(0)]],                                                      \
    device const half* v [[buffer(1)]],                                                      \
    device const V* q [[buffer(2)]],                                                         \
    device V* part_acc [[buffer(3)]],                                                        \
    constant uint& kv_dim [[buffer(4)]],                                                     \
    constant uint& n_pos [[buffer(6)]],                                                      \
    constant uint& group [[buffer(7)]],                                                      \
    constant float& scale [[buffer(8)]],                                                     \
    constant ulong& k_base [[buffer(9)]],                                                    \
    constant ulong& v_base [[buffer(10)]],                                                   \
    device float2* part_md [[buffer(11)]],                                                   \
    constant uint& nsplit [[buffer(12)]],                                                    \
    uint gid [[threadgroup_position_in_grid]],                                               \
    uint sg [[simdgroup_index_in_threadgroup]],                                              \
    uint lane [[thread_index_in_simdgroup]])                                                 \
{                                                                                            \
    threadgroup V sums[8 * H * D * sizeof(float) / sizeof(V)];                               \
    threadgroup float2 stats[8 * H];                                                         \
    attend_slice<D, H, false>((device const K*)(k + k_base), (device const K*)(v + v_base),  \
                       q, part_acc, kv_dim, n_pos, group, scale, part_md,                    \
                       nsplit, gid, sg, lane, sums, stats);                                  \
}

ATTEND_SPLIT(attend_split, 128, 1, float4, half4)
ATTEND_SPLIT(attend_split_pair, 128, 2, float4, half4)
ATTEND_SPLIT(attend_split_quad, 128, 4, float4, half4)
ATTEND_SPLIT(attend_split_256, 256, 1, float4, half4)
ATTEND_SPLIT(attend_split_256_pair, 256, 2, float4, half4)
ATTEND_SPLIT(attend_split_64, 64, 1, float2, half2)
ATTEND_SPLIT(attend_split_64_pair, 64, 2, float2, half2)
#undef ATTEND_SPLIT

// Each lane holds a float2 for a 64-element head. The same reduction
// handles unsplit decode, verification rows and unpadded prefill tails.
kernel void attend_mv64(
    device const half* k [[buffer(0)]],
    device const half* v [[buffer(1)]],
    device const float2* q [[buffer(2)]],
    device float2* out [[buffer(3)]],
    constant uint& kv_dim [[buffer(4)]],
    constant uint& first_pos [[buffer(6)]],
    constant uint& group [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant ulong& k_base [[buffer(9)]],
    constant ulong& v_base [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float2 sums[8 * 32];
    threadgroup float2 stats[8];
    const ulong offset = (ulong)tg.y * grid.x * 32;
    attend_slice<64, 1, true>((device const half2*)(k + k_base), (device const half2*)(v + v_base),
                             q + offset, out + offset, kv_dim, first_pos + tg.y, group, scale,
                             nullptr, 1, tg.x, sg, lane, sums, stats);
}


// Each SIMD group owns 128 columns. The first nsplit lanes compute their
// rescaling factors once and share them across the entire stripe.
kernel void attend_merge(
    device const float4* part_acc [[buffer(0)]],
    device const float2* part_md [[buffer(1)]],
    device float4* out [[buffer(2)]],
    constant uint& nsplit [[buffer(3)]],
    constant uint& head_dim [[buffer(4)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint base = qh * nsplit;
    const uint stride = head_dim / 4;
    const float2 md = lane < nsplit ? part_md[base + lane] : float2(-INFINITY, 0.0f);
    const float mx = simd_max(md.y > 0.0f ? md.x : -INFINITY);
    const float weight = md.y > 0.0f ? exp(md.x - mx) : 0.0f;
    float4 num = float4(0.0f);
    float den = 0.0f;
    for (uint i = 0; i < nsplit; ++i) {
        const float w = simd_broadcast(weight, i);
        // The narrow head still needs a full SIMD group for all splits.
        if (tid < stride) num += part_acc[(base + i) * stride + tid] * w;
        den += simd_broadcast(md.y, i) * w;
    }
    if (tid < stride) out[qh * stride + tid] = num / max(den, FLT_MIN);
}

// Prefill attention, llama.cpp kernel_flash_attn_ext style (f16 KV path,
// causal, no mask): 8 query rows per threadgroup, K/V streamed in
// 64-position tiles read DIRECTLY from device memory by the MMAs (no
// threadgroup staging), scores in threadgroup f32, online softmax per row
// in the owning simdgroup's registers, O accumulated in threadgroup with a
// per-tile rescale. attend_mm v1 (staged K/V, two passes, 32 rows/tg) only
// tied attend_rows_t8 standalone (0.78 vs 0.81 ms at m=480) and lost
// in-model: the staging and the K re-read cost what the MMAs saved.
// D is the head width (64, 128 or 256).
// DB selects the inner-loop pipelining: 0 = single load->MMA chains, 1 =
// llama fa_f16 shape (QK two dim-blocks in flight, PV four V loads in
// flight). Per-accumulator accumulate order is unchanged, so both are
// bit-identical; the host picks via ALLPAKA_FA_DB.
template<ushort D, int DB>
inline void attend_mm_impl(
    device const half* k,
    device const half* v,
    device const float* q,
    device float* out,
    constant uint& kv_dim,
    constant uint& head_dim,
    constant uint& base,
    constant uint& group,
    constant float& scale,
    constant ulong& k_base,
    constant ulong& v_base,
    constant uint& n_q_heads,
    constant uint& n_rows,
    uint2 tg,
    ushort tiitg,
    ushort lane,
    ushort sgitg,
    threadgroup half* sq,
    threadgroup float* so,
    threadgroup float* ss,
    uint window = 0)
{
    const uint qh = tg.x;
    const uint row0 = tg.y * 8;
    const uint kv_head = qh / group;
    const uint q_dim = n_q_heads * head_dim;
    const uint max_row = min(row0 + 7, n_rows - 1);
    const uint max_pos = base + max_row + 1;
    // Fully-masked 8-position blocks read this in-span block instead (the
    // chunk's own K/V is already written by qk_prep). Blocks that intersect
    // the valid range are never clamped - clamping would alias stale data
    // into valid positions.
    const uint span8 = (base + n_rows) > 8 ? base + n_rows - 8 : 0;

    // Stage Q as half (clamped row reads), zero O.
    for (uint i = tiitg; i < 8 * D / 4; i += 128) {
        uint r = i / (D / 4);
        uint d4 = i % (D / 4);
        uint rr = min(row0 + r, n_rows - 1);
        float4 f = ((device const float4*)(q + (ulong)rr * q_dim + qh * head_dim))[d4];
        ((threadgroup half4*)sq)[i] = half4(f);
    }
    for (uint i = tiitg; i < 8 * D; i += 128) {
        so[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // This simdgroup owns rows sgitg and sgitg + 4 for the softmax.
    float M[2] = {-INFINITY, -INFINITY};
    float S[2] = {0.0f, 0.0f};

    // Skip tiles outside every local query. Round down to keep the same
    // eight-position load alignment as global attention.
    const uint first = window ? (base + row0 + 1 - min(base + row0 + 1, window)) : 0;
    for (uint ic = first & ~63u; ic < max_pos; ic += 64) {
        // Q . K^T: each simdgroup scores ALL 8 rows against its two
        // 8-position strips of the tile, K straight from device memory.
        for (ushort cc = 0; cc < 2; cc++) {
            uint pb = sgitg * 2 + cc;
            uint pstart = ic + pb * 8;
            ulong p0 = pstart < max_pos ? pstart : min(pstart, span8);
            device const half* pk =
                k + k_base + p0 * kv_dim + (ulong)kv_head * head_dim;
            simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);
            if (DB >= 1) {
                // Two dim-blocks in flight: the device K load latency hides
                // behind the first MMA. Same accumulate order (i ascending)
                // as the single chain, so bit-identical.
                #pragma unroll
                for (ushort i = 0; i < D / 16; i++) {
                    simdgroup_half8x8 mq0, mq1, mk0, mk1;
                    simdgroup_load(mq0, sq + 16 * i, D, 0, false);
                    simdgroup_load(mq1, sq + 16 * i + 8, D, 0, false);
                    simdgroup_load(mk0, pk + 16 * i, kv_dim, 0, true); // dims x pos
                    simdgroup_load(mk1, pk + 16 * i + 8, kv_dim, 0, true);
                    simdgroup_multiply_accumulate(mqk, mq0, mk0, mqk);
                    simdgroup_multiply_accumulate(mqk, mq1, mk1, mqk);
                }
            } else {
                for (ushort i = 0; i < D / 8; i++) {
                    simdgroup_half8x8 mq;
                    simdgroup_half8x8 mk;
                    simdgroup_load(mq, sq + 8 * i, D, 0, false);
                    simdgroup_load(mk, pk + 8 * i, kv_dim, 0, true); // dims x pos
                    simdgroup_multiply_accumulate(mqk, mq, mk, mqk);
                }
            }
            simdgroup_store(mqk, ss + pb * 8, 64, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax per owned row; P to sp; rescale the row of O.
        for (ushort jj = 0; jj < 2; jj++) {
            uint j = jj * 4 + sgitg;
            uint valid = base + min(row0 + j, max_row) + 1;
            float2 s2 = ((threadgroup float2*)(ss + j * 64))[lane];
            uint t = ic + lane * 2;
            const uint start = window ? valid - min(valid, window) : 0;
            const bool keep0 = start <= t && t < valid;
            const bool keep1 = start <= t + 1 && t + 1 < valid;
            s2 = float2(keep0 ? s2.x : -INFINITY,
                        keep1 ? s2.y : -INFINITY);
            // Scale before the online maximum, as in the vector kernel.
            s2 *= scale;
            float m = simd_max(max(s2.x, s2.y));
            float mold = M[jj];
            M[jj] = max(M[jj], m);
            float ms = mold == -INFINITY ? 1.0f : exp((mold - M[jj]));
            float2 p2 = float2(keep0 ? exp((s2.x - M[jj])) : 0.0f,
                               keep1 ? exp((s2.y - M[jj])) : 0.0f);
            S[jj] = S[jj] * ms + simd_sum(p2.x + p2.y);
            // P stays float for the PV MMA (mixed float x half is legal);
            // in-place over the scores, each lane rewriting its own pair.
            ((threadgroup float2*)(ss + j * 64))[lane] = p2;
            if (ms != 1.0f) {
                for (ushort i = lane; i < D / 4; i += 32) {
                    ((threadgroup float4*)(so + j * D))[i] *= ms;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O += P . V: each simdgroup accumulates its D/4 strip for all 8
        // rows; V straight from device memory, O round-trips once per tile.
        simdgroup_float8x8 lo[D / 32];
        for (ushort ii = 0; ii < D / 32; ii++) {
            simdgroup_load(lo[ii], so + sgitg * (D / 4) + ii * 8, D, 0, false);
        }
        if (DB >= 1) {
            // llama fa_f16 DV>64 shape: per pair of position-strips, four V
            // loads in flight (2 dims x 2 strips), then four MMAs. Each
            // accumulator still sees cc ascending, so bit-identical.
            #pragma unroll
            for (ushort cc2 = 0; cc2 < 4; cc2++) {
                uint pa0 = ic + cc2 * 16;
                uint pb0 = pa0 + 8;
                ulong q0 = pa0 < max_pos ? pa0 : min(pa0, span8);
                ulong q1 = pb0 < max_pos ? pb0 : min(pb0, span8);
                device const half* pv0 = v + v_base + q0 * kv_dim
                    + (ulong)kv_head * head_dim + sgitg * (D / 4);
                device const half* pv1 = v + v_base + q1 * kv_dim
                    + (ulong)kv_head * head_dim + sgitg * (D / 4);
                simdgroup_float8x8 pa_0, pa_1;
                simdgroup_load(pa_0, ss + cc2 * 16, 64, 0, false);
                simdgroup_load(pa_1, ss + cc2 * 16 + 8, 64, 0, false);
                #pragma unroll
                for (ushort ii2 = 0; ii2 < D / 64; ii2++) {
                    simdgroup_half8x8 mv0, mv1, mv2, mv3;
                    simdgroup_load(mv0, pv0 + (2 * ii2) * 8, kv_dim, 0, false);
                    simdgroup_load(mv1, pv0 + (2 * ii2 + 1) * 8, kv_dim, 0, false);
                    simdgroup_load(mv2, pv1 + (2 * ii2) * 8, kv_dim, 0, false);
                    simdgroup_load(mv3, pv1 + (2 * ii2 + 1) * 8, kv_dim, 0, false);
                    simdgroup_multiply_accumulate(lo[2 * ii2], pa_0, mv0, lo[2 * ii2]);
                    simdgroup_multiply_accumulate(lo[2 * ii2 + 1], pa_0, mv1, lo[2 * ii2 + 1]);
                    simdgroup_multiply_accumulate(lo[2 * ii2], pa_1, mv2, lo[2 * ii2]);
                    simdgroup_multiply_accumulate(lo[2 * ii2 + 1], pa_1, mv3, lo[2 * ii2 + 1]);
                }
            }
        } else {
            for (ushort cc = 0; cc < 8; cc++) {
                uint pstart = ic + cc * 8;
                ulong p0 = pstart < max_pos ? pstart : min(pstart, span8);
                device const half* pv = v + v_base + p0 * kv_dim
                    + (ulong)kv_head * head_dim + sgitg * (D / 4);
                simdgroup_float8x8 pa;
                simdgroup_load(pa, ss + cc * 8, 64, 0, false);
                for (ushort ii = 0; ii < D / 32; ii++) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, pv + ii * 8, kv_dim, 0, false);
                    simdgroup_multiply_accumulate(lo[ii], pa, mv, lo[ii]);
                }
            }
        }
        for (ushort ii = 0; ii < D / 32; ii++) {
            simdgroup_store(lo[ii], so + sgitg * (D / 4) + ii * 8, D, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: divide by the denominator, store with row bounds. Each
    // simdgroup writes its two owned rows (one float4 per lane).
    for (ushort jj = 0; jj < 2; jj++) {
        uint j = jj * 4 + sgitg;
        uint row = row0 + j;
        if (row < n_rows && S[jj] > 0.0f) {
            float inv = 1.0f / S[jj];
            device float4* o4 =
                (device float4*)(out + (ulong)row * q_dim + qh * head_dim);
            threadgroup float4* s4 = (threadgroup float4*)(so + j * D);
            for (ushort i = lane; i < D / 4; i += 32) o4[i] = s4[i] * inv;
        }
    }
}

#define ATTEND_MM_ARGS \
    device const half* k [[buffer(0)]], \
    device const half* v [[buffer(1)]], \
    device const float* q [[buffer(2)]], \
    device float* out [[buffer(3)]], \
    constant uint& kv_dim [[buffer(4)]], \
    constant uint& head_dim [[buffer(5)]], \
    constant uint& base [[buffer(6)]], \
    constant uint& group [[buffer(7)]], \
    constant float& scale [[buffer(8)]], \
    constant ulong& k_base [[buffer(9)]], \
    constant ulong& v_base [[buffer(10)]], \
    constant uint& n_q_heads [[buffer(11)]], \
    constant uint& n_rows [[buffer(12)]], \
    uint2 tg [[threadgroup_position_in_grid]], \
    ushort tiitg [[thread_index_in_threadgroup]], \
    ushort lane [[thread_index_in_simdgroup]], \
    ushort sgitg [[simdgroup_index_in_threadgroup]]

#define ATTEND_MM_FWD \
    k, v, q, out, kv_dim, head_dim, base, group, scale, k_base, v_base, \
    n_q_heads, n_rows, tg, tiitg, lane, sgitg

// The host checks that both KV spans cover the final eight-position load.
// Two adjacent query tiles can use each K/V load. Across the threadgroup
// split QK by position and PV by head dimension. Retain float accumulators
// and the original order of 8-wide MMA steps within each 64-position block.
kernel void attend_mm16(ATTEND_MM_ARGS)

{
    constexpr ushort D = 128, SG = 4, Rows = 16;
    threadgroup half queries[Rows * D];
    threadgroup float accum[Rows * D], scores[Rows * 64];
    constexpr ushort R = Rows / 8, K = 8 / SG, V = D / (8 * SG), Y = Rows / SG;
    const uint qh = tg.x;
    const uint row0 = tg.y * Rows;
    const uint q_dim = n_q_heads * D;
    const uint max_pos = base + min(row0 + Rows, n_rows);
    device const half* keys = k + k_base + (qh / group) * D;
    device const half* values = v + v_base + (qh / group) * D;

    for (uint i = tiitg; i < Rows * D / 4; i += SG * 32) {
        const uint row = min(row0 + i / (D / 4), n_rows - 1);
        const float4 f = ((device const float4*)(q + qh * D + (ulong)row * q_dim))[i % (D / 4)];
        ((threadgroup half4*)queries)[i] = half4(f);
        ((threadgroup float4*)accum)[i] = 0.f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float maximum[Y], sum[Y];
    for (ushort j = 0; j < Y; ++j) {
        maximum[j] = -INFINITY;
        sum[j] = 0.f;
    }
    for (uint ic = 0; ic < max_pos; ic += 64) {
        simdgroup_float8x8 qk[R][K];
        device const half* start[K];
        for (ushort j = 0; j < K; ++j) {
            const uint pos = ic + 8 * (sgitg * K + j);
            start[j] = keys + (ulong)(pos < max_pos ? pos : 0) * kv_dim;
            for (ushort r = 0; r < R; ++r) qk[r][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
        }
        #pragma clang loop unroll(full)
        for (ushort off = 0; off < D; off += 8) {
            simdgroup_half8x8 query[R];
            #pragma clang loop unroll(full)
            for (ushort r = 0; r < R; ++r) {
                simdgroup_load(query[r], queries + 8 * r * D + off, D, 0, false);
            }
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < K; ++j) {
                simdgroup_half8x8 key;
                simdgroup_load(key, start[j] + off, kv_dim, 0, true);
                #pragma clang loop unroll(full)
                for (ushort r = 0; r < R; ++r) {
                    simdgroup_multiply_accumulate(qk[r][j], query[r], key, qk[r][j]);
                }
            }
        }
        for (ushort j = 0; j < K; ++j) {
            for (ushort r = 0; r < R; ++r) {
                simdgroup_store(qk[r][j], scores + 512 * r + 8 * (sgitg * K + j), 64, 0, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (ushort j = 0; j < Y; ++j) {
            const uint row = j * SG + sgitg;
            const uint valid = base + min(row0 + row + 1, n_rows);
            const uint pos = ic + 2 * lane;
            threadgroup float2* pair = (threadgroup float2*)(scores + row * 64) + lane;
            const float2 s = float2(pos < valid ? pair->x : -INFINITY,
                                    pos + 1 < valid ? pair->y : -INFINITY) * scale;
            const float previous = maximum[j];
            const float peak = max(previous, simd_max(max(s.x, s.y)));
            const float ms = previous == -INFINITY ? 1.f : exp(previous - peak);
            const float2 p = float2(pos < valid ? exp(s.x - peak) : 0.f,
                                    pos + 1 < valid ? exp(s.y - peak) : 0.f);
            maximum[j] = peak;
            sum[j] = sum[j] * ms + simd_sum(p.x + p.y);
            *pair = p;
            if (ms != 1.f) {
                for (ushort i = 0; i < D / 128; ++i) {
                    ((threadgroup float4*)(accum + row * D))[lane + i * 32] *= ms;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 tile[R][V];
        #pragma clang loop unroll(full)
        for (ushort r = 0; r < R; ++r) {
            for (ushort i = 0; i < V; ++i) {
                simdgroup_load(tile[r][i], accum + 8 * r * D + sgitg * (D / SG) + i * 8, D, 0, false);
            }
        }
        #pragma clang loop unroll_count(2)
        for (ushort c = 0; c < 8; ++c) {
            const uint pos = ic + 8 * c;
            const uint at = pos < max_pos ? pos : 0;
            simdgroup_float8x8 weight[R];
            #pragma clang loop unroll(full)
            for (ushort r = 0; r < R; ++r) {
                simdgroup_load(weight[r], scores + 512 * r + 8 * c, 64, 0, false);
            }
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < V; ++i) {
                const ushort off = sgitg * (D / SG) + i * 8;
                simdgroup_half8x8 value;
                simdgroup_load(value, values + (ulong)at * kv_dim + off, kv_dim, 0, false);
                #pragma clang loop unroll(full)
                for (ushort r = 0; r < R; ++r) {
                    simdgroup_multiply_accumulate(tile[r][i], weight[r], value, tile[r][i]);
                }
            }
        }
        for (ushort r = 0; r < R; ++r) {
            for (ushort i = 0; i < V; ++i) {
                simdgroup_store(tile[r][i], accum + 8 * r * D + sgitg * (D / SG) + i * 8, D, 0, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (ushort j = 0; j < Y; ++j) {
        const uint row = j * SG + sgitg;
        if (row0 + row < n_rows && sum[j] > 0.f) {
            const float inv = 1.f / sum[j];
            device float4* dst = (device float4*)(out + qh * D + (ulong)(row0 + row) * q_dim);
            threadgroup float4* src = (threadgroup float4*)(accum + row * D);
            for (ushort i = lane; i < D / 4; i += 32) dst[i] = src[i] * inv;
        }
    }
}

kernel void attend_mm64(ATTEND_MM_ARGS)
{
    threadgroup half sq[8 * 64];
    threadgroup float so[8 * 64];
    threadgroup float ss[8 * 64];
    attend_mm_impl<64, 0>(ATTEND_MM_FWD, sq, so, ss);
}

kernel void attend_mm(ATTEND_MM_ARGS)
{
    threadgroup half sq[8 * 128];
    threadgroup float so[8 * 128];
    threadgroup float ss[8 * 64];
    attend_mm_impl<128, 0>(ATTEND_MM_FWD, sq, so, ss);
}

kernel void attend_mm_db(ATTEND_MM_ARGS)
{
    threadgroup half sq[8 * 128];
    threadgroup float so[8 * 128];
    threadgroup float ss[8 * 64];
    attend_mm_impl<128, 1>(ATTEND_MM_FWD, sq, so, ss);
}

struct FqPrepArgs {
    float eps;
    uint has_qk_norm;
    uint rot_dim;
    uint has_bias;
    uint n_kv_heads;
    uint wait_base;
    uint rope_norm;
    uint pad0;
};

// attend_mm with qk_prep_batch folded in (fused prefill, head_dim 128): one
// dispatch per layer-chunk replaces the prep dispatch AND its pipeline
// barrier. Producer threadgroups (q head < 2*n_kv_heads) norm+rope this
// tile's 8 K rows and copy its V rows into the cache, then publish to a
// device counter; every group then spins until all tiles up to its own are
// published. Producers sit at the low-x end of the grid (x = head, the
// fastest-varying axis), so a spinning consumer's producers always launched
// earlier and are already resident or done. Q norm+rope folds into the sq
// staging, so nothing of qk_prep remains. ALLPAKA_PF_FQK=0 keeps the old
// two-dispatch path.
template<int DB>
inline void attend_mm_fq_impl(
    device half* kc,
    device half* vc,
    device const float* q,
    device float* out,
    constant uint& kv_dim,
    constant uint& head_dim,
    constant uint& base,
    constant uint& group,
    constant float& scale,
    constant ulong& k_base,
    constant ulong& v_base,
    constant uint& n_q_heads,
    constant uint& n_rows,
    device const float* k_in,
    device const float* v_in,
    constant FqPrepArgs& pa,
    constant float* qw,
    constant float* kw,
    device const float2* ropes,
    device const float* qb,
    device const float* kb,
    device const float* vb,
    device atomic_uint* sync,
    uint2 tg,
    ushort tiitg,
    ushort lane,
    ushort sgitg,
    threadgroup half* sq,
    threadgroup float* so,
    threadgroup float* ss)
{
    const uint qh = tg.x;
    const uint row0 = tg.y * 8;
    const uint kv_head = qh / group;
    const uint q_dim = n_q_heads * head_dim;
    const uint max_row = min(row0 + 7, n_rows - 1);
    const uint max_pos = base + max_row + 1;
    // Fully-masked 8-position blocks read this in-span block instead (the
    // chunk's own K/V is written by the producer groups below). Blocks that
    // intersect the valid range are never clamped - clamping would alias
    // stale data into valid positions.
    const uint span8 = (base + n_rows) > 8 ? base + n_rows - 8 : 0;
    const uint rot_h = pa.rot_dim / 2;

    // Producer half of the folded prep: heads [0, n_kv) write K (bias +
    // qk-norm + rope), heads [n_kv, 2*n_kv) write V (bias + narrow to half).
    // Each simdgroup owns rows sgitg and sgitg + 4 of the tile, the lane
    // holding elements lane, lane+32, lane+64, lane+96 - exactly
    // qk_prep_batch's element mapping, so the norm reductions sum
    // identically.
    const uint i0 = pa.rope_norm != 0 ? 2 * (uint)lane : (uint)lane;
    const uint i1 = pa.rope_norm != 0 ? 2 * (uint)lane + 1 : (uint)lane + 32;
    const uint i2 = pa.rope_norm != 0 ? 64 + 2 * (uint)lane : (uint)lane + 64;
    const uint i3 = pa.rope_norm != 0 ? 64 + 2 * (uint)lane + 1 : (uint)lane + 96;
    const uint n_prod = 2 * pa.n_kv_heads;
    if (qh < n_prod) {
        const bool is_k = qh < pa.n_kv_heads;
        const uint kvh = is_k ? qh : qh - pa.n_kv_heads;
        for (ushort ri = 0; ri < 2; ri++) {
            uint row = row0 + sgitg + ri * 4;
            bool valid = row < n_rows;
            uint rc = valid ? row : n_rows - 1;
            if (is_k) {
                device const float* xh = k_in + (ulong)rc * kv_dim + kvh * 128;
                device const float2* rope = ropes + (ulong)rc * rot_h;
                float e0 = xh[i0];
                float e1 = xh[i1];
                float e2 = xh[i2];
                float e3 = xh[i3];
                if (pa.has_bias != 0) {
                    e0 += kb[kvh * 128 + i0];
                    e1 += kb[kvh * 128 + i1];
                    e2 += kb[kvh * 128 + i2];
                    e3 += kb[kvh * 128 + i3];
                }
                if (pa.has_qk_norm != 0) {
                    const float scale = qk_scale128(xh, kb, kvh * 128, pa.has_bias, lane, pa.eps);
                    e0 = qk_normalized(e0, scale, kw[i0]);
                    e1 = qk_normalized(e1, scale, kw[i1]);
                    e2 = qk_normalized(e2, scale, kw[i2]);
                    e3 = qk_normalized(e3, scale, kw[i3]);
                }
                QK_PREP_ROPE(rot_h, pa.rope_norm)
                if (valid) {
                    device half* dst = kc + k_base
                        + (ulong)(base + row) * kv_dim + kvh * 128;
                    dst[i0] = (half)e0;
                    dst[i1] = (half)e1;
                    dst[i2] = (half)e2;
                    dst[i3] = (half)e3;
                }
            } else if (valid) {
                device const float* src = v_in + (ulong)rc * kv_dim + kvh * 128;
                device half* dst = vc + v_base
                    + (ulong)(base + row) * kv_dim + kvh * 128;
                float f0 = src[lane];
                float f1 = src[lane + 32];
                float f2 = src[lane + 64];
                float f3 = src[lane + 96];
                if (pa.has_bias != 0) {
                    f0 += vb[kvh * 128 + lane];
                    f1 += vb[kvh * 128 + lane + 32];
                    f2 += vb[kvh * 128 + lane + 64];
                    f3 += vb[kvh * 128 + lane + 96];
                }
                dst[lane] = (half)f0;
                dst[lane + 32] = (half)f1;
                dst[lane + 64] = (half)f2;
                dst[lane + 96] = (half)f3;
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (tiitg == 0) {
            DEVICE_FENCE();
            atomic_fetch_add_explicit(&sync[tg.y], 1, memory_order_relaxed);
        }
    }

    // Stage Q as half with bias + qk-norm + rope folded in (clamped row
    // reads, same lane mapping as the producer), zero O.
    for (ushort ri = 0; ri < 2; ri++) {
        uint r = sgitg + ri * 4;
        uint rr = min(row0 + r, n_rows - 1);
        device const float* xh = q + (ulong)rr * q_dim + qh * head_dim;
        device const float2* rope = ropes + (ulong)rr * rot_h;
        float e0 = xh[i0];
        float e1 = xh[i1];
        float e2 = xh[i2];
        float e3 = xh[i3];
        if (pa.has_bias != 0) {
            e0 += qb[qh * 128 + i0];
            e1 += qb[qh * 128 + i1];
            e2 += qb[qh * 128 + i2];
            e3 += qb[qh * 128 + i3];
        }
        if (pa.has_qk_norm != 0) {
            const float scale = qk_scale128(xh, qb, qh * 128, pa.has_bias, lane, pa.eps);
            e0 = qk_normalized(e0, scale, qw[i0]);
            e1 = qk_normalized(e1, scale, qw[i1]);
            e2 = qk_normalized(e2, scale, qw[i2]);
            e3 = qk_normalized(e3, scale, qw[i3]);
        }
        QK_PREP_ROPE(rot_h, pa.rope_norm)
        sq[r * 128 + i0] = (half)e0;
        sq[r * 128 + i1] = (half)e1;
        sq[r * 128 + i2] = (half)e2;
        sq[r * 128 + i3] = (half)e3;
    }
    for (uint i = tiitg; i < 8 * 128; i += 128) {
        so[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Wait for this tile's K/V (and every earlier tile's) before the first
    // cache read. Per-rowblock counters: a single global count can be
    // satisfied by LATER blocks' producers finishing early, letting a
    // consumer read unwritten K/V (observed: pp480 logit drift).
    if (tiitg == 0) {
        uint need = pa.wait_base + n_prod;
        for (uint gy = 0; gy <= tg.y; gy++) {
            while (atomic_load_explicit(&sync[gy], memory_order_relaxed) < need) {
            }
        }
        DEVICE_FENCE();
    }
    threadgroup_barrier(mem_flags::mem_device);

    // This simdgroup owns rows sgitg and sgitg + 4 for the softmax.
    float M[2] = {-INFINITY, -INFINITY};
    float S[2] = {0.0f, 0.0f};

    for (uint ic = 0; ic < max_pos; ic += 64) {
        // Q . K^T: each simdgroup scores ALL 8 rows against its two
        // 8-position strips of the tile, K straight from device memory.
        for (ushort cc = 0; cc < 2; cc++) {
            uint pb = sgitg * 2 + cc;
            uint pstart = ic + pb * 8;
            ulong p0 = pstart < max_pos ? pstart : min(pstart, span8);
            device const half* pk =
                kc + k_base + p0 * kv_dim + (ulong)kv_head * head_dim;
            simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);
            if (DB >= 1) {
                // Two dim-blocks in flight, same accumulate order as the
                // single chain (i ascending) - bit-identical.
                #pragma unroll
                for (ushort i = 0; i < 8; i++) {
                    simdgroup_half8x8 mq0, mq1, mk0, mk1;
                    simdgroup_load(mq0, sq + 16 * i, 128, 0, false);
                    simdgroup_load(mq1, sq + 16 * i + 8, 128, 0, false);
                    simdgroup_load(mk0, pk + 16 * i, kv_dim, 0, true); // dims x pos
                    simdgroup_load(mk1, pk + 16 * i + 8, kv_dim, 0, true);
                    simdgroup_multiply_accumulate(mqk, mq0, mk0, mqk);
                    simdgroup_multiply_accumulate(mqk, mq1, mk1, mqk);
                }
            } else {
                for (ushort i = 0; i < 16; i++) {
                    simdgroup_half8x8 mq;
                    simdgroup_half8x8 mk;
                    simdgroup_load(mq, sq + 8 * i, 128, 0, false);
                    simdgroup_load(mk, pk + 8 * i, kv_dim, 0, true); // dims x pos
                    simdgroup_multiply_accumulate(mqk, mq, mk, mqk);
                }
            }
            simdgroup_store(mqk, ss + pb * 8, 64, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax per owned row; P to sp; rescale the row of O.
        for (ushort jj = 0; jj < 2; jj++) {
            uint j = jj * 4 + sgitg;
            uint valid = base + min(row0 + j, max_row) + 1;
            float2 s2 = ((threadgroup float2*)(ss + j * 64))[lane];
            uint t = ic + lane * 2;
            s2 = float2(t < valid ? s2.x : -INFINITY,
                        t + 1 < valid ? s2.y : -INFINITY);
            // Scale before the online maximum, as in the vector kernel.
            s2 *= scale;
            float m = simd_max(max(s2.x, s2.y));
            float mold = M[jj];
            M[jj] = max(M[jj], m);
            float ms = mold == -INFINITY ? 1.0f : exp((mold - M[jj]));
            float2 p2 = float2(t < valid ? exp((s2.x - M[jj])) : 0.0f,
                               t + 1 < valid ? exp((s2.y - M[jj])) : 0.0f);
            S[jj] = S[jj] * ms + simd_sum(p2.x + p2.y);
            // P stays float for the PV MMA (mixed float x half is legal);
            // in-place over the scores, each lane rewriting its own pair.
            ((threadgroup float2*)(ss + j * 64))[lane] = p2;
            if (ms != 1.0f) {
                ((threadgroup float4*)(so + j * 128))[lane] *= ms;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O += P . V: each simdgroup accumulates its 32-dim strip for all 8
        // rows; V straight from device memory, O round-trips once per tile.
        simdgroup_float8x8 lo[4];
        for (ushort ii = 0; ii < 4; ii++) {
            simdgroup_load(lo[ii], so + sgitg * 32 + ii * 8, 128, 0, false);
        }
        if (DB >= 1) {
            // llama fa_f16 DV>64 shape: per pair of position-strips, four V
            // loads in flight (2 dims x 2 strips), then four MMAs. Each
            // accumulator still sees cc ascending, so bit-identical.
            #pragma unroll
            for (ushort cc2 = 0; cc2 < 4; cc2++) {
                uint pa0 = ic + cc2 * 16;
                uint pb0 = pa0 + 8;
                ulong q0 = pa0 < max_pos ? pa0 : min(pa0, span8);
                ulong q1 = pb0 < max_pos ? pb0 : min(pb0, span8);
                device const half* pv0 = vc + v_base + q0 * kv_dim
                    + (ulong)kv_head * head_dim + sgitg * 32;
                device const half* pv1 = vc + v_base + q1 * kv_dim
                    + (ulong)kv_head * head_dim + sgitg * 32;
                simdgroup_float8x8 pa_0, pa_1;
                simdgroup_load(pa_0, ss + cc2 * 16, 64, 0, false);
                simdgroup_load(pa_1, ss + cc2 * 16 + 8, 64, 0, false);
                #pragma unroll
                for (ushort ii2 = 0; ii2 < 2; ii2++) {
                    simdgroup_half8x8 mv0, mv1, mv2, mv3;
                    simdgroup_load(mv0, pv0 + (2 * ii2) * 8, kv_dim, 0, false);
                    simdgroup_load(mv1, pv0 + (2 * ii2 + 1) * 8, kv_dim, 0, false);
                    simdgroup_load(mv2, pv1 + (2 * ii2) * 8, kv_dim, 0, false);
                    simdgroup_load(mv3, pv1 + (2 * ii2 + 1) * 8, kv_dim, 0, false);
                    simdgroup_multiply_accumulate(lo[2 * ii2], pa_0, mv0, lo[2 * ii2]);
                    simdgroup_multiply_accumulate(lo[2 * ii2 + 1], pa_0, mv1, lo[2 * ii2 + 1]);
                    simdgroup_multiply_accumulate(lo[2 * ii2], pa_1, mv2, lo[2 * ii2]);
                    simdgroup_multiply_accumulate(lo[2 * ii2 + 1], pa_1, mv3, lo[2 * ii2 + 1]);
                }
            }
        } else {
            for (ushort cc = 0; cc < 8; cc++) {
                uint pstart = ic + cc * 8;
                ulong p0 = pstart < max_pos ? pstart : min(pstart, span8);
                device const half* pv = vc + v_base + p0 * kv_dim
                    + (ulong)kv_head * head_dim + sgitg * 32;
                simdgroup_float8x8 pa2;
                simdgroup_load(pa2, ss + cc * 8, 64, 0, false);
                for (ushort ii = 0; ii < 4; ii++) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, pv + ii * 8, kv_dim, 0, false);
                    simdgroup_multiply_accumulate(lo[ii], pa2, mv, lo[ii]);
                }
            }
        }
        for (ushort ii = 0; ii < 4; ii++) {
            simdgroup_store(lo[ii], so + sgitg * 32 + ii * 8, 128, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: divide by the denominator, store with row bounds. Each
    // simdgroup writes its two owned rows (one float4 per lane).
    for (ushort jj = 0; jj < 2; jj++) {
        uint j = jj * 4 + sgitg;
        uint row = row0 + j;
        if (row < n_rows && S[jj] > 0.0f) {
            float inv = 1.0f / S[jj];
            device float4* o4 =
                (device float4*)(out + (ulong)row * q_dim + qh * head_dim);
            threadgroup float4* s4 = (threadgroup float4*)(so + j * 128);
            o4[lane] = s4[lane] * inv;
        }
    }
}

#define ATTEND_MM_FQ_ARGS \
    device half* kc [[buffer(0)]], \
    device half* vc [[buffer(1)]], \
    device const float* q [[buffer(2)]], \
    device float* out [[buffer(3)]], \
    constant uint& kv_dim [[buffer(4)]], \
    constant uint& head_dim [[buffer(5)]], \
    constant uint& base [[buffer(6)]], \
    constant uint& group [[buffer(7)]], \
    constant float& scale [[buffer(8)]], \
    constant ulong& k_base [[buffer(9)]], \
    constant ulong& v_base [[buffer(10)]], \
    constant uint& n_q_heads [[buffer(11)]], \
    constant uint& n_rows [[buffer(12)]], \
    device const float* k_in [[buffer(13)]], \
    device const float* v_in [[buffer(14)]], \
    constant FqPrepArgs& pa [[buffer(15)]], \
    constant float* qw [[buffer(16)]], \
    constant float* kw [[buffer(17)]], \
    device const float2* ropes [[buffer(18)]], \
    device const float* qb [[buffer(19)]], \
    device const float* kb [[buffer(20)]], \
    device const float* vb [[buffer(21)]], \
    device atomic_uint* sync [[buffer(22)]], \
    uint2 tg [[threadgroup_position_in_grid]], \
    ushort tiitg [[thread_index_in_threadgroup]], \
    ushort lane [[thread_index_in_simdgroup]], \
    ushort sgitg [[simdgroup_index_in_threadgroup]]

#define ATTEND_MM_FQ_FWD \
    kc, vc, q, out, kv_dim, head_dim, base, group, scale, k_base, v_base, \
    n_q_heads, n_rows, k_in, v_in, pa, qw, kw, ropes, qb, kb, vb, sync, \
    tg, tiitg, lane, sgitg

kernel void attend_mm_fq(ATTEND_MM_FQ_ARGS)
{
    threadgroup half sq[8 * 128];
    threadgroup float so[8 * 128];
    threadgroup float ss[8 * 64];
    attend_mm_fq_impl<0>(ATTEND_MM_FQ_FWD, sq, so, ss);
}

kernel void attend_mm_fq_db(ATTEND_MM_FQ_ARGS)
{
    threadgroup half sq[8 * 128];
    threadgroup float so[8 * 128];
    threadgroup float ss[8 * 64];
    attend_mm_fq_impl<1>(ATTEND_MM_FQ_FWD, sq, so, ss);
}

kernel void attend_mm256_window(ATTEND_MM_ARGS, constant uint& window [[buffer(13)]])
{
    threadgroup half sq[8 * 256];
    threadgroup float so[8 * 256];
    threadgroup float ss[8 * 64];
    attend_mm_impl<256, 1>(ATTEND_MM_FWD, sq, so, ss, window);
}

kernel void attend_mm256(ATTEND_MM_ARGS)
{
    threadgroup half sq[8 * 256];
    threadgroup float so[8 * 256];
    threadgroup float ss[8 * 64];
    attend_mm_impl<256, 0>(ATTEND_MM_FWD, sq, so, ss);
}

kernel void attend_mm256_db(ATTEND_MM_ARGS)
{
    threadgroup half sq[8 * 256];
    threadgroup float so[8 * 256];
    threadgroup float ss[8 * 64];
    attend_mm_impl<256, 1>(ATTEND_MM_FWD, sq, so, ss);
}

// The batched attend: grid (query head, row), each row causal over its own
// prefix (base + row + 1 positions). Replaces one dispatch per prefill row -
// the driver's ~50 us per dispatch over ~240 rows per layer-chunk was the
// last big prefill cost.
// Prefill attention with a tile of FOUR query rows per threadgroup: the
// K/V prefix streams through once per tile instead of once per row, cutting
// cache traffic 4x. The four per-row score reductions are independent
// simd_sums, so their shuffle chains overlap. Causality per row via its own
// n_pos; rows past n_rows only skip their write.
kernel void attend_rows_t8(
    device const half* k [[buffer(0)]],
    device const half* v [[buffer(1)]],
    device const float* q [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& kv_dim [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& base [[buffer(6)]],
    constant uint& group [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant ulong& k_base [[buffer(9)]],
    constant ulong& v_base [[buffer(10)]],
    constant uint& n_q_heads [[buffer(11)]],
    constant uint& n_rows [[buffer(12)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float t_acc[ATTN_SIMDS * 8 * 128];
    threadgroup float t_max[ATTN_SIMDS * 8];
    threadgroup float t_den[ATTN_SIMDS * 8];

    uint qh = tg.x;
    uint row0 = tg.y * 8;
    uint kv_head = qh / group;
    uint q_dim = n_q_heads * head_dim;
    uint last = min(row0 + 7, n_rows - 1);
    uint max_pos = base + last + 1;

    float4 qv[8];
    for (uint r = 0; r < 8; r++) {
        uint rr = min(row0 + r, n_rows - 1);
        qv[r] = ((device const float4*)(q + (ulong)rr * q_dim + qh * head_dim))[lane];
    }

    float run_max[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float run_den[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float4 acc[8] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};

    for (uint t = sg; t < max_pos; t += ATTN_SIMDS) {
        ulong at = (ulong)t * kv_dim + (ulong)kv_head * head_dim;
        float4 kv4 = float4(((device const half4*)(k + k_base + at))[lane]);
        float4 vv4 = float4(((device const half4*)(v + v_base + at))[lane]);
        float s[8];
        for (uint r = 0; r < 8; r++) {
            s[r] = simd_sum(dot(qv[r], kv4)) * scale;
        }
        for (uint r = 0; r < 8; r++) {
            if (t >= base + row0 + r + 1) {
                continue;
            }
            if (s[r] > run_max[r]) {
                float rs = exp(run_max[r] - s[r]);
                if (run_den[r] > 0.0f) {
                    acc[r] *= rs;
                    run_den[r] *= rs;
                } else {
                    acc[r] = float4(0.0f);
                }
                run_max[r] = s[r];
            }
            float p = exp(s[r] - run_max[r]);
            run_den[r] += p;
            acc[r] += p * vv4;
        }
    }

    for (uint r = 0; r < 8; r++) {
        ((threadgroup float4*)(t_acc + (sg * 8 + r) * 128))[lane] = acc[r];
    }
    if (lane == 0) {
        for (uint r = 0; r < 8; r++) {
            t_max[sg * 8 + r] = run_max[r];
            t_den[sg * 8 + r] = run_den[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < head_dim) {
        for (uint r = 0; r < 8; r++) {
            if (row0 + r >= n_rows) {
                break;
            }
            float mx = -INFINITY;
            for (uint s2 = 0; s2 < ATTN_SIMDS; s2++) {
                mx = max(mx, t_max[s2 * 8 + r]);
            }
            float num = 0.0f;
            float den = 0.0f;
            for (uint s2 = 0; s2 < ATTN_SIMDS; s2++) {
                float wgt = t_den[s2 * 8 + r] > 0.0f ? exp(t_max[s2 * 8 + r] - mx) : 0.0f;
                num += t_acc[(s2 * 8 + r) * 128 + tid] * wgt;
                den += t_den[s2 * 8 + r] * wgt;
            }
            out[(ulong)(row0 + r) * q_dim + qh * head_dim + tid] = num / max(den, FLT_MIN);
        }
    }
}

kernel void attend_rows_t4(
    device const half* k [[buffer(0)]],
    device const half* v [[buffer(1)]],
    device const float* q [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& kv_dim [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& base [[buffer(6)]],
    constant uint& group [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant ulong& k_base [[buffer(9)]],
    constant ulong& v_base [[buffer(10)]],
    constant uint& n_q_heads [[buffer(11)]],
    constant uint& n_rows [[buffer(12)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float t_acc[ATTN_SIMDS * 4 * 128];
    threadgroup float t_max[ATTN_SIMDS * 4];
    threadgroup float t_den[ATTN_SIMDS * 4];

    uint qh = tg.x;
    uint row0 = tg.y * 4;
    uint kv_head = qh / group;
    uint q_dim = n_q_heads * head_dim;
    uint last = min(row0 + 3, n_rows - 1);
    uint max_pos = base + last + 1;

    float4 qv[4];
    for (uint r = 0; r < 4; r++) {
        uint rr = min(row0 + r, n_rows - 1);
        qv[r] = ((device const float4*)(q + (ulong)rr * q_dim + qh * head_dim))[lane];
    }

    float run_max[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float run_den[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 acc[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};

    for (uint t = sg; t < max_pos; t += ATTN_SIMDS) {
        ulong at = (ulong)t * kv_dim + (ulong)kv_head * head_dim;
        float4 kv4 = float4(((device const half4*)(k + k_base + at))[lane]);
        float4 vv4 = float4(((device const half4*)(v + v_base + at))[lane]);
        float s[4];
        for (uint r = 0; r < 4; r++) {
            s[r] = simd_sum(dot(qv[r], kv4)) * scale;
        }
        for (uint r = 0; r < 4; r++) {
            if (t >= base + row0 + r + 1) {
                continue;
            }
            if (s[r] > run_max[r]) {
                float rs = exp(run_max[r] - s[r]);
                if (run_den[r] > 0.0f) {
                    acc[r] *= rs;
                    run_den[r] *= rs;
                } else {
                    acc[r] = float4(0.0f);
                }
                run_max[r] = s[r];
            }
            float p = exp(s[r] - run_max[r]);
            run_den[r] += p;
            acc[r] += p * vv4;
        }
    }

    for (uint r = 0; r < 4; r++) {
        ((threadgroup float4*)(t_acc + (sg * 4 + r) * 128))[lane] = acc[r];
    }
    if (lane == 0) {
        for (uint r = 0; r < 4; r++) {
            t_max[sg * 4 + r] = run_max[r];
            t_den[sg * 4 + r] = run_den[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < head_dim) {
        for (uint r = 0; r < 4; r++) {
            if (row0 + r >= n_rows) {
                break;
            }
            float mx = -INFINITY;
            for (uint s2 = 0; s2 < ATTN_SIMDS; s2++) {
                mx = max(mx, t_max[s2 * 4 + r]);
            }
            float num = 0.0f;
            float den = 0.0f;
            for (uint s2 = 0; s2 < ATTN_SIMDS; s2++) {
                float wgt = t_den[s2 * 4 + r] > 0.0f ? exp(t_max[s2 * 4 + r] - mx) : 0.0f;
                num += t_acc[(s2 * 4 + r) * 128 + tid] * wgt;
                den += t_den[s2 * 4 + r] * wgt;
            }
            out[(ulong)(row0 + r) * q_dim + qh * head_dim + tid] = num / max(den, FLT_MIN);
        }
    }
}

kernel void attend_rows(
    device const half* k [[buffer(0)]],
    device const half* v [[buffer(1)]],
    device const float* q [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& kv_dim [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& base [[buffer(6)]],
    constant uint& group [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant ulong& k_base [[buffer(9)]],
    constant ulong& v_base [[buffer(10)]],
    constant uint& n_q_heads [[buffer(11)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float t_acc[ATTN_SIMDS * 128];
    threadgroup float t_max[ATTN_SIMDS];
    threadgroup float t_den[ATTN_SIMDS];

    uint qh = tg.x;
    uint row = tg.y;
    uint n_pos = base + row + 1;
    uint kv_head = qh / group;
    uint q_dim = n_q_heads * head_dim;
    device const float4* qh4 =
        (device const float4*)(q + (ulong)row * q_dim + qh * head_dim);
    float4 qv = qh4[lane];

    float run_max = -INFINITY;
    float run_den = 0.0f;
    float4 acc = float4(0.0f);
    for (uint t = sg; t < n_pos; t += ATTN_SIMDS) {
        ulong at = (ulong)t * kv_dim + (ulong)kv_head * head_dim;
        float4 kv4 = float4(((device const half4*)(k + k_base + at))[lane]);
        float s = simd_sum(dot(qv, kv4)) * scale;
        if (s > run_max) {
            float r = exp(run_max - s);
            if (run_den > 0.0f) {
                acc *= r;
                run_den *= r;
            } else {
                acc = float4(0.0f);
            }
            run_max = s;
        }
        float p = exp(s - run_max);
        run_den += p;
        float4 vv4 = float4(((device const half4*)(v + v_base + at))[lane]);
        acc += p * vv4;
    }
    ((threadgroup float4*)(t_acc + sg * 128))[lane] = acc;
    if (lane == 0) {
        t_max[sg] = run_max;
        t_den[sg] = run_den;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < head_dim) {
        float m = -INFINITY;
        for (uint s = 0; s < ATTN_SIMDS; s++) m = max(m, t_max[s]);
        float num = 0.0f;
        float den = 0.0f;
        for (uint s = 0; s < ATTN_SIMDS; s++) {
            float wgt = t_den[s] > 0.0f ? exp(t_max[s] - m) : 0.0f;
            num += t_acc[s * 128 + tid] * wgt;
            den += t_den[s] * wgt;
        }
        out[(ulong)row * q_dim + qh * head_dim + tid] = num / max(den, FLT_MIN);
    }
}

// Tanh approximation used by Gemma 3. Match ops::geglu_tanh.
kernel void geglu_tanh(
    device float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    const float x = gate[i];
    gate[i] = gemma_product(x, up[i]);
}

// SwiGLU in place over the gate buffer: the bridge that lets gate/up/down
// matmuls of one FFN encode into a single command buffer with no CPU stop.
kernel void swiglu(
    device float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float g = gate[i];
    gate[i] = (g / (1.0f + exp(-g))) * up[i];
}

// Plain device-to-device f32 copy: the one-buffer prefill rescues the
// router logits out of y_arena with this before y_arena can grow - a CPU
// readback is impossible there because nothing has committed yet.
kernel void copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    dst[i] = src[i];
}

kernel void matvec_q6_k(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n_in [[buffer(3)]],
    constant uint& n_out [[buffer(4)]],
    constant ulong& w_off [[buffer(5)]],
    device const uint* ids [[buffer(6)]],
    constant IdxArgs& idx [[buffer(7)]],
    device const float* xu [[buffer(8)]],
    uint tid [[thread_position_in_grid]])
{
    uint jt = tid / LPR;
    uint lane = tid % LPR;
    uint ycols = INDEXED ? n_out * idx.slots : n_out;
    // ROWS: the grid covers every token row's slots; tok/jr split the work
    // item, per-row math below is untouched.
    uint tok = ROWS ? jt / ycols : 0;
    uint jr = ROWS ? jt - tok * ycols : jt;
    uint slot = INDEXED ? jr / n_out : 0;
    uint j = INDEXED ? jr % n_out : jr;
    bool active = INDEXED ? (ROWS ? jt < ycols * idx.n_rows : jr < ycols) : j < n_out;
    if (!active) {
        j = 0;
        tok = 0;
        slot = 0;
    }
    if (INDEXED) {
        w += ids[(ROWS ? tok * idx.ids_stride : 0u) + slot] * idx.stride;
        x += (ulong)tok * idx.x_row_stride + (ulong)slot * idx.x_stride;
        if (SWIGLU_X) {
            xu += (ulong)tok * idx.x_row_stride + (ulong)slot * idx.x_stride;
        }
    }
    uint blocks = n_in / 256;
    device const uchar* row = w + w_off + (ulong)j * blocks * 210;
    float total[MAXT] = {0};
    for (uint b = lane; b < blocks; b += LPR) {
        device const uchar* blk = row + b * 210;
        float d = half_at(blk + 208);
        for (uint half_i = 0; half_i < 2; half_i++) {
            // 210-byte blocks are 2-aligned, so the quant bytes pair up from
            // ushort loads into registers - 12 word loads per 16-element
            // group where the old form did 48 dependent byte loads.
            device const ushort* ql16 = (device const ushort*)(blk + half_i * 64);
            device const ushort* qh16 = (device const ushort*)(blk + 128 + half_i * 32);
            device const uchar* sc = blk + 192 + half_i * 8;
            uint xh0 = b * 256 + half_i * 128;
            for (uint is = 0; is < 2; is++) {
                uint la[4];
                uint lb[4];
                uint hh[4];
                for (uint k = 0; k < 4; k++) {
                    uint base = is * 8 + k * 2;
                    la[k] = (uint)ql16[base] | ((uint)ql16[base + 1] << 16);
                    lb[k] = (uint)ql16[16 + base] | ((uint)ql16[16 + base + 1] << 16);
                    hh[k] = (uint)qh16[base] | ((uint)qh16[base + 1] << 16);
                }
                float a1[MAXT] = {0};
                float a2[MAXT] = {0};
                float a3[MAXT] = {0};
                float a4[MAXT] = {0};
                for (uint k = 0; k < 4; k++) {
                    uint l = is * 16 + k * 4;
                    float4 q1 = float4(int4(as_type<uchar4>(
                        (la[k] & 0x0F0F0F0Fu) | ((hh[k] & 0x03030303u) << 4))) - 32);
                    float4 q2 = float4(int4(as_type<uchar4>(
                        (lb[k] & 0x0F0F0F0Fu) | (((hh[k] >> 2) & 0x03030303u) << 4))) - 32);
                    float4 q3 = float4(int4(as_type<uchar4>(
                        ((la[k] >> 4) & 0x0F0F0F0Fu) | (((hh[k] >> 4) & 0x03030303u) << 4))) - 32);
                    float4 q4v = float4(int4(as_type<uchar4>(
                        ((lb[k] >> 4) & 0x0F0F0F0Fu) | (((hh[k] >> 6) & 0x03030303u) << 4))) - 32);
                    for (uint i = 0; i < TILE; i++) {
                        device const float* xi = x + i * n_in + xh0 + l;
                        float4 x1 = *(device const float4*)(xi);
                        float4 x2 = *(device const float4*)(xi + 32);
                        float4 x3 = *(device const float4*)(xi + 64);
                        float4 x4 = *(device const float4*)(xi + 96);
                        if (SWIGLU_X) {
                            device const float* ui = xu + i * n_in + xh0 + l;
                            x1 = sw4(x1, *(device const float4*)(ui));
                            x2 = sw4(x2, *(device const float4*)(ui + 32));
                            x3 = sw4(x3, *(device const float4*)(ui + 64));
                            x4 = sw4(x4, *(device const float4*)(ui + 96));
                        }
                        a1[i] += dot(q1, x1);
                        a2[i] += dot(q2, x2);
                        a3[i] += dot(q3, x3);
                        a4[i] += dot(q4v, x4);
                    }
                }
                for (uint i = 0; i < TILE; i++) {
                    total[i] += d * ((float)((char)sc[is]) * a1[i]
                        + (float)((char)sc[2 + is]) * a2[i]
                        + (float)((char)sc[4 + is]) * a3[i]
                        + (float)((char)sc[6 + is]) * a4[i]);
                }
            }
        }
    }
    for (uint i = 0; i < TILE; i++) {
        float s = lane_sum(total[i]);
        if (active && lane == 0) y[(ROWS ? tok * idx.y_row_stride : i * ycols) + (ROWS ? jr : jt)] = s;
    }
}
// ---------------------------------------------------------------------------
// Decode fused QKV for the Q4_K_M layout: wq/wk are Q4_K, wv is Q6_K, all
// over the same normed input. ONE dispatch covers n_q + n_k + n_v rows at
// NR0=2 rows per SIMD group; the row region picks the weight buffer and the
// dequant path (simdgroup-uniform, region boundaries even so a group never
// straddles - the host checks). Share the dot products with the separate
// projections to keep the fused and unfused results bit-identical.
struct MvQkvArgs {
    uint n_in;
    uint n_q;
    uint n_k;
    uint n_v;
    ulong wq_off;
    ulong wk_off;
    ulong wv_off;
    // Byte offsets into y for the q, k and v outputs.
    ulong q_off;
    ulong k_off;
    ulong v_off;
};

kernel void matvec_qkv_q4k_q6k(
    device const uchar* w_q [[buffer(0)]],
    device const uchar* w_k [[buffer(1)]],
    device const uchar* w_v [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device uchar* yb [[buffer(4)]],
    constant MvQkvArgs& qa [[buffer(5)]],
    uint3 tpg [[thread_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]])
{
    const uint total = qa.n_q + qa.n_k + qa.n_v;
    uint flat = (tpg.x / 32) * 2;
    const bool any = flat < total;
    if (!any) flat = 0;
    device const uchar* wm = w_q;
    ulong woff = qa.wq_off;
    uint j0 = flat;
    uint n_out = qa.n_q;
    device float* yout = (device float*)(yb + qa.q_off);
    const bool is_v = flat >= qa.n_q + qa.n_k;
    if (flat >= qa.n_q && !is_v) {
        wm = w_k;
        woff = qa.wk_off;
        j0 = flat - qa.n_q;
        n_out = qa.n_k;
        yout = (device float*)(yb + qa.k_off);
    } else if (is_v) {
        wm = w_v;
        woff = qa.wv_off;
        j0 = flat - qa.n_q - qa.n_k;
        n_out = qa.n_v;
        yout = (device float*)(yb + qa.v_off);
    }
    const uint nrows = any ? min(2u, n_out - j0) : 0u;
    const uint nb = qa.n_in / 256;

    if (is_v) {
        dot_projection_q6_k(wm + woff + (ulong)j0 * nb * 210, nb, nrows, x, x, false, yout + j0, tiisg);
    } else {
        dot_projection_q4_k(wm + woff + (ulong)j0 * nb * 144, nb, 2, nrows, x, x, false, yout + j0, tiisg);
    }
}

// ---------------------------------------------------------------------------
// qwen35moe: gated-delta-net decode (one token) and head_dim-256 attention.
// CPU reference: ops::gated_deltanet_step / Model::gdn_forward.
// ---------------------------------------------------------------------------

struct GdnConvArgs {
    uint channels;      // qkv row width (key_dim*2 + value_dim)
    uint d_conv;        // kernel taps (4)
    uint pad0;
    uint pad1;
    ulong conv_off;     // element offset of this layer's window in the ssm region
};

// One depthwise causal-conv step over the token's qkv row: out[c] =
// silu(sum_j w[c][j] * window[j][c] + w[c][last] * cur[c]); the window then
// shifts one row left and keeps the RAW cur row (llama.cpp kernel_ssm_conv).
kernel void gdn_conv(
    device float* qkv [[buffer(0)]],
    device float* ssm [[buffer(1)]],
    device const float* w [[buffer(2)]],
    constant GdnConvArgs& a [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= a.channels) return;
    device float* win = ssm + a.conv_off;
    const uint C = a.channels;
    float acc = 0.0f;
    for (uint j = 0; j + 1 < a.d_conv; j++) {
        acc += win[j * C + i] * w[i * a.d_conv + j];
    }
    const float cur = qkv[i];
    acc += cur * w[i * a.d_conv + a.d_conv - 1];
    for (uint j = 0; j + 2 < a.d_conv; j++) {
        win[j * C + i] = win[(j + 1) * C + i];
    }
    win[(a.d_conv - 2) * C + i] = cur;
    qkv[i] = acc / (1.0f + exp(-acc));
}

struct GdnStepArgs {
    uint heads_k;       // 16
    uint heads_v;       // 32
    uint d;             // head dim, 128
    uint key_dim;       // heads_k * d
    float eps;
    uint pad0;
    ulong state_off;    // element offset of this layer's S in the ssm region
};

// Softplus with log1p(x) evaluated via 2 * atanh(x / (2 + x)).
// When x <= 1 the series argument is at most 1/3, including the small
// exponential values for which 1 + exp(t) rounds to 1.
inline float gdn_softplus(float t) {
    if (t > 20.f) return t;
    const float x = precise::exp(t);
    if (x > 1.f) return precise::log(1.f + x);
    if (x < 2.5e-38f) return x;
    const float u = x / (2.f + x);
    const float u2 = u * u;
    float sum = 1.f / 13.f;
    #pragma clang loop unroll(full)
    for (short j = 11; j > 0; j -= 2) {
        sum = sum * u2 + 1.f / float(j);
    }
    return (2.f * u) * sum;
}


// GDN uses L2-normalized queries and keys. Form the same RMS and
// per-head scale as the F32 reference, with epsilon on the sum of squares.
inline float4 gdn_unit_vector(device const float* x, uint lane, float eps) {
    const float4 v = float4(*(device const packed_float4*)(x + lane * 4));
    const float inv = rsqrt((simd_sum(dot(v, v)) + eps) / 128.0f);
    return (v * inv) * 0.08838834764831845f; // 1 / sqrt(128)
}

// The gated deltanet recurrence for one token (a port of ggml's
// kernel_gated_delta_net_impl for n_tokens = 1, with the l2 norms folded
// in). One simdgroup per state row: 32 lanes x 4 columns each.
//   S *= exp(g); s_k = S.k; d = (v - s_k)*beta; S += k.d; y = (S.q)/sqrt(d)
// State layout matches the CPU reference: [head][out_row][key_col].
kernel void gdn_step(
    device float* ssm [[buffer(0)]],
    device const float* qkv [[buffer(1)]],
    device const float* ab [[buffer(2)]],   // [alpha(heads_v) | beta_raw(heads_v)]
    constant GdnStepArgs& args [[buffer(3)]],
    constant float* a_log [[buffer(4)]],    // [heads_v]
    constant float* dt_bias [[buffer(5)]],  // [heads_v]
    device float* out [[buffer(6)]],        // [heads_v * d]
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]])
{
    const uint tx = tpitg.x;
    const uint ty = tpitg.y;
    const uint h = tgpig.y;
    const uint i20 = tgpig.x * 4 + ty;
    const uint d = args.d;
    const uint kh = h % args.heads_k;

    device const float* q_ptr = qkv + kh * d;
    device const float* k_ptr = qkv + args.key_dim + kh * d;
    device const float* v_ptr = qkv + 2 * args.key_dim + h * d;

    // l2-normalized q/k, each simdgroup computing the head sum redundantly.
    const float4 q = gdn_unit_vector(q_ptr, tx, args.eps);
    const float4 k = gdn_unit_vector(k_ptr, tx, args.eps);

    const float sp = ab[h] + dt_bias[h];
    // softplus(alpha + dt) * a_log; the GGUF's ssm_a already holds -exp(A_log).
    const float g = gdn_softplus(sp) * a_log[h];
    const float g_exp = exp(g);
    const float beta = 1.0f / (1.0f + exp(-ab[args.heads_v + h]));

    device float* s_ptr = ssm + args.state_off + (ulong)h * d * d + (ulong)i20 * d;
    float ls0 = s_ptr[tx*4+0] * g_exp;
    float ls1 = s_ptr[tx*4+1] * g_exp;
    float ls2 = s_ptr[tx*4+2] * g_exp;
    float ls3 = s_ptr[tx*4+3] * g_exp;
    const float s_k = simd_sum(dot(float4(ls0, ls1, ls2, ls3), k));
    const float dv = (v_ptr[i20] - s_k) * beta;
    ls0 += k.x * dv; ls1 += k.y * dv; ls2 += k.z * dv; ls3 += k.w * dv;
    const float y = simd_sum(dot(float4(ls0, ls1, ls2, ls3), q)) * rsqrt((float)d);
    s_ptr[tx*4+0] = ls0; s_ptr[tx*4+1] = ls1; s_ptr[tx*4+2] = ls2; s_ptr[tx*4+3] = ls3;
    if (tx == 0) {
        out[h * d + i20] = y;
    }
}

// One SIMD group per 128-wide head. Each lane normalizes and gates
// four values, avoiding the second reduction and its threadgroup barrier.
inline void gdn_gate(device float* y, device const float* z,
                     constant float* w, float eps, uint lane) {
    const uint at = lane * 4;
    const float4 v = float4(*(device const packed_float4*)(y + at));
    const float scale = rsqrt(simd_sum(dot(v, v)) / 128.0f + eps);
    for (uint i = 0; i < 4; ++i) {
        const float g = z[at + i];
        // Preserve the intermediate rounding of RMSNorm and the learned
        // weight before applying SiLU to the independent gate.
        const float val = precise::fma(v[i], scale, 0.f);
        const float proj = precise::fma(val, w[at + i], 0.f);
        const float act = g / (1.f + exp(-g));
        y[at + i] = precise::fma(proj, act, 0.f);
    }
}

kernel void gdn_out_norm(
    device float* y [[buffer(0)]],
    device const float* z [[buffer(1)]],
    constant float* w [[buffer(2)]],
    constant uint& heads_v [[buffer(3)]],
    constant uint& d [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint h [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = h * d;
    gdn_gate(y + row, z + row, w, eps, lane);
}

// Gemma 3 scales Q by 1/sqrt(256) before converting it to half.
// Preserve the subnormal rounding at that scale. Conversion back
// to float allows every attention kernel to use its normal score scale.
inline float query256(float x, uint rot_dim, uint rope_norm) {
    return rot_dim == 256 ? float(half(x * 0.0625f)) * 16.0f : qk_query(x, rope_norm);
}

// qk_prep for head_dim 256 (qwen35moe full-attention layers): 8 registers
// per lane instead of 4, and the fused output gate riding inside the q
// projection ([q(256) | gate(256)] per head) split out to its own buffer.
// Qwen hybrid layers rotate the first 64 dimensions. Gemma rotates the entire head.
struct QkPrep256Args {
    uint n_heads;
    uint n_kv_heads;
    uint kv_dim;
    float eps;
    uint pos;
    uint has_qk_norm;
    uint rot_dim;
    uint gate_in_q;
    ulong k_base;
    ulong v_base;
    uint rope_norm;
    uint pad0;
};

kernel void qk_prep256(
    device float* q [[buffer(0)]],        // in: interleaved [q|gate] rows when gate_in_q
    device float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device half* cache [[buffer(3)]],
    constant QkPrep256Args& a [[buffer(4)]],
    constant float* qw [[buffer(5)]],
    constant float* kw [[buffer(6)]],
    constant float2* rope [[buffer(7)]],
    device float* q_out [[buffer(8)]],    // deinterleaved normed q
    device float* gate_out [[buffer(9)]], // raw gate rows (sigmoid applied post-attention)
    uint hid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint hd = 256;
    if (hid >= a.n_heads + a.n_kv_heads) {
        // v head: narrow to half and store.
        const uint kvh = hid - a.n_heads - a.n_kv_heads;
        device const float* src = v + kvh * hd;
        device half* dst = cache + a.v_base + (ulong)a.pos * a.kv_dim + kvh * hd;
        for (uint e = lane; e < hd; e += 32) {
            dst[e] = (half)src[e];
        }
        return;
    }
    const bool is_q = hid < a.n_heads;
    const uint src_stride = (is_q && a.gate_in_q != 0) ? 2 * hd : hd;
    device float* xh = is_q ? (q + hid * src_stride) : (k + (hid - a.n_heads) * hd);
    constant float* w = is_q ? qw : kw;
    uint idx[8];
    for (uint j = 0; j < 8; j++) {
        idx[j] = (a.rope_norm != 0 && j < 2) ? (2 * lane + j) : (lane + j * 32);
    }
    float e[8];
    for (uint j = 0; j < 8; j++) {
        e[j] = xh[idx[j]];
    }
    if (a.gate_in_q != 0 && is_q) {
        device float* gs = q + hid * 2 * hd + hd;
        for (uint j = 0; j < 8; j++) {
            gate_out[hid * hd + lane + j * 32] = gs[lane + j * 32];
        }
    }
    if (a.has_qk_norm != 0) {
        const float4 x0 = *(device const float4*)(xh + lane * 4);
        const float4 x1 = *(device const float4*)(xh + lane * 4 + 128);
        // A 256-wide head spans two sets of 32 contiguous float4s.
        // Finish each reduction before combining the partial norms.
        const float ss = simd_sum(dot(x0, x0)) + simd_sum(dot(x1, x1));
        const float scale = rsqrt(ss / (float)hd + a.eps);
        for (uint j = 0; j < 8; ++j) {
            e[j] = qk_normalized(e[j], scale, w[idx[j]]);
        }
    }
    // Full-width NeoX rotates across the two halves. Partial rotary
    // covers one pair per lane, leaving the upper 192 values untouched.
    const uint rot_h = a.rot_dim / 2;
    const uint pairs = rot_h / 32;
    for (uint j = 0; j < pairs; ++j) {
        const float2 r = rope[32 * j + lane];
        const float x = e[j], y = e[j + pairs];
        e[j] = precise::fma(x, r.y, -y * r.x);
        e[j + pairs] = precise::fma(y, r.y, x * r.x);
    }
    if (is_q) {
        for (uint j = 0; j < 8; j++) {
            q_out[hid * hd + idx[j]] = query256(e[j], a.rot_dim, a.rope_norm);
        }
    } else {
        const uint kvh = hid - a.n_heads;
        device half* dst = cache + a.k_base + (ulong)a.pos * a.kv_dim + kvh * hd;
        for (uint j = 0; j < 8; j++) {
            dst[idx[j]] = (half)e[j];
        }
    }
}

// Distribute the score dot products across the whole workgroup, then
// normalize consecutive groups of 32 keys independently. Each group sums
// the values in token order, with one final reduction across groups.
inline void attention_tiles_256(
    device const half4* k, device const half4* v, device const float4* q, device float4* out,
    threadgroup float4* partial, threadgroup float* scores, threadgroup float* peaks,
    threadgroup float* weights, uint count, uint stride, float scale, uint tid, uint sg, uint lane
) {
    float4 a = q[lane], b = q[lane + 32];
    #pragma clang loop unroll_count(2)
    for (uint t = sg; t < count; t += 16) {
        const ulong index = (ulong)t * stride + lane;
        float s = dot(a, float4(k[index])) + dot(b, float4(k[index + 32]));
        float z = simd_sum(s) * scale;
        if (!lane) scores[t] = z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = tid < count ? scores[tid] : -FLT_MAX;
    float peak = simd_max(s);
    float p = tid < count ? exp(s - peak) : 0.f;
    float den = simd_sum(p);
    if (tid < count) scores[tid] = p;
    if (lane == 0) {
        peaks[sg] = peak;
        weights[sg] = den;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tiles = (count + 31) / 32;
    for (ushort part = tid / 64; part < tiles; part += 8) {
        const ushort dst = tid % 64;
        const uint start = part * 32;
        const uint end = min(start + 32, count);
        float4 x = 0;
        #pragma clang loop unroll_count(4)
        for (uint t = start; t < end; ++t) {
            x += scores[t] * float4(v[(ulong)t * stride + dst]);
        }
        partial[dst * 16 + part] = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top = simd_max(peaks[lane % 16]);
    float f = lane < tiles ? exp(peaks[lane] - top) : 0.f;
    float inv = 1.f / simd_sum(f * weights[lane % 16]);
    #pragma clang loop unroll(full)
    for (ushort dst = sg; dst < 64; dst += 16) {
        float4 sum = simd_sum(lane < tiles ? partial[dst * 16 + lane] * f : float4(0.f));
        if (!lane) out[dst] = sum * inv;
    }
}

// Decode attention for head_dim 256: attend_s32 with two float4 of q per
// lane. 16 simdgroups, not 32: t_acc[32*256] would exceed the 32 KB
// threadgroup-memory limit by 256 bytes.
template<bool Aligned>
kernel void attend_s32_256(
    device const half* k [[buffer(0)]],
    device const half* v [[buffer(1)]],
    device const float* q [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& kv_dim [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& n_pos [[buffer(6)]],
    constant uint& group [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant ulong& k_base [[buffer(9)]],
    constant ulong& v_base [[buffer(10)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float t_acc[16 * 256];
    threadgroup float t_max[16];
    threadgroup float t_den[16];

    threadgroup float scores[512];
    if (Aligned && n_pos <= 512) {
        const uint h = (qh / group) * 64;
        const ulong at = qh * 64;
        attention_tiles_256((device const half4*)(k + k_base) + h,
                            (device const half4*)(v + v_base) + h,
                            (device const float4*)q + at, (device float4*)out + at,
                            (threadgroup float4*)t_acc, scores, t_max, t_den, n_pos, kv_dim / 4,
                            scale, tid, sg, lane);
        return;
    }
    const uint kv_head = qh / group;
    device const float4* qh4 = (device const float4*)(q + qh * head_dim);
    const float4 qv0 = qh4[lane];
    const float4 qv1 = qh4[lane + 32];

    float run_max = -INFINITY;
    float run_den = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    for (uint t = sg; t < n_pos; t += 16u) {
        const ulong at = (ulong)t * kv_dim + (ulong)kv_head * head_dim;
        const float4 ka = float4(((device const half4*)(k + k_base + at))[lane]);
        const float4 kb = float4(((device const half4*)(k + k_base + at))[lane + 32]);
        const float s = simd_sum(dot(qv0, ka) + dot(qv1, kb)) * scale;
        if (s > run_max) {
            const float r = exp(run_max - s);
            if (run_den > 0.0f) {
                acc0 *= r; acc1 *= r;
                run_den *= r;
            } else {
                acc0 = float4(0.0f); acc1 = float4(0.0f);
            }
            run_max = s;
        }
        const float p = exp(s - run_max);
        run_den += p;
        const float4 va = float4(((device const half4*)(v + v_base + at))[lane]);
        const float4 vb = float4(((device const half4*)(v + v_base + at))[lane + 32]);
        acc0 += p * va;
        acc1 += p * vb;
    }

    ((threadgroup float4*)(t_acc + sg * 256))[lane] = acc0;
    ((threadgroup float4*)(t_acc + sg * 256))[lane + 32] = acc1;
    if (lane == 0) {
        t_max[sg] = run_max;
        t_den[sg] = run_den;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < head_dim) {
        float m = -INFINITY;
        for (uint s = 0; s < 16u; s++) m = max(m, t_max[s]);
        float num = 0.0f;
        float den = 0.0f;
        for (uint s = 0; s < 16u; s++) {
            const float wgt = t_den[s] > 0.0f ? exp(t_max[s] - m) : 0.0f;
            num += t_acc[s * 256 + tid] * wgt;
            den += t_den[s] * wgt;
        }
        out[qh * head_dim + tid] = num / max(den, FLT_MIN);
    }
}
using attend_s32_256_t = decltype(attend_s32_256<false>);
template [[host_name("attend_s32_256")]] kernel attend_s32_256_t attend_s32_256<false>;
template [[host_name("attend_s32_256_aligned")]] kernel attend_s32_256_t attend_s32_256<true>;

// ---------------------------------------------------------------------------
// qwen35moe prefill (batched over a chunk of m tokens).
// ---------------------------------------------------------------------------

// qwen35moe: the sigmoid output gate scales the attention output before wo.
kernel void attn_gate_mul(
    device float* attn [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    const float g = gate[i];
    attn[i] *= 1.0f / (1.0f + exp(-g));
}

struct GdnConvBatchArgs {
    uint channels;
    uint d_conv;
    uint m;
    uint pad0;
    ulong conv_off;     // this layer's window in the ssm region (d_conv-1 rows)
};

// The depthwise causal conv over a whole chunk. Row i mixes the d_conv-1
// preceding RAW qkv rows: the window from the session for i < d_conv-1,
// the chunk's own rows after that (llama.cpp kernel_ssm_conv over
// [state | chunk]). Input and output are different buffers - row i+1..i+3
// still need row i's raw value. The session window is only READ here; the
// tail rows land in it later, after a barrier (a concurrent rewrite would
// race the early rows' reads).
kernel void gdn_conv_batch(
    device const float* qkv [[buffer(0)]],   // [m][channels] raw rows
    device float* qkc [[buffer(1)]],         // [m][channels] silu(conv) out
    device const float* ssm [[buffer(2)]],
    device const float* w [[buffer(3)]],
    constant GdnConvBatchArgs& a [[buffer(4)]],
    device float* slots [[buffer(5)]],
    constant uint& slot_total [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint i [[thread_index_in_threadgroup]])
{
    const uint c = tgp.x * 256 + i;
    if (c >= a.channels) return;
    const uint row = tgp.y;
    const uint C = a.channels;
    device const float* win = ssm + a.conv_off;
    const uint K = a.d_conv - 1;
    float acc = 0.0f;
    for (uint j = 0; j < K; j++) {
        // virtual index of the source row: negative reads the window.
        const int src = (int)row - (int)(K - j);
        const float v = src >= 0 ? qkv[(uint)src * C + c] : win[(uint)(src + (int)K) * C + c];
        acc += v * w[c * a.d_conv + j];
    }
    const float cur = qkv[row * C + c];
    acc += cur * w[c * a.d_conv + K];
    qkc[row * C + c] = acc / (1.0f + exp(-acc));
    // Rollback slots (MTP verification): this raw row is one of the last K
    // window rows for slots row..row+K-1; the session window rows (read by
    // the first K chunk rows) seed slots 0..K-1 the same way. The conv
    // section sits at a.conv_off within each slot, mirroring the region.
    if (slot_total != 0) {
        for (uint r = row; r < min(row + K, a.m); r++) {
            const uint wj = K - 1 - (r - row);
            slots[(ulong)r * slot_total + a.conv_off + wj * C + c] = cur;
        }
        if (row == 0) {
            for (uint j = 0; j < K; j++) {
                const float v = win[j * C + c];
                // Session window row j (virtual raw row j-K) sits in slot
                // r's window at position j-1-r: slot r's window position p
                // holds raw row r-K+1+p, and j-K = r-K+1+p gives p = j-1-r.
                // Positions beyond that (p >= K-1-r, i.e. raw rows >= 0)
                // belong to the per-row threads - the r < j bound keeps the
                // two halves disjoint, no race.
                for (uint r = 0; r < j; r++) {
                    slots[(ulong)r * slot_total + a.conv_off + (j - 1 - r) * C + c] = v;
                }
            }
        }
    }
}

struct GdnStepBatchArgs {
    uint heads_k;
    uint heads_v;
    uint d;
    uint key_dim;
    uint m;
    float eps;
    ulong state_off;
};

// Keep eight state rows per SIMD group in registers across the chunk.
// These rows share Q/K normalization, decay and beta at each token.
// Grid (d / GDN_ROWS_PER_GROUP, heads_v), threads (32, 4).
// When slot_total != 0, the per-row states ALSO land in the rollback slots
// (MTP verification): after token t every thread dumps its register row
// into slot t, whose layout mirrors the whole SSM region, so a partial
// round rolls back with one contiguous copy instead of a replay.
kernel void gdn_step_batch(
    device float* ssm [[buffer(0)]],
    device const float* qkc [[buffer(1)]],   // [m][channels] post-conv
    device const float* alpha [[buffer(2)]], // [m][heads_v]
    device const float* beta_raw [[buffer(3)]],
    constant GdnStepBatchArgs& args [[buffer(4)]],
    constant float* a_log [[buffer(5)]],
    constant float* dt_bias [[buffer(6)]],
    device float* out [[buffer(7)]],         // [m][heads_v * d]
    device float* slots [[buffer(8)]],
    constant uint& slot_total [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]])
{
    const uint tx = tpitg.x;
    const uint ty = tpitg.y;
    const uint h = tgpig.y;
    constexpr ushort rows = 8;
    const uint first = (tgpig.x * 4 + ty) * rows;
    const uint d = args.d;
    const uint kh = h % args.heads_k;
    const uint channels = 2 * args.key_dim + args.heads_v * d;

    // State and rollback offsets are in floats, with no vector alignment
    // requirement. Each lane handles four adjacent columns in each row.
    const ulong offset = args.state_off + (ulong)h * d * d + first * d + tx * 4;
    float4 state[rows];
    for (ushort i = 0; i < rows; ++i) {
        state[i] = float4(*(device const packed_float4*)(ssm + offset + i * d));
    }
    #pragma clang loop unroll(disable)
    for (uint t = 0; t < args.m; t++) {
        device const float* q_ptr = qkc + (ulong)t * channels + kh * d;
        device const float* k_ptr = qkc + (ulong)t * channels + args.key_dim + kh * d;
        device const float* v_ptr = qkc + (ulong)t * channels + 2 * args.key_dim + h * d;

        const float4 q = gdn_unit_vector(q_ptr, tx, args.eps);
        const float4 k = gdn_unit_vector(k_ptr, tx, args.eps);

        const float sp = alpha[(ulong)t * args.heads_v + h] + dt_bias[h];
        const float g = gdn_softplus(sp) * a_log[h];
        const float g_exp = exp(g);
        const float beta = 1.0f / (1.0f + exp(-beta_raw[(ulong)t * args.heads_v + h]));

        #pragma clang loop unroll(full)
        for (ushort i = 0; i < rows; ++i) {
            float4 s = state[i] * g_exp;
            const float s_k = simd_sum(dot(s, k));
            const float dv = (v_ptr[first + i] - s_k) * beta;
            s += k * dv;
            state[i] = s;
            const float y = simd_sum(dot(s, q)) * rsqrt((float)d);
            if (tx == 0) {
                out[(ulong)t * args.heads_v * d + h * d + first + i] = y;
            }
            if (slot_total != 0) {
                device float* slot = slots + (ulong)t * slot_total + offset + i * d;
                *(device packed_float4*)slot = packed_float4(s);
            }
        }
    }
    for (ushort i = 0; i < rows; ++i) {
        *(device packed_float4*)(ssm + offset + i * d) = packed_float4(state[i]);
    }
}

// The gated per-head rmsnorm over the recurrence output, times silu(z),
// batched with one SIMD group per (head, token).
kernel void gdn_out_norm_batch(
    device float* y [[buffer(0)]],         // [m][heads_v * d]
    device const float* z [[buffer(1)]],   // [m][heads_v * d]
    constant float* w [[buffer(2)]],
    constant uint& heads_v [[buffer(3)]],
    constant uint& d [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = (tgp.y * heads_v + tgp.x) * d;
    gdn_gate(y + row, z + row, w, eps, lane);
}

// Batched qk_prep for head_dim 256 (qwen35moe): one threadgroup per
// (head, row); the fused output gate splits out of the q projection rows.
struct QkPrepBatch256Args {
    uint n_heads;
    uint n_kv_heads;
    uint kv_dim;
    float eps;
    uint base;          // first row's position
    uint has_qk_norm;
    uint rot_dim;
    uint gate_in_q;
    ulong k_base;
    ulong v_base;
    uint rope_norm;
    uint pad0;
};

kernel void qk_prep_batch256(
    device float* q [[buffer(0)]],        // [m][2*256] interleaved when gate_in_q
    device float* k [[buffer(1)]],        // [m][kv_dim]
    device const float* v [[buffer(2)]],
    device half* cache [[buffer(3)]],
    constant QkPrepBatch256Args& a [[buffer(4)]],
    constant float* qw [[buffer(5)]],
    constant float* kw [[buffer(6)]],
    device const float2* rope [[buffer(7)]],  // [m][rot_dim/2]
    device float* q_out [[buffer(8)]],    // [m][n_heads*256] deinterleaved
    device float* gate_out [[buffer(9)]], // [m][n_heads*256] raw gate rows
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint hd = 256;
    const uint hid = tgp.x;
    const uint row = tgp.y;
    const uint pos = a.base + row;
    if (hid >= a.n_heads + a.n_kv_heads) {
        const uint kvh = hid - a.n_heads - a.n_kv_heads;
        device const float* src = v + (ulong)row * a.kv_dim + kvh * hd;
        device half* dst = cache + a.v_base + (ulong)pos * a.kv_dim + kvh * hd;
        for (uint e = lane; e < hd; e += 32) {
            dst[e] = (half)src[e];
        }
        return;
    }
    const bool is_q = hid < a.n_heads;
    const uint src_stride = (is_q && a.gate_in_q != 0) ? 2 * hd : hd;
    device float* xh = is_q
        ? (q + (ulong)row * a.n_heads * src_stride + hid * src_stride)
        : (k + (ulong)row * a.kv_dim + (hid - a.n_heads) * hd);
    constant float* w = is_q ? qw : kw;
    uint idx[8];
    for (uint j = 0; j < 8; j++) {
        idx[j] = (a.rope_norm != 0 && j < 2) ? (2 * lane + j) : (lane + j * 32);
    }
    float e[8];
    for (uint j = 0; j < 8; j++) {
        e[j] = xh[idx[j]];
    }
    if (a.gate_in_q != 0 && is_q) {
        device float* gs = q + (ulong)row * a.n_heads * 2 * hd + hid * 2 * hd + hd;
        device float* gd = gate_out + (ulong)row * a.n_heads * hd + hid * hd;
        for (uint j = 0; j < 8; j++) {
            gd[lane + j * 32] = gs[lane + j * 32];
        }
    }
    if (a.has_qk_norm != 0) {
        const float4 x0 = *(device const float4*)(xh + lane * 4);
        const float4 x1 = *(device const float4*)(xh + lane * 4 + 128);
        // A 256-wide head spans two sets of 32 contiguous float4s.
        // Finish each reduction before combining the partial norms.
        const float ss = simd_sum(dot(x0, x0)) + simd_sum(dot(x1, x1));
        const float scale = rsqrt(ss / (float)hd + a.eps);
        for (uint j = 0; j < 8; ++j) {
            e[j] = qk_normalized(e[j], scale, w[idx[j]]);
        }
    }
    // Full-width NeoX rotates across the two halves. Partial rotary
    // covers one pair per lane, leaving the upper 192 values untouched.
    const uint rot_h = a.rot_dim / 2;
    const uint pairs = rot_h / 32;
    for (uint j = 0; j < pairs; ++j) {
        const float2 r = rope[(ulong)row * rot_h + 32 * j + lane];
        const float x = e[j], y = e[j + pairs];
        e[j] = precise::fma(x, r.y, -y * r.x);
        e[j + pairs] = precise::fma(y, r.y, x * r.x);
    }
    if (is_q) {
        device float* dst = q_out + (ulong)row * a.n_heads * hd + hid * hd;
        for (uint j = 0; j < 8; j++) {
            dst[idx[j]] = query256(e[j], a.rot_dim, a.rope_norm);
        }
    } else {
        const uint kvh = hid - a.n_heads;
        device half* dst = cache + a.k_base + (ulong)pos * a.kv_dim + kvh * hd;
        for (uint j = 0; j < 8; j++) {
            dst[idx[j]] = (half)e[j];
        }
    }
}

// Causal attention over every chunk row for head_dim 256: one threadgroup
// per (q head, row), row i covering base + i + 1 positions (attend_s32_256's
// body with the row from grid.y).
template<bool Aligned>
kernel void attend_rows256(
    device const half* k [[buffer(0)]],
    device const half* v [[buffer(1)]],
    device const float* q [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& kv_dim [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& base [[buffer(6)]],
    constant uint& group [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant ulong& k_base [[buffer(9)]],
    constant ulong& v_base [[buffer(10)]],
    constant uint& n_heads [[buffer(11)]],
    constant uint& window [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float t_acc[16 * 256];
    threadgroup float t_max[16];
    threadgroup float t_den[16];

    const uint qh = tgp.x;
    const uint row = tgp.y;
    const uint n_pos = base + row + 1;
    threadgroup float scores[512];
    if (Aligned && n_pos <= 512 && (!window || n_pos <= window)) {
        const uint h = (qh / group) * 64;
        const ulong at = ((ulong)row * n_heads + qh) * 64;
        attention_tiles_256((device const half4*)(k + k_base) + h,
                            (device const half4*)(v + v_base) + h,
                            (device const float4*)q + at, (device float4*)out + at,
                            (threadgroup float4*)t_acc, scores, t_max, t_den, n_pos, kv_dim / 4,
                            scale, tid, sg, lane);
        return;
    }
    const uint kv_head = qh / group;
    device const float4* qh4 =
        (device const float4*)(q + ((ulong)row * n_heads + qh) * head_dim);
    const float4 qv0 = qh4[lane];
    const float4 qv1 = qh4[lane + 32];

    float run_max = -INFINITY;
    float run_den = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    const uint first = window ? n_pos - min(n_pos, window) : 0;
    for (uint t = first + sg; t < n_pos; t += 16u) {
        const ulong at = (ulong)t * kv_dim + (ulong)kv_head * head_dim;
        const float4 ka = float4(((device const half4*)(k + k_base + at))[lane]);
        const float4 kb = float4(((device const half4*)(k + k_base + at))[lane + 32]);
        const float s = simd_sum(dot(qv0, ka) + dot(qv1, kb)) * scale;
        if (s > run_max) {
            const float r = exp(run_max - s);
            if (run_den > 0.0f) {
                acc0 *= r; acc1 *= r;
                run_den *= r;
            } else {
                acc0 = float4(0.0f); acc1 = float4(0.0f);
            }
            run_max = s;
        }
        const float p = exp(s - run_max);
        run_den += p;
        const float4 va = float4(((device const half4*)(v + v_base + at))[lane]);
        const float4 vb = float4(((device const half4*)(v + v_base + at))[lane + 32]);
        acc0 += p * va;
        acc1 += p * vb;
    }

    ((threadgroup float4*)(t_acc + sg * 256))[lane] = acc0;
    ((threadgroup float4*)(t_acc + sg * 256))[lane + 32] = acc1;
    if (lane == 0) {
        t_max[sg] = run_max;
        t_den[sg] = run_den;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < head_dim) {
        float m = -INFINITY;
        for (uint s = 0; s < 16u; s++) m = max(m, t_max[s]);
        float num = 0.0f;
        float den = 0.0f;
        for (uint s = 0; s < 16u; s++) {
            const float wgt = t_den[s] > 0.0f ? exp(t_max[s] - m) : 0.0f;
            num += t_acc[s * 256 + tid] * wgt;
            den += t_den[s] * wgt;
        }
        out[((ulong)row * n_heads + qh) * head_dim + tid] = num / max(den, FLT_MIN);
    }
}
using attend_rows256_t = decltype(attend_rows256<false>);
template [[host_name("attend_rows256")]] kernel attend_rows256_t attend_rows256<false>;
template [[host_name("attend_rows256_aligned")]] kernel attend_rows256_t attend_rows256<true>;

// Each lane contributes eight dimensions to the attention score.
// Keep one probability per lane while summing a tile of 32 values.
kernel void gemma_parts(
    device const half* k [[buffer(0)]],
    device const half* v [[buffer(1)]],
    device const float4* q [[buffer(2)]],
    device float4* numerators [[buffer(3)]],
    constant uint& kv_dim [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& n_pos [[buffer(6)]],
    constant uint& group [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant ulong& k_base [[buffer(9)]],
    constant ulong& v_base [[buffer(10)]],
    device float2* stats [[buffer(11)]],
    constant uint& parts [[buffer(12)]],
    constant uint& lead [[buffer(13)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint nsg = nt / 32;
    const uint qh = tg / parts, part = tg % parts;
    const uint stride = kv_dim / 4;
    const uint ke = 64 * (qh / group);
    device const half4* kk = (device const half4*)(k + k_base) + ke;
    device const half4* vv = (device const half4*)(v + v_base) + ke;
    float4 a = q[qh * 64 + lane], b = q[qh * 64 + lane + 32];
    float4 x = 0, y = 0;
    float peak = -FLT_MAX;
    float den = 0;
    uint end = n_pos + lead;
    for (uint base = (part * nsg + sg) * 32; base < end; base += 32 * 32 * nsg) {
        const uint start = max(base, lead);
        const uint stop = min(base + 32, end);
        if (stop <= start) continue;
        float score = -FLT_MAX;
        #pragma clang loop unroll_count(4)
        for (uint t = start; t < stop; ++t) {
            const ulong i = (ulong)(t - lead) * stride + lane;
            float dotp = dot(a, float4(kk[i])) + dot(b, float4(kk[i + 32]));
            float value = simd_sum(dotp) * scale;
            if (t - base == lane) score = value;
        }
        float old = peak;
        peak = max(peak, simd_max(score));
        float keep = exp(old - peak);
        float p = exp(score - peak);
        den = den * keep + simd_sum(p);
        x *= keep;
        y *= keep;
        #pragma clang loop unroll_count(4)
        for (uint t = start; t < stop; ++t) {
            const ulong i = (ulong)(t - lead) * stride + lane;
            float w = simd_shuffle(p, ushort(t - base));
            x += w * float4(vv[i]);
            y += w * float4(vv[i + 32]);
        }
    }
    threadgroup float4 values[2 * 64];
    threadgroup float2 md[2];
    for (uint step = nsg / 2; step > 0; step /= 2) {
        if (sg >= step && sg < 2 * step) {
            values[(sg - step) * 64 + lane] = x;
            values[(sg - step) * 64 + lane + 32] = y;
            if (!lane) md[sg - step] = float2(peak, den);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < step) {
            const float2 other = md[sg];
            const float top = max(peak, other.x);
            const float l = exp(peak - top);
            const float r = exp(other.x - top);
            x = x * l + values[sg * 64 + lane] * r;
            y = y * l + values[sg * 64 + lane + 32] * r;
            den = den * l + other.y * r;
            peak = top;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg == 0) {
        const uint at = (qh * 64 + lane) * parts + part;
        numerators[at] = x;
        numerators[at + 32 * parts] = y;
        if (!lane) stats[tg] = float2(peak, den);
    }
}

kernel void gemma_merge(
    device const float4* num [[buffer(0)]],
    device const float2* md [[buffer(1)]],
    device float4* out [[buffer(2)]],
    constant uint& parts [[buffer(3)]],
    uint qh [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const float2 v = lane < parts ? md[qh * parts + lane] : float2(-FLT_MAX, 0.f);
    float top = simd_max(v.x);
    float factor = v.y > 0 ? exp(v.x - top) : 0.f;
    float inv = 1.f / simd_sum(factor * v.y);
    for (uint i = sg; i < 64; i += nt / 32) {
        uint index = qh * 64 + i;
        float4 p = lane < parts ? num[index * parts + lane] : float4(0.f);
        float4 val = simd_sum(p * factor);
        if (!lane) out[index] = val * inv;
    }
}

// ---------------------------------------------------------------------------
// Mamba2 (Nemotron-H). `proj` rows are the input projection: z [d_inner],
// xBC [channels], dt [n_head]. `consts` holds the small per-layer vectors,
// addressed by the offsets in the arguments.
// ---------------------------------------------------------------------------
struct MambaArgs {
    uint d_inner;
    uint d_in;
    uint channels;
    uint bc;
    uint n_head;
    uint head_dim;
    uint heads_per_group;
    uint group_dim;
    uint d_conv;
    uint m;
    float eps;
    uint taps;      // [d_conv][channels]
    uint conv_bias; // [channels]
    uint dt_bias;   // [n_head]
    uint a;         // [n_head]
    uint d;         // [n_head]
    uint norm;      // [d_inner]
    uint pad;
    ulong conv_off;
    ulong state_off;
};

inline float mamba_silu(float x) { return x / (1.0f + exp(-x)); }

// Depthwise causal conv and SiLU, one thread per (channel, row). Rows before
// the batch come from the session window.
kernel void mamba_conv(
    device const float* proj [[buffer(0)]],
    device float* xbc [[buffer(1)]],
    device const float* ssm [[buffer(2)]],
    device const float* consts [[buffer(3)]],
    constant MambaArgs& a [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint i [[thread_index_in_threadgroup]])
{
    const uint c = tgp.x * 256 + i;
    if (c >= a.channels) return;
    const uint row = tgp.y;
    const uint kept = a.d_conv - 1;
    float acc = consts[a.conv_bias + c];
    for (uint j = 0; j < a.d_conv; j++) {
        const float v = row + j >= kept
            ? proj[(ulong)(row + j - kept) * a.d_in + a.d_inner + c]
            : ssm[a.conv_off + (row + j) * a.channels + c];
        acc += v * consts[a.taps + j * a.channels + c];
    }
    xbc[(ulong)row * a.channels + c] = mamba_silu(acc);
}

// Move the session window to the last d_conv - 1 raw rows. A channel reads
// all its old values before it writes, so short batches need no scratch.
kernel void mamba_window(
    device const float* proj [[buffer(0)]],
    device float* ssm [[buffer(1)]],
    constant MambaArgs& a [[buffer(2)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= a.channels) return;
    const uint kept = a.d_conv - 1;
    float v[8];
    for (uint j = 0; j < kept; j++) {
        v[j] = a.m + j >= kept
            ? proj[(ulong)(a.m + j - kept) * a.d_in + a.d_inner + c]
            : ssm[a.conv_off + (a.m + j) * a.channels + c];
    }
    for (uint j = 0; j < kept; j++) {
        ssm[a.conv_off + j * a.channels + c] = v[j];
    }
}

// The selective scan and the output gate. A SIMD group owns eight channels
// of one head and keeps their state (128 floats each, four per lane) in
// registers for the whole batch.
kernel void mamba_scan(
    device float* ssm [[buffer(0)]],
    device const float* proj [[buffer(1)]],
    device const float* xbc [[buffer(2)]],
    device float* out [[buffer(3)]], // [m][d_inner]
    device const float* consts [[buffer(4)]],
    constant MambaArgs& a [[buffer(5)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr ushort rows = 8;
    const uint first = (tgp * 4 + sg) * rows;
    if (first >= a.d_inner) return;
    const uint h = first / a.head_dim;
    const uint group = h / a.heads_per_group;
    const uint write = a.d_inner + group * 128 + lane * 4;
    const uint read = write + a.bc;
    const float bias = consts[a.dt_bias + h];
    const float rate = consts[a.a + h];
    const float skip = consts[a.d + h];

    device float* cell = ssm + a.state_off + (ulong)first * 128 + lane * 4;
    float4 state[rows];
    for (ushort c = 0; c < rows; c++) {
        state[c] = float4(*(device const packed_float4*)(cell + c * 128));
    }
    #pragma clang loop unroll(disable)
    for (uint t = 0; t < a.m; t++) {
        device const float* p = proj + (ulong)t * a.d_in;
        device const float* r = xbc + (ulong)t * a.channels;
        const float step = gdn_softplus(p[a.d_inner + a.channels + h] + bias);
        const float decay = exp(step * rate);
        const float4 b = float4(*(device const packed_float4*)(r + write)) * step;
        const float4 cv = float4(*(device const packed_float4*)(r + read));
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < rows; c++) {
            const float x = r[first + c];
            const float4 s = state[c] * decay + b * x;
            state[c] = s;
            const float sum = simd_sum(dot(s, cv));
            if (lane == 0) {
                out[(ulong)t * a.d_inner + first + c] =
                    (sum + x * skip) * mamba_silu(p[first + c]);
            }
        }
    }
    for (ushort c = 0; c < rows; c++) {
        *(device packed_float4*)(cell + c * 128) = packed_float4(state[c]);
    }
}

// RMS norm of each channel group of each row, in place.
kernel void mamba_group_norm(
    device float* y [[buffer(0)]],
    device const float* consts [[buffer(1)]],
    constant MambaArgs& a [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[4];
    device float* row = y + (ulong)tgp.y * a.d_inner + tgp.x * a.group_dim;
    device const float* w = consts + a.norm + tgp.x * a.group_dim;
    float sum = 0.0f;
    for (uint i = tid; i < a.group_dim; i += 128) sum += row[i] * row[i];
    partial[sg] = simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = partial[0] + partial[1] + partial[2] + partial[3];
    const float scale = rsqrt(total / (float)a.group_dim + a.eps);
    for (uint i = tid; i < a.group_dim; i += 128) row[i] = row[i] * scale * w[i];
}

kernel void relu_sqr(
    device float* x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    const float r = max(x[i], 0.0f);
    x[i] = r * r;
}

// Store unrotated K or V rows into the half-precision cache.
kernel void store_kv_rows(
    device const float* src [[buffer(0)]],
    device half* cache [[buffer(1)]],
    constant ulong& offset [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    cache[offset + i] = half(src[i]);
}
