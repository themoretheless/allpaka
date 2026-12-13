// Minimal device-side typedefs (no stdint.h / cuda_fp16.h / math.h).
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef signed char int8_t;
typedef int int32_t;
typedef signed short int16_t;

// IEEE754 binary16 <-> binary32 via hardware CVT (software poly was a
// major tax on every dequant / attend load).
__device__ __forceinline__ float half_bits_to_f32(uint16_t h) {
    float f;
    asm volatile("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ float scale_min_k4(int j, const uint8_t* packed, float* mn_out) {
    float sc, mn;
    if (j < 4) {
        sc = (float)(packed[j] & 63);
        mn = (float)(packed[j + 4] & 63);
    } else {
        sc = (float)((packed[j + 4] & 0xf) | ((packed[j - 4] >> 6) << 4));
        mn = (float)((packed[j + 4] >> 4) | ((packed[j] >> 6) << 4));
    }
    *mn_out = mn;
    return sc;
}

__device__ __constant__ int8_t IQ4_NL_VALUES[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ float iq4_nl_at(const uint8_t* block, unsigned lane) {
    const float d = half_bits_to_f32((uint16_t)block[0] | ((uint16_t)block[1] << 8));
    const unsigned q = block[2 + (lane & 15u)];
    return d * (float)IQ4_NL_VALUES[lane < 16u ? q & 15u : q >> 4u];
}
