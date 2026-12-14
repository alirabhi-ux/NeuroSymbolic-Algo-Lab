#ifndef NEURO_MOBILE_QUANTIZED_H
#define NEURO_MOBILE_QUANTIZED_H

#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
    #include <arm_neon.h>
    #define NEURO_Q_HAS_NEON 1
#else
    #define NEURO_Q_HAS_NEON 0
#endif

#if defined(_WIN32)
    #define NEURO_Q_API __declspec(dllexport)
#else
    #define NEURO_Q_API __attribute__((visibility("default"))) __attribute__((used))
#endif

#ifdef __cplusplus
extern "C" {
#endif

static inline int32_t neuro_mobile_dot_i8(const int8_t* __restrict a,
                                          const int8_t* __restrict b,
                                          int dim) {
#if NEURO_Q_HAS_NEON
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int i = 0;
    int vec_limit = (dim / 32) * 32;
    for (; i < vec_limit; i += 32) {
        int8x16_t va0 = vld1q_s8(a + i);
        int8x16_t vb0 = vld1q_s8(b + i);
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(va0),  vget_low_s8(vb0)));
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_high_s8(va0), vget_high_s8(vb0)));

        int8x16_t va1 = vld1q_s8(a + i + 16);
        int8x16_t vb1 = vld1q_s8(b + i + 16);
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_low_s8(va1),  vget_low_s8(vb1)));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_high_s8(va1), vget_high_s8(vb1)));
    }
    int32x4_t sum_vec = vaddq_s32(acc0, acc1);
#if defined(__aarch64__)
    int32_t total = vaddvq_s32(sum_vec);
#else
    int32x2_t sum_low = vadd_s32(vget_low_s32(sum_vec), vget_high_s32(sum_vec));
    int32_t total = vget_lane_s32(vpadd_s32(sum_low, sum_low), 0);
#endif
    for (; i < dim; ++i) total += (int32_t)a[i] * (int32_t)b[i];
    return total;
#else
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int i = 0;
    int vec_limit = (dim / 16) * 16;
    for (; i < vec_limit; i += 16) {
        s0 += (int32_t)a[i]*b[i]   + (int32_t)a[i+1]*b[i+1]   + (int32_t)a[i+2]*b[i+2]   + (int32_t)a[i+3]*b[i+3];
        s1 += (int32_t)a[i+4]*b[i+4] + (int32_t)a[i+5]*b[i+5] + (int32_t)a[i+6]*b[i+6] + (int32_t)a[i+7]*b[i+7];
        s2 += (int32_t)a[i+8]*b[i+8] + (int32_t)a[i+9]*b[i+9] + (int32_t)a[i+10]*b[i+10] + (int32_t)a[i+11]*b[i+11];
        s3 += (int32_t)a[i+12]*b[i+12] + (int32_t)a[i+13]*b[i+13] + (int32_t)a[i+14]*b[i+14] + (int32_t)a[i+15]*b[i+15];
    }
    int32_t total = (s0 + s1) + (s2 + s3);
    for (; i < dim; ++i) total += (int32_t)a[i] * (int32_t)b[i];
    return total;
#endif
}

typedef struct {
    int dim;
    int capacity;
    int count;
    int8_t* q_vectors;
    float* scales;
    int32_t* chunk_ids;
    int32_t* book_ids;
    int32_t* page_nums;
} NeuroQuantizedIndex;

NEURO_Q_API NeuroQuantizedIndex* nsq_create_index(int dim, int capacity);
NEURO_Q_API int nsq_add_chunk_f32(NeuroQuantizedIndex* idx, int32_t book_id, int32_t page_num, int32_t chunk_id, const float* embedding);
NEURO_Q_API int nsq_search_topk_f32(const NeuroQuantizedIndex* idx, const float* query, int k,
                                    int32_t* out_book_ids, int32_t* out_page_nums,
                                    int32_t* out_chunk_ids, float* out_scores);

// ميزات v3.0: الحفظ والتحميل الثنائي الفوري (.nsq) + الانتباه المتناثر للجمل
NEURO_Q_API int nsq_save_index(const NeuroQuantizedIndex* idx, const char* filepath);
NEURO_Q_API NeuroQuantizedIndex* nsq_load_index(const char* filepath);
NEURO_Q_API int nsq_sparse_sentence_attention(const float* query, const float* sentences,
                                              int num_sentences, int dim, int top_k,
                                              int32_t* out_indices, float* out_weights);

NEURO_Q_API size_t nsq_memory_bytes(const NeuroQuantizedIndex* idx);
NEURO_Q_API void nsq_free_index(NeuroQuantizedIndex* idx);

#ifdef __cplusplus
}
#endif

#endif // NEURO_MOBILE_QUANTIZED_H
