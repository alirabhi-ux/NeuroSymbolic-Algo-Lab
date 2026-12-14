#ifndef NEURO_MOBILE_NEON_H
#define NEURO_MOBILE_NEON_H

#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
    #include <arm_neon.h>
    #define NEURO_HAS_NEON 1
#else
    #define NEURO_HAS_NEON 0
#endif

#if defined(_WIN32)
    #define NEURO_API __declspec(dllexport)
#else
    #define NEURO_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// نواة الضرب النقطي المسرّعة بتعليمات ARM64 NEON (4x unrolled = 16 floats/cycle)
static inline float neuro_mobile_dot_f32(const float* __restrict a,
                                         const float* __restrict b,
                                         int dim) {
#if NEURO_HAS_NEON
    float32x4_t sum0 = vdupq_n_f32(0.0f);
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    float32x4_t sum2 = vdupq_n_f32(0.0f);
    float32x4_t sum3 = vdupq_n_f32(0.0f);

    int i = 0;
    int vec_limit = (dim / 16) * 16;
    for (; i < vec_limit; i += 16) {
        sum0 = vfmaq_f32(sum0, vld1q_f32(a + i),      vld1q_f32(b + i));
        sum1 = vfmaq_f32(sum1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        sum2 = vfmaq_f32(sum2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        sum3 = vfmaq_f32(sum3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }

    float32x4_t total_vec = vaddq_f32(vaddq_f32(sum0, sum1), vaddq_f32(sum2, sum3));
    float total = vaddvq_f32(total_vec);

    for (; i < dim; ++i) {
        total += a[i] * b[i];
    }
    return total;
#else
    // مسار الاختبار التوافقي على معالجات x86-64 أثناء التطوير
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    int vec_limit = (dim / 16) * 16;
    for (; i < vec_limit; i += 16) {
        s0 += a[i]*b[i] + a[i+1]*b[i+1] + a[i+2]*b[i+2] + a[i+3]*b[i+3];
        s1 += a[i+4]*b[i+4] + a[i+5]*b[i+5] + a[i+6]*b[i+6] + a[i+7]*b[i+7];
        s2 += a[i+8]*b[i+8] + a[i+9]*b[i+9] + a[i+10]*b[i+10] + a[i+11]*b[i+11];
        s3 += a[i+12]*b[i+12] + a[i+13]*b[i+13] + a[i+14]*b[i+14] + a[i+15]*b[i+15];
    }
    float total = (s0 + s1) + (s2 + s3);
    for (; i < dim; ++i) {
        total += a[i] * b[i];
    }
    return total;
#endif
}

typedef struct {
    int dim;
    int capacity;
    int count;
    float* vectors;      // المتجهات المطبّعة (Normalized embeddings)
    int32_t* chunk_ids;  // معرف الفقرة في الكتاب
    int32_t* book_ids;   // معرف الكتاب أو المحاضرة
    int32_t* page_nums;  // رقم الصفحة للاستشهاد الدقيق
} NeuroStudyIndex;

NEURO_API NeuroStudyIndex* ns_create_index(int dim, int capacity);
NEURO_API int ns_add_chunk(NeuroStudyIndex* idx, int32_t book_id, int32_t page_num, int32_t chunk_id, const float* embedding);
NEURO_API int ns_search_topk(const NeuroStudyIndex* idx, const float* query, int k,
                           int32_t* out_book_ids, int32_t* out_page_nums,
                           int32_t* out_chunk_ids, float* out_scores);
NEURO_API void ns_free_index(NeuroStudyIndex* idx);
NEURO_API int ns_is_neon_active(void);

#ifdef __cplusplus
}
#endif

#endif // NEURO_MOBILE_NEON_H
