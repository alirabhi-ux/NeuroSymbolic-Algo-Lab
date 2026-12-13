/* neuro_parallel_vqsort.h - Multi-Core OpenMP + Z3-Proven AVX2 Int32/Float32 Engine */
#ifndef NEURO_PARALLEL_VQSORT_H
#define NEURO_PARALLEL_VQSORT_H

#include <stddef.h>
#include <stdint.h>
#include <immintrin.h>
#include "neuro_vqsort.h"

#ifdef _OPENMP
#include <omp.h>
#endif

/* نواة المهام المتوازية: توزع المقاطع الكبيرة على أنوية المعالج وتهبط إلى AVX2 داخل الكاش */
static inline void neuro_vqsort_task_int32(int *arr, size_t n) {
    while (n >= 65536) {
        size_t q = n >> 2;
        int p1 = neuro_median3(arr, 0, q, n >> 1);
        int p2 = neuro_median3(arr, (n >> 1) + 1, n - 1 - q, n - 1);
        int pivot = (p1 < p2) ? p2 : p1;

        size_t split = neuro_partition_avx2(arr, n, pivot);
        if (split == 0) {
            size_t eq = 0;
            for (size_t k = 0; k < n; k++) {
                if (arr[k] == pivot) {
                    int tmp = arr[eq];
                    arr[eq] = arr[k];
                    arr[k] = tmp;
                    eq++;
                }
            }
            arr += eq;
            n -= eq;
            continue;
        }

        size_t right_len = n - split;
        if (split < right_len) {
            int *sub_arr = arr;
            size_t sub_len = split;
            #pragma omp task firstprivate(sub_arr, sub_len) if(sub_len >= 65536)
            neuro_vqsort_task_int32(sub_arr, sub_len);
            arr += split;
            n = right_len;
        } else {
            int *sub_arr = arr + split;
            size_t sub_len = right_len;
            #pragma omp task firstprivate(sub_arr, sub_len) if(sub_len >= 65536)
            neuro_vqsort_task_int32(sub_arr, sub_len);
            n = split;
        }
    }
    neuro_vqsort_array(arr, n);
}

/* واجهة الفرز المتوازي للأعداد الصحيحة 32-بت */
static inline void neuro_vqsort_parallel_int32(int *arr, size_t n) {
#ifdef _OPENMP
    if (n >= 65536) {
        #pragma omp parallel
        {
            #pragma omp single nowait
            neuro_vqsort_task_int32(arr, n);
        }
        return;
    }
#endif
    neuro_vqsort_array(arr, n);
}

/* تحويل شعاعي مُبرهَن عبر Z3 لترتيب الأعداد العشرية IEEE-754 Float32 في سجلات YMM */
static inline void neuro_float32_bijection_avx2(float *arr, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(arr + i));
        __m256i sign_mask = _mm256_srai_epi32(v, 31);
        __m256i flip_mask = _mm256_srli_epi32(sign_mask, 1);
        __m256i mapped = _mm256_xor_si256(v, flip_mask);
        _mm256_storeu_si256((__m256i *)(arr + i), mapped);
    }
    for (; i < n; i++) {
        uint32_t u;
        __builtin_memcpy(&u, &arr[i], sizeof(u));
        uint32_t mask = (uint32_t)((int32_t)u >> 31) >> 1;
        u ^= mask;
        __builtin_memcpy(&arr[i], &u, sizeof(u));
    }
}

/* واجهة الفرز المتوازي للأعداد العشرية Float32 */
static inline void neuro_vqsort_parallel_float32(float *arr, size_t n) {
    neuro_float32_bijection_avx2(arr, n);
    neuro_vqsort_parallel_int32((int *)arr, n);
    neuro_float32_bijection_avx2(arr, n);
}

#endif /* NEURO_PARALLEL_VQSORT_H */
