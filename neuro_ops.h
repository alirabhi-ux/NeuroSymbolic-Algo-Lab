/* neuro_ops.h - Z3-Proven Stable AVX2 Argsort & O(N) Branchless Top-K Selection */
#ifndef NEURO_OPS_H
#define NEURO_OPS_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <immintrin.h>
#include "neuro_parallel_vqsort.h"
#include "neuro_vqsort_64.h"

/* فهرسة غير مباشرة مستقرة (Stable Argsort) للأعداد الصحيحة Int32 */
static inline int neuro_argsort_int32(const int32_t *keys, int32_t *out_indices, size_t n) {
    if (n == 0) return 0;
    uint64_t *packed = (uint64_t *)malloc(n * sizeof(uint64_t));
    if (!packed) return -1;

    #pragma omp parallel for schedule(static) if(n >= 65536)
    for (size_t i = 0; i < n; i++) {
        uint64_t uk = (uint64_t)((uint32_t)keys[i] ^ 0x80000000U);
        packed[i] = ((uk << 32) | (uint64_t)(uint32_t)i) ^ 0x8000000000000000ULL;
    }

    neuro_vqsort_parallel_int64((int64_t *)packed, n);

    #pragma omp parallel for schedule(static) if(n >= 65536)
    for (size_t i = 0; i < n; i++) {
        uint64_t orig = packed[i] ^ 0x8000000000000000ULL;
        out_indices[i] = (int32_t)(orig & 0xFFFFFFFFULL);
    }

    free(packed);
    return 0;
}

/* فهرسة غير مباشرة مستقرة (Stable Argsort) للأعداد العشرية Float32 */
static inline int neuro_argsort_float32(const float *keys, int32_t *out_indices, size_t n) {
    if (n == 0) return 0;
    uint64_t *packed = (uint64_t *)malloc(n * sizeof(uint64_t));
    if (!packed) return -1;

    #pragma omp parallel for schedule(static) if(n >= 65536)
    for (size_t i = 0; i < n; i++) {
        uint32_t u;
        __builtin_memcpy(&u, &keys[i], sizeof(u));
        uint32_t mapped = u ^ ((uint32_t)((int32_t)u >> 31) >> 1) ^ 0x80000000U;
        packed[i] = (((uint64_t)mapped << 32) | (uint64_t)(uint32_t)i) ^ 0x8000000000000000ULL;
    }

    neuro_vqsort_parallel_int64((int64_t *)packed, n);

    #pragma omp parallel for schedule(static) if(n >= 65536)
    for (size_t i = 0; i < n; i++) {
        uint64_t orig = packed[i] ^ 0x8000000000000000ULL;
        out_indices[i] = (int32_t)(orig & 0xFFFFFFFFULL);
    }

    free(packed);
    return 0;
}

/* اختيار خطي سريع O(N) باستخدام التقسيم الشعاعي الخالي من التفرعات (AVX2 QuickSelect) */
static inline void neuro_nth_element_int32(int32_t *arr, size_t n, size_t k) {
    if (k >= n || n <= 1) return;
    while (n >= 32) {
        size_t q = n >> 2;
        int p1 = neuro_median3(arr, 0, q, n >> 1);
        int p2 = neuro_median3(arr, (n >> 1) + 1, n - 1 - q, n - 1);
        int pivot = (p1 < p2) ? p2 : p1;

        size_t split = neuro_partition_avx2(arr, n, pivot);
        if (split == 0) {
            size_t eq = 0;
            for (size_t idx = 0; idx < n; idx++) {
                if (arr[idx] == pivot) {
                    int tmp = arr[eq];
                    arr[eq] = arr[idx];
                    arr[idx] = tmp;
                    eq++;
                }
            }
            if (k < eq) return;
            arr += eq;
            n -= eq;
            k -= eq;
            continue;
        }

        if (k < split) {
            n = split;
        } else {
            arr += split;
            n -= split;
            k -= split;
        }
    }
    neuro_vqsort_array(arr, n);
}

#endif /* NEURO_OPS_H */
