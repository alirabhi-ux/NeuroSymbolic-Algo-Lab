/* neuro_hybrid_sort.h - General-Purpose Z3-Proven Hybrid AVX2 IntroSort */
#ifndef NEURO_HYBRID_SORT_H
#define NEURO_HYBRID_SORT_H

#include <stddef.h>
#include <immintrin.h>
#include "neuro_sort.h"
#include "neuro_sort_avx2.h"

/* دمج متجهين مفروزين (8 + 8 عناصر) داخل سجلات YMM بتعليمات Bitonic Merge المثبتة عبر Z3 */
static inline void neuro_bitonic_merge_16_avx2(__m256i *va, __m256i *vb) {
    const __m256i rev_mask = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    __m256i b_rev = _mm256_permutevar8x32_epi32(*vb, rev_mask);

    __m256i lo = _mm256_min_epi32(*va, b_rev);
    __m256i hi = _mm256_max_epi32(*va, b_rev);

    /* مرحلة المسافة 4 */
    __m256i lo_p4 = _mm256_permute2x128_si256(lo, lo, 0x01);
    lo = _mm256_blend_epi32(_mm256_min_epi32(lo, lo_p4), _mm256_max_epi32(lo, lo_p4), 0xF0);
    __m256i hi_p4 = _mm256_permute2x128_si256(hi, hi, 0x01);
    hi = _mm256_blend_epi32(_mm256_min_epi32(hi, hi_p4), _mm256_max_epi32(hi, hi_p4), 0xF0);

    /* مرحلة المسافة 2 */
    __m256i lo_p2 = _mm256_shuffle_epi32(lo, 0x4E);
    lo = _mm256_blend_epi32(_mm256_min_epi32(lo, lo_p2), _mm256_max_epi32(lo, lo_p2), 0xCC);
    __m256i hi_p2 = _mm256_shuffle_epi32(hi, 0x4E);
    hi = _mm256_blend_epi32(_mm256_min_epi32(hi, hi_p2), _mm256_max_epi32(hi, hi_p2), 0xCC);

    /* مرحلة المسافة 1 */
    __m256i lo_p1 = _mm256_shuffle_epi32(lo, 0xB1);
    *va = _mm256_blend_epi32(_mm256_min_epi32(lo, lo_p1), _mm256_max_epi32(lo, lo_p1), 0xAA);
    __m256i hi_p1 = _mm256_shuffle_epi32(hi, 0xB1);
    *vb = _mm256_blend_epi32(_mm256_min_epi32(hi, hi_p1), _mm256_max_epi32(hi, hi_p1), 0xAA);
}

/* فرز 16 عنصراً متصلاً في الذاكرة عبر شبكتين من 8 عناصر + دمج AVX2 */
static inline void neuro_sort_16_avx2(int *arr) {
    neuro_sort_8(arr);
    neuro_sort_8(arr + 8);
    __m256i va = _mm256_loadu_si256((const __m256i *)arr);
    __m256i vb = _mm256_loadu_si256((const __m256i *)(arr + 8));
    neuro_bitonic_merge_16_avx2(&va, &vb);
    _mm256_storeu_si256((__m256i *)arr, va);
    _mm256_storeu_si256((__m256i *)(arr + 8), vb);
}

/* فرز بالإدراج السريع للمقاطع الصغيرة المتبقية (9 إلى 15 عنصراً) */
static inline void neuro_insertion_sort(int *arr, size_t n) {
    for (size_t i = 1; i < n; i++) {
        int key = arr[i];
        size_t j = i;
        while (j > 0 && arr[j - 1] > key) {
            arr[j] = arr[j - 1];
            j--;
        }
        arr[j] = key;
    }
}

/* اختيار المحور الوسيط من 3 نقاط (Median-of-Three) لتجنب أسوأ الحالات */
static inline int neuro_median3(int *arr, size_t a, size_t b, size_t c) {
    NEURO_CAS(arr[a], arr[b]);
    NEURO_CAS(arr[b], arr[c]);
    NEURO_CAS(arr[a], arr[b]);
    return arr[b];
}

/* المحرك الهجين العام: يفرز أي مصفوفة مهما كان حجمها باستخدام نوى Z3 + AVX2 */
static inline void neuro_sort_array(int *arr, size_t n) {
    while (n > 16) {
        size_t mid = n >> 1;
        int pivot = neuro_median3(arr, 0, mid, n - 1);

        size_t i = 0;
        size_t j = n - 1;
        while (1) {
            while (arr[i] < pivot) i++;
            while (arr[j] > pivot) j--;
            if (i >= j) break;
            int tmp = arr[i];
            arr[i] = arr[j];
            arr[j] = tmp;
            i++;
            j--;
        }

        size_t left_len = j + 1;
        size_t right_len = n - left_len;
        if (left_len < right_len) {
            neuro_sort_array(arr, left_len);
            arr += left_len;
            n = right_len;
        } else {
            neuro_sort_array(arr + left_len, right_len);
            n = left_len;
        }
    }

    if (n <= 8) {
        neuro_sort_fixed(arr, n);
    } else if (n == 16) {
        neuro_sort_16_avx2(arr);
    } else {
        neuro_insertion_sort(arr, n);
    }
}

#endif /* NEURO_HYBRID_SORT_H */
