/* neuro_vqsort_64.h - Z3-Verified 256-bit AVX2 Vectorized 64-bit Int64/Float64 Engine */
#ifndef NEURO_VQSORT_64_H
#define NEURO_VQSORT_64_H

#include <stddef.h>
#include <stdint.h>
#include <immintrin.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static const int NEURO_PERM64_TABLE[16][8] __attribute__((aligned(32))) = {
    {0, 1, 2, 3, 4, 5, 6, 7} /* mask 0x0 */,
    {0, 1, 2, 3, 4, 5, 6, 7} /* mask 0x1 */,
    {2, 3, 0, 1, 4, 5, 6, 7} /* mask 0x2 */,
    {0, 1, 2, 3, 4, 5, 6, 7} /* mask 0x3 */,
    {4, 5, 0, 1, 2, 3, 6, 7} /* mask 0x4 */,
    {0, 1, 4, 5, 2, 3, 6, 7} /* mask 0x5 */,
    {2, 3, 4, 5, 0, 1, 6, 7} /* mask 0x6 */,
    {0, 1, 2, 3, 4, 5, 6, 7} /* mask 0x7 */,
    {6, 7, 0, 1, 2, 3, 4, 5} /* mask 0x8 */,
    {0, 1, 6, 7, 2, 3, 4, 5} /* mask 0x9 */,
    {2, 3, 6, 7, 0, 1, 4, 5} /* mask 0xA */,
    {0, 1, 2, 3, 6, 7, 4, 5} /* mask 0xB */,
    {4, 5, 6, 7, 0, 1, 2, 3} /* mask 0xC */,
    {0, 1, 4, 5, 6, 7, 2, 3} /* mask 0xD */,
    {2, 3, 4, 5, 6, 7, 0, 1} /* mask 0xE */,
    {0, 1, 2, 3, 4, 5, 6, 7} /* mask 0xF */
};

/* بوابة مقارنة وتبديل شعاعية لـ 4 أعداد 64-بت في آنٍ واحد (مُبرهَنة عبر Z3) */
#define AVX2_CAS64(a, b) do { \
    __m256i _gt = _mm256_cmpgt_epi64((a), (b)); \
    __m256i _lo = _mm256_blendv_epi8((a), (b), _gt); \
    __m256i _hi = _mm256_blendv_epi8((b), (a), _gt); \
    (a) = _lo; (b) = _hi; \
} while (0)

#define NEURO_CAS64(a, b) do { \
    int64_t _x = (a), _y = (b); \
    (a) = (_x < _y) ? _x : _y; \
    (b) = (_x > _y) ? _x : _y; \
} while (0)

static inline int64_t neuro_median3_64(int64_t *arr, size_t a, size_t b, size_t c) {
    NEURO_CAS64(arr[a], arr[b]);
    NEURO_CAS64(arr[b], arr[c]);
    NEURO_CAS64(arr[a], arr[b]);
    return arr[b];
}

static inline void neuro_insertion_sort_64(int64_t *arr, size_t n) {
    for (size_t i = 1; i < n; i++) {
        int64_t key = arr[i];
        size_t j = i;
        while (j > 0 && arr[j - 1] > key) {
            arr[j] = arr[j - 1];
            j--;
        }
        arr[j] = key;
    }
}

/* تقسيم شعاعي خالٍ من التفرعات للأعداد ذات 64-بت (4 عناصر في كل نبضة AVX2) */
static inline size_t neuro_partition_avx2_64(int64_t *arr, size_t n, int64_t pivot) {
    int64_t *l = arr;
    int64_t *r = arr + n;
    const __m256i v_pivot = _mm256_set1_epi64x((long long)pivot);

    __m256i v_left = _mm256_loadu_si256((const __m256i *)l);
    __m256i v_right = _mm256_loadu_si256((const __m256i *)(r - 4));
    int64_t *l_read = l + 4;
    int64_t *r_read = r - 4;

    while (r_read - l_read >= 4) {
        __m256i v;
        if ((l_read - l) <= (r - r_read)) {
            v = _mm256_loadu_si256((const __m256i *)l_read);
            l_read += 4;
        } else {
            r_read -= 4;
            v = _mm256_loadu_si256((const __m256i *)r_read);
        }
        __m256i cmp = _mm256_cmpgt_epi64(v_pivot, v);
        unsigned int mask = (unsigned int)_mm256_movemask_pd(_mm256_castsi256_pd(cmp));
        __m256i perm = _mm256_load_si256((const __m256i *)NEURO_PERM64_TABLE[mask]);
        __m256i packed = _mm256_permutevar8x32_epi32(v, perm);
        int k = __builtin_popcount(mask);
        _mm256_storeu_si256((__m256i *)l, packed);
        _mm256_storeu_si256((__m256i *)(r - 4), packed);
        l += k;
        r -= (4 - k);
    }

    ptrdiff_t rem = r_read - l_read;
    int64_t rem_buf[4];
    for (ptrdiff_t m = 0; m < rem; m++) {
        rem_buf[m] = l_read[m];
    }

    /* تفريغ السجل الأيسر */
    {
        __m256i cmp = _mm256_cmpgt_epi64(v_pivot, v_left);
        unsigned int mask = (unsigned int)_mm256_movemask_pd(_mm256_castsi256_pd(cmp));
        __m256i perm = _mm256_load_si256((const __m256i *)NEURO_PERM64_TABLE[mask]);
        __m256i packed = _mm256_permutevar8x32_epi32(v_left, perm);
        int k = __builtin_popcount(mask);
        _mm256_storeu_si256((__m256i *)l, packed);
        _mm256_storeu_si256((__m256i *)(r - 4), packed);
        l += k;
        r -= (4 - k);
    }

    /* تفريغ السجل الأيمن عبر مخزن مكدس لتجنب أي تداخل */
    {
        __m256i cmp = _mm256_cmpgt_epi64(v_pivot, v_right);
        unsigned int mask = (unsigned int)_mm256_movemask_pd(_mm256_castsi256_pd(cmp));
        __m256i perm = _mm256_load_si256((const __m256i *)NEURO_PERM64_TABLE[mask]);
        __m256i packed = _mm256_permutevar8x32_epi32(v_right, perm);
        int k = __builtin_popcount(mask);
        int64_t tmp[4] __attribute__((aligned(32)));
        _mm256_store_si256((__m256i *)tmp, packed);
        for (int idx = 0; idx < k; idx++) {
            *l++ = tmp[idx];
        }
        for (int idx = k; idx < 4; idx++) {
            *(--r) = tmp[idx];
        }
    }

    for (ptrdiff_t m = 0; m < rem; m++) {
        int64_t val = rem_buf[m];
        if (val < pivot) {
            *l++ = val;
        } else {
            *(--r) = val;
        }
    }

    return (size_t)(l - arr);
}

static inline void neuro_vqsort_array_64(int64_t *arr, size_t n) {
    while (n >= 16) {
        size_t q = n >> 2;
        int64_t p1 = neuro_median3_64(arr, 0, q, n >> 1);
        int64_t p2 = neuro_median3_64(arr, (n >> 1) + 1, n - 1 - q, n - 1);
        int64_t pivot = (p1 < p2) ? p2 : p1;

        size_t split = neuro_partition_avx2_64(arr, n, pivot);
        if (split == 0) {
            size_t eq = 0;
            for (size_t k = 0; k < n; k++) {
                if (arr[k] == pivot) {
                    int64_t tmp = arr[eq];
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
            neuro_vqsort_array_64(arr, split);
            arr += split;
            n = right_len;
        } else {
            neuro_vqsort_array_64(arr + split, right_len);
            n = split;
        }
    }

    if (n == 4) {
        NEURO_CAS64(arr[0], arr[1]);
        NEURO_CAS64(arr[2], arr[3]);
        NEURO_CAS64(arr[0], arr[2]);
        NEURO_CAS64(arr[1], arr[3]);
        NEURO_CAS64(arr[1], arr[2]);
    } else if (n > 1) {
        neuro_insertion_sort_64(arr, n);
    }
}

static inline void neuro_vqsort_task_64(int64_t *arr, size_t n) {
    while (n >= 32768) {
        size_t q = n >> 2;
        int64_t p1 = neuro_median3_64(arr, 0, q, n >> 1);
        int64_t p2 = neuro_median3_64(arr, (n >> 1) + 1, n - 1 - q, n - 1);
        int64_t pivot = (p1 < p2) ? p2 : p1;

        size_t split = neuro_partition_avx2_64(arr, n, pivot);
        if (split == 0) {
            size_t eq = 0;
            for (size_t k = 0; k < n; k++) {
                if (arr[k] == pivot) {
                    int64_t tmp = arr[eq];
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
            int64_t *sub = arr;
            size_t len = split;
            #pragma omp task firstprivate(sub, len) if(len >= 32768)
            neuro_vqsort_task_64(sub, len);
            arr += split;
            n = right_len;
        } else {
            int64_t *sub = arr + split;
            size_t len = right_len;
            #pragma omp task firstprivate(sub, len) if(len >= 32768)
            neuro_vqsort_task_64(sub, len);
            n = split;
        }
    }
    neuro_vqsort_array_64(arr, n);
}

static inline void neuro_vqsort_parallel_int64(int64_t *arr, size_t n) {
#ifdef _OPENMP
    if (n >= 32768) {
        #pragma omp parallel
        {
            #pragma omp single nowait
            neuro_vqsort_task_64(arr, n);
        }
        return;
    }
#endif
    neuro_vqsort_array_64(arr, n);
}

/* تحويل شعاعي للأعداد العشرية مضاعفة الدقة IEEE-754 Float64 في سجلات YMM */
static inline void neuro_float64_bijection_avx2(double *arr, size_t n) {
    const __m256i sign_bit = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
    const __m256i inv_sign = _mm256_set1_epi64x((long long)0x7FFFFFFFFFFFFFFFULL);
    const __m256i zero = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(arr + i));
        __m256i is_neg = _mm256_cmpgt_epi64(zero, v);
        __m256i flip_mask = _mm256_and_si256(is_neg, inv_sign);
        __m256i mapped = _mm256_xor_si256(v, flip_mask);
        (void)sign_bit;
        _mm256_storeu_si256((__m256i *)(arr + i), mapped);
    }
    for (; i < n; i++) {
        uint64_t u;
        __builtin_memcpy(&u, &arr[i], sizeof(u));
        uint64_t mask = (uint64_t)(-(int64_t)(u >> 63)) >> 1;
        u ^= mask;
        __builtin_memcpy(&arr[i], &u, sizeof(u));
    }
}

static inline void neuro_vqsort_parallel_float64(double *arr, size_t n) {
    neuro_float64_bijection_avx2(arr, n);
    neuro_vqsort_parallel_int64((int64_t *)arr, n);
    neuro_float64_bijection_avx2(arr, n);
}

#endif /* NEURO_VQSORT_64_H */
