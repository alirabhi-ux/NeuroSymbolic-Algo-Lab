/* neuro_sort_avx2.h - Auto-Generated 256-bit AVX2 SIMD Sorting Engine (Z3 Proven) */
#ifndef NEURO_SORT_AVX2_H
#define NEURO_SORT_AVX2_H

#include <immintrin.h>

/* قلب مصفوفة 8x8 داخل سجلات المعالج YMM في خطوتين بدون ذاكرة وسيطة */
static inline void transpose8x8_epi32(__m256i *r0, __m256i *r1, __m256i *r2, __m256i *r3,
                                      __m256i *r4, __m256i *r5, __m256i *r6, __m256i *r7) {
    __m256i t0 = _mm256_unpacklo_epi32(*r0, *r1);
    __m256i t1 = _mm256_unpackhi_epi32(*r0, *r1);
    __m256i t2 = _mm256_unpacklo_epi32(*r2, *r3);
    __m256i t3 = _mm256_unpackhi_epi32(*r2, *r3);
    __m256i t4 = _mm256_unpacklo_epi32(*r4, *r5);
    __m256i t5 = _mm256_unpackhi_epi32(*r4, *r5);
    __m256i t6 = _mm256_unpacklo_epi32(*r6, *r7);
    __m256i t7 = _mm256_unpackhi_epi32(*r6, *r7);

    __m256i tt0 = _mm256_unpacklo_epi64(t0, t2);
    __m256i tt1 = _mm256_unpackhi_epi64(t0, t2);
    __m256i tt2 = _mm256_unpacklo_epi64(t1, t3);
    __m256i tt3 = _mm256_unpackhi_epi64(t1, t3);
    __m256i tt4 = _mm256_unpacklo_epi64(t4, t6);
    __m256i tt5 = _mm256_unpackhi_epi64(t4, t6);
    __m256i tt6 = _mm256_unpacklo_epi64(t5, t7);
    __m256i tt7 = _mm256_unpackhi_epi64(t5, t7);

    *r0 = _mm256_permute2x128_si256(tt0, tt4, 0x20);
    *r1 = _mm256_permute2x128_si256(tt1, tt5, 0x20);
    *r2 = _mm256_permute2x128_si256(tt2, tt6, 0x20);
    *r3 = _mm256_permute2x128_si256(tt3, tt7, 0x20);
    *r4 = _mm256_permute2x128_si256(tt0, tt4, 0x31);
    *r5 = _mm256_permute2x128_si256(tt1, tt5, 0x31);
    *r6 = _mm256_permute2x128_si256(tt2, tt6, 0x31);
    *r7 = _mm256_permute2x128_si256(tt3, tt7, 0x31);
}

#define AVX2_CAS(a, b) do { \
    __m256i _lo = _mm256_min_epi32((a), (b)); \
    __m256i _hi = _mm256_max_epi32((a), (b)); \
    (a) = _lo; (b) = _hi; \
} while (0)

/* فرز 8 مصفوفات (كل منها 8 عناصر) في وقت واحد داخل سجلات المعالج */
static inline void neuro_sort_8x8_avx2(int *data) {
    __m256i v0 = _mm256_loadu_si256((const __m256i *)(data +  0));
    __m256i v1 = _mm256_loadu_si256((const __m256i *)(data +  8));
    __m256i v2 = _mm256_loadu_si256((const __m256i *)(data + 16));
    __m256i v3 = _mm256_loadu_si256((const __m256i *)(data + 24));
    __m256i v4 = _mm256_loadu_si256((const __m256i *)(data + 32));
    __m256i v5 = _mm256_loadu_si256((const __m256i *)(data + 40));
    __m256i v6 = _mm256_loadu_si256((const __m256i *)(data + 48));
    __m256i v7 = _mm256_loadu_si256((const __m256i *)(data + 56));

    transpose8x8_epi32(&v0, &v1, &v2, &v3, &v4, &v5, &v6, &v7);

    /* Parallel Cycle 1 */ AVX2_CAS(v0, v1); AVX2_CAS(v2, v3); AVX2_CAS(v4, v5); AVX2_CAS(v6, v7);
    /* Parallel Cycle 2 */ AVX2_CAS(v0, v6); AVX2_CAS(v1, v7); AVX2_CAS(v2, v4); AVX2_CAS(v3, v5);
    /* Parallel Cycle 3 */ AVX2_CAS(v1, v4); AVX2_CAS(v0, v2); AVX2_CAS(v5, v7); AVX2_CAS(v3, v6);
    /* Parallel Cycle 4 */ AVX2_CAS(v4, v5); AVX2_CAS(v1, v2);
    /* Parallel Cycle 5 */ AVX2_CAS(v4, v6); AVX2_CAS(v2, v3);
    /* Parallel Cycle 6 */ AVX2_CAS(v5, v6); AVX2_CAS(v1, v2); AVX2_CAS(v3, v4);

    transpose8x8_epi32(&v0, &v1, &v2, &v3, &v4, &v5, &v6, &v7);

    _mm256_storeu_si256((__m256i *)(data +  0), v0);
    _mm256_storeu_si256((__m256i *)(data +  8), v1);
    _mm256_storeu_si256((__m256i *)(data + 16), v2);
    _mm256_storeu_si256((__m256i *)(data + 24), v3);
    _mm256_storeu_si256((__m256i *)(data + 32), v4);
    _mm256_storeu_si256((__m256i *)(data + 40), v5);
    _mm256_storeu_si256((__m256i *)(data + 48), v6);
    _mm256_storeu_si256((__m256i *)(data + 56), v7);
}

#endif /* NEURO_SORT_AVX2_H */