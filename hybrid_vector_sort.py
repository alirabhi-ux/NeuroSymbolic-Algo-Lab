import ctypes
import os
import random
import subprocess
import time
from z3 import And, If, Int, Or, Solver, unsat


def prove_bitonic_merge_16_z3():
    """
    برهنة رياضية عبر Z3 بأن شبكة الدمج الشعاعية (AVX2 Bitonic Merge)
    تدمج أي مصفوفتين مفروزتين (8 + 8 عناصر) في مصفوفة واحدة مفروزة من 16 عنصراً بنسبة 100%.
    """
    a = [Int(f"a{i}") for i in range(8)]
    b = [Int(f"b{i}") for i in range(8)]

    # فرضية المدخلات: المصفوفتان a و b مفروزتان تصاعدياً مسبقاً
    preconditions = And(
        [a[i] <= a[i + 1] for i in range(7)] +
        [b[i] <= b[i + 1] for i in range(7)]
    )

    # محاكاة تعليمات AVX2 داخل Z3:
    # 1. عكس b ومقارنة المسافة 8
    b_rev = list(reversed(b))
    lo = [If(a[i] < b_rev[i], a[i], b_rev[i]) for i in range(8)]
    hi = [If(a[i] > b_rev[i], a[i], b_rev[i]) for i in range(8)]

    def bitonic_sort_8_symbolic(v):
        # مسافة 4
        v4 = list(v)
        for i in range(4):
            x, y = v4[i], v4[i + 4]
            v4[i] = If(x < y, x, y)
            v4[i + 4] = If(x > y, x, y)
        # مسافة 2
        v2 = list(v4)
        for base in (0, 4):
            for i in range(2):
                x, y = v2[base + i], v2[base + i + 2]
                v2[base + i] = If(x < y, x, y)
                v2[base + i + 2] = If(x > y, x, y)
        # مسافة 1
        v1 = list(v2)
        for i in range(0, 8, 2):
            x, y = v1[i], v1[i + 1]
            v1[i] = If(x < y, x, y)
            v1[i + 1] = If(x > y, x, y)
        return v1

    merged = bitonic_sort_8_symbolic(lo) + bitonic_sort_8_symbolic(hi)

    solver = Solver()
    solver.add(preconditions)
    solver.add(Or([merged[k] > merged[k + 1] for k in range(15)]))
    return solver.check() == unsat


HYBRID_HEADER_CODE = r"""/* neuro_hybrid_sort.h - General-Purpose Z3-Proven Hybrid AVX2 IntroSort */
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
"""

C_HYBRID_BENCH = r"""
#include <stdlib.h>
#include "neuro_hybrid_sort.h"

__declspec(dllexport) void run_neuro_hybrid_sort(int *arr, size_t n) {
    neuro_sort_array(arr, n);
}

static inline int cmp_int(const void *a, const void *b) {
    int ia = *(const int *)a;
    int ib = *(const int *)b;
    return (ia > ib) - (ia < ib);
}

__declspec(dllexport) void run_c_qsort(int *arr, size_t n) {
    qsort(arr, n, sizeof(int), cmp_int);
}
"""


def run_hybrid_pipeline():
    print("=" * 78)
    print("🧬 بناء المحرك الهجين الشامل (Z3 Bitonic Merge + AVX2 Hybrid IntroSort v5.0)")
    print("=" * 78)

    t0 = time.perf_counter()
    is_proven = prove_bitonic_merge_16_z3()
    proof_ms = (time.perf_counter() - t0) * 1000
    assert is_proven, "فشل برهان Z3 لشبكة الدمج!"
    print(f"🔒 برهان Z3 لشبكة الدمج الشعاعية (16 عنصراً): مثبت رياضياً بنسبة 100% ({proof_ms:.1f} ms)")

    with open("neuro_hybrid_sort.h", "w", encoding="utf-8") as f:
        f.write(HYBRID_HEADER_CODE)
    print("📚 تم توليد المكتبة الشاملة: neuro_hybrid_sort.h")

    wrapper_c = "_hybrid_bench.c"
    dll_path = os.path.abspath("neuro_hybrid_sort.dll")
    with open(wrapper_c, "w", encoding="utf-8") as f:
        f.write(C_HYBRID_BENCH)

    subprocess.run(["gcc", "-O3", "-mavx2", "-shared", "-o", dll_path, wrapper_c], check=True)
    os.remove(wrapper_c)

    lib = ctypes.CDLL(dll_path)
    lib.run_neuro_hybrid_sort.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_size_t]
    lib.run_c_qsort.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_size_t]

    print("\n🏁 سباق فرز المصفوفات المتصلة الضخمة (Continuous Huge Arrays):\n")
    for n in [100_000, 1_000_000, 10_000_000]:
        raw = [random.randint(-1_000_000_000, 1_000_000_000) for _ in range(n)]
        arr_hybrid = (ctypes.c_int * n)(*raw)
        arr_qsort = (ctypes.c_int * n)(*raw)

        t0 = time.perf_counter()
        lib.run_neuro_hybrid_sort(arr_hybrid, n)
        t_hybrid = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        lib.run_c_qsort(arr_qsort, n)
        t_qsort = (time.perf_counter() - t0) * 1000

        assert list(arr_hybrid) == list(arr_qsort), f"خطأ في فرز {n} عنصر!"
        speedup = t_qsort / t_hybrid
        print(
            f"• فرز {n:10,d} عنصر متصل | محركك الهجين: {t_hybrid:7.2f} ms "
            f"| C qsort: {t_qsort:8.2f} ms | التفوق: {speedup:5.2f}x أسرع"
        )

    print("\n✅ تم التحقق: فرز 10,000,000 عنصر متصل بدقة 100% ومطابقة تامة.")


if __name__ == "__main__":
    run_hybrid_pipeline()