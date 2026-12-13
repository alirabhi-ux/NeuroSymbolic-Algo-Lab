import ctypes
import json
import os
import random
import subprocess
import time


def generate_avx2_header(json_path="discovered_algorithms.json", header_path="neuro_sort_avx2.h"):
    """قراءة شبكة الـ 8 عناصر المثبتة عبر Z3 وتوليد كود AVX2 256-bit SIMD C آلياً"""
    with open(json_path, "r", encoding="utf-8") as f:
        discoveries = json.load(f)

    net_8 = next(item for item in discoveries if item["n_wires"] == 8)
    layers = net_8["parallel_layers"]

    lines = [
        "/* neuro_sort_avx2.h - Auto-Generated 256-bit AVX2 SIMD Sorting Engine (Z3 Proven) */",
        "#ifndef NEURO_SORT_AVX2_H",
        "#define NEURO_SORT_AVX2_H",
        "",
        "#include <immintrin.h>",
        "",
        "/* قلب مصفوفة 8x8 داخل سجلات المعالج YMM في خطوتين بدون ذاكرة وسيطة */",
        "static inline void transpose8x8_epi32(__m256i *r0, __m256i *r1, __m256i *r2, __m256i *r3,",
        "                                      __m256i *r4, __m256i *r5, __m256i *r6, __m256i *r7) {",
        "    __m256i t0 = _mm256_unpacklo_epi32(*r0, *r1);",
        "    __m256i t1 = _mm256_unpackhi_epi32(*r0, *r1);",
        "    __m256i t2 = _mm256_unpacklo_epi32(*r2, *r3);",
        "    __m256i t3 = _mm256_unpackhi_epi32(*r2, *r3);",
        "    __m256i t4 = _mm256_unpacklo_epi32(*r4, *r5);",
        "    __m256i t5 = _mm256_unpackhi_epi32(*r4, *r5);",
        "    __m256i t6 = _mm256_unpacklo_epi32(*r6, *r7);",
        "    __m256i t7 = _mm256_unpackhi_epi32(*r6, *r7);",
        "",
        "    __m256i tt0 = _mm256_unpacklo_epi64(t0, t2);",
        "    __m256i tt1 = _mm256_unpackhi_epi64(t0, t2);",
        "    __m256i tt2 = _mm256_unpacklo_epi64(t1, t3);",
        "    __m256i tt3 = _mm256_unpackhi_epi64(t1, t3);",
        "    __m256i tt4 = _mm256_unpacklo_epi64(t4, t6);",
        "    __m256i tt5 = _mm256_unpackhi_epi64(t4, t6);",
        "    __m256i tt6 = _mm256_unpacklo_epi64(t5, t7);",
        "    __m256i tt7 = _mm256_unpackhi_epi64(t5, t7);",
        "",
        "    *r0 = _mm256_permute2x128_si256(tt0, tt4, 0x20);",
        "    *r1 = _mm256_permute2x128_si256(tt1, tt5, 0x20);",
        "    *r2 = _mm256_permute2x128_si256(tt2, tt6, 0x20);",
        "    *r3 = _mm256_permute2x128_si256(tt3, tt7, 0x20);",
        "    *r4 = _mm256_permute2x128_si256(tt0, tt4, 0x31);",
        "    *r5 = _mm256_permute2x128_si256(tt1, tt5, 0x31);",
        "    *r6 = _mm256_permute2x128_si256(tt2, tt6, 0x31);",
        "    *r7 = _mm256_permute2x128_si256(tt3, tt7, 0x31);",
        "}",
        "",
        "#define AVX2_CAS(a, b) do { \\",
        "    __m256i _lo = _mm256_min_epi32((a), (b)); \\",
        "    __m256i _hi = _mm256_max_epi32((a), (b)); \\",
        "    (a) = _lo; (b) = _hi; \\",
        "} while (0)",
        "",
        "/* فرز 8 مصفوفات (كل منها 8 عناصر) في وقت واحد داخل سجلات المعالج */",
        "static inline void neuro_sort_8x8_avx2(int *data) {",
        "    __m256i v0 = _mm256_loadu_si256((const __m256i *)(data +  0));",
        "    __m256i v1 = _mm256_loadu_si256((const __m256i *)(data +  8));",
        "    __m256i v2 = _mm256_loadu_si256((const __m256i *)(data + 16));",
        "    __m256i v3 = _mm256_loadu_si256((const __m256i *)(data + 24));",
        "    __m256i v4 = _mm256_loadu_si256((const __m256i *)(data + 32));",
        "    __m256i v5 = _mm256_loadu_si256((const __m256i *)(data + 40));",
        "    __m256i v6 = _mm256_loadu_si256((const __m256i *)(data + 48));",
        "    __m256i v7 = _mm256_loadu_si256((const __m256i *)(data + 56));",
        "",
        "    transpose8x8_epi32(&v0, &v1, &v2, &v3, &v4, &v5, &v6, &v7);",
        ""
    ]

    for stage_idx, stage_gates in enumerate(layers, start=1):
        gates_str = " ".join(f"AVX2_CAS(v{i}, v{j});" for i, j in stage_gates)
        lines.append(f"    /* Parallel Cycle {stage_idx} */ {gates_str}")

    lines.extend([
        "",
        "    transpose8x8_epi32(&v0, &v1, &v2, &v3, &v4, &v5, &v6, &v7);",
        "",
        "    _mm256_storeu_si256((__m256i *)(data +  0), v0);",
        "    _mm256_storeu_si256((__m256i *)(data +  8), v1);",
        "    _mm256_storeu_si256((__m256i *)(data + 16), v2);",
        "    _mm256_storeu_si256((__m256i *)(data + 24), v3);",
        "    _mm256_storeu_si256((__m256i *)(data + 32), v4);",
        "    _mm256_storeu_si256((__m256i *)(data + 40), v5);",
        "    _mm256_storeu_si256((__m256i *)(data + 48), v6);",
        "    _mm256_storeu_si256((__m256i *)(data + 56), v7);",
        "}",
        "",
        "#endif /* NEURO_SORT_AVX2_H */"
    ])

    with open(header_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return header_path


C_AVX2_HARNESS = r"""
#include <stdlib.h>
#include "neuro_sort_avx2.h"

__attribute__((noinline)) __declspec(dllexport) void exported_avx2_sort_block(int *block) {
    neuro_sort_8x8_avx2(block);
}

__declspec(dllexport) void benchmark_avx2_80m(int *data, int total_arrays) {
    for (int i = 0; i < total_arrays; i += 8) {
        neuro_sort_8x8_avx2(data + i * 8);
    }
}

static inline int cmp_int(const void *a, const void *b) {
    int ia = *(const int *)a;
    int ib = *(const int *)b;
    return (ia > ib) - (ia < ib);
}

__declspec(dllexport) void benchmark_qsort_80m(int *data, int total_arrays) {
    for (int i = 0; i < total_arrays; i++) {
        qsort(data + i * 8, 8, sizeof(int), cmp_int);
    }
}
"""


def compile_and_benchmark_avx2():
    print("=" * 78)
    print("🚀 بناء المترجم الشعاعي (AVX2 256-bit SIMD Vectorizer v4.0)...")
    print("=" * 78)

    header = generate_avx2_header()
    print(f"📚 تم توليد مكتبة المعالجة المتوازية العتادية: {header}")

    wrapper_c = "_avx2_wrapper.c"
    asm_file = "_avx2_sort.s"
    dll_path = os.path.abspath("neuro_sort_avx2.dll")

    with open(wrapper_c, "w", encoding="utf-8") as f:
        f.write(C_AVX2_HARNESS)

    subprocess.run(["gcc", "-O3", "-mavx2", "-shared", "-o", dll_path, wrapper_c], check=True)
    subprocess.run(["gcc", "-O3", "-mavx2", "-S", "-masm=intel", wrapper_c, "-o", asm_file], check=True)

    # استخراج تعليمات SIMD الفعلية التي نفذها المعالج
    simd_ops = []
    in_func = False
    with open(asm_file, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if "exported_avx2_sort_block" in s and s.endswith(":"):
                in_func = True
                continue
            if in_func:
                if s.startswith("."):
                    continue
                simd_ops.append(s)
                if s == "ret":
                    break

    os.remove(wrapper_c)
    os.remove(asm_file)

    vpmin_count = sum(1 for op in simd_ops if "vpminsd" in op)
    vpmax_count = sum(1 for op in simd_ops if "vpmaxsd" in op)
    print(f"\n🔍 تحليل لغة التجميع (x86-64 AVX2 Assembly):")
    print(f"   • إجمالي التعليمات لفرز 8 مصفوفات دفعة واحدة: {len(simd_ops)} تعليمة")
    print(f"   • تعليمات المقارنة الشعاعية (vpminsd / vpmaxsd): {vpmin_count} + {vpmax_count} تعليمة")
    print("   • مقتطف من تعليمات سجل YMM المولّدة:")
    for inst in [op for op in simd_ops if "vpminsd" in op or "vpmaxsd" in op][:6]:
        print(f"       {inst}")

    lib = ctypes.CDLL(dll_path)
    lib.benchmark_avx2_80m.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.benchmark_qsort_80m.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]

    total_arrays = 16_000_000  # 16 مليون مصفوفة (128 مليون رقم صحيح)
    print(f"\n🏁 سباق السرعة الفعلي على {total_arrays:,} مصفوفة (8 عناصر لكل مصفوفة):")

    raw = [random.randint(-100000, 100000) for _ in range(total_arrays * 8)]
    arr_avx2 = (ctypes.c_int * len(raw))(*raw)
    arr_qsort = (ctypes.c_int * len(raw))(*raw)

    t0 = time.perf_counter()
    lib.benchmark_avx2_80m(arr_avx2, total_arrays)
    t_avx2 = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    lib.benchmark_qsort_80m(arr_qsort, total_arrays)
    t_qsort = (time.perf_counter() - t0) * 1000

    assert list(arr_avx2[:160]) == list(arr_qsort[:160]), "خطأ في التطابق!"

    speedup = t_qsort / t_avx2
    ns_per_sort = (t_avx2 * 1_000_000) / total_arrays
    throughput = (total_arrays / (t_avx2 / 1000)) / 1_000_000

    print("-" * 78)
    print(f"• C Standard qsort : {t_qsort:7.2f} ms")
    print(f"• AVX2 SIMD Engine : {t_avx2:7.2f} ms ({ns_per_sort:.2f} ns/sort | {throughput:.1f} مليون مصفوفة/ثانية)")
    print(f"🏆 التفوق العتادي  : {speedup:.2f}x أسرع من مكتبة C القياسية!")
    print("-" * 78)


if __name__ == "__main__":
    compile_and_benchmark_avx2()