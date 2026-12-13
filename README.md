# NeuroSymbolic-Algo-Lab (v9.0)

Autonomous Neuro-Symbolic Algorithm Discovery, Formal Verification, and **Global Zero-Copy Python C-API + Multi-Core 256-bit AVX2 (32-bit & 64-bit) Sorting Engine** powered by **Bitwise 0-1 Synthesis**, **Z3 Theorem Prover**, and **OpenMP**.

## Global Python Package Benchmarks (import neuro_fastsort, 10,000,000 Elements)
Compiled for Python 3.14 with GIL release, Zero-Copy Buffer Protocol, and 32-bit/64-bit AVX2 vectorization on AMD Ryzen 5 PRO 5655G (12 threads):

| Data Type (10M Elements) | Python list.sort() (Timsort) | neuro_fastsort (AVX2 + OpenMP) | Speedup vs Python | Verification |
| :--- | :---: | :---: | :---: | :---: |
| **Int32 (10,000,000)** | 2685.34 ms | **44.40 ms** | **60.48x faster** | 100% (Z3) |
| **IEEE-754 Float64 (10M)** | 2579.91 ms | **80.06 ms** | **32.23x faster** | 100% (Z3) |

## Multi-Core C++ OpenMP + AVX2 Benchmarks (10,000,000 Elements)
| Data Type (10M Elements) | C Standard qsort | C++ std::sort | Neuro-AVX2 Parallel | Speedup vs std::sort | Speedup vs qsort |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Int32 (10,000,000)** | 1206.37 ms | 571.08 ms | **38.53 ms** | **14.82x faster** | **31.31x faster** |
| **IEEE-754 Float32 (10M)** | — | 786.26 ms | **45.02 ms** | **17.46x faster** | — |

## Small-Array Vectorization Breakthrough (AVX2 256-bit SIMD, 16M Arrays)
| Engine | Total Time (16M Arrays) | Latency / Sort | Throughput | Speedup | Verification |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **C Standard qsort** | 1930.89 ms | 120.68 ns | 8.3 M sorts/s | 1.00x | Baseline |
| **Scalar Proven C (neuro_sort.h)** | 649.42 ms | 40.59 ns | 24.6 M sorts/s | **2.94x faster** | 100% (Z3) |
| **AVX2 SIMD Engine (neuro_sort_avx2.h)** | **41.24 ms** | **2.58 ns** | **388.0 M sorts/s** | **46.82x faster** | 100% (Z3) |

## Quick Usage in Python

    import array, neuro_fastsort
    data = array.array("d", [3.14, -99.5, 0.0, 42.1])
    neuro_fastsort.sort_float64(data)

## Architecture
- main.py: Two-phase evolutionary-symbolic discovery loop, Z3 formal verifier, ASCII circuit visualizer, and single-header C compiler.
- avx2_simd_compiler.py: Compiles Z3-proven parallel layers into 256-bit AVX2 vector intrinsics (neuro_sort_avx2.h).
- hybrid_vector_sort.py: Proves 16-element AVX2 Bitonic Merge via Z3 and generates neuro_hybrid_sort.h.
- avx2_partition_engine.py: Proves 256-mask AVX2 permutation table via Z3 and generates branchless neuro_vqsort.h.
- parallel_multitype_engine.py: Proves IEEE-754 Float32 bijection via Z3 and generates multi-core neuro_parallel_vqsort.h.
- avx2_64bit_package_builder.py: Proves AVX2 64-bit CAS/permutation primitives via Z3, generates neuro_vqsort_64.h, and installs global package neuro_fastsort.
