# NeuroSymbolic-Algo-Lab (v6.0)

Autonomous Neuro-Symbolic Algorithm Discovery, Formal Verification, and **Branchless 256-bit AVX2 Vectorized QuickSort Engine** powered by **Bitwise 0-1 Synthesis**, **Z3 Theorem Prover**, and **LLM-guided Search**.

## Branchless AVX2 Vectorized QuickSort Benchmarks (`neuro_vqsort.h`)
Powered by a **Z3-verified 256-entry AVX2 permutation table** + Z3-proven 16-element Bitonic Merge + Z3-proven 8-wire sorting networks on AMD Ryzen 5 PRO 5655G:

| Dataset Scenario | Branchless AVX2 VQSort | C Standard `qsort` | Speedup | Verification |
| :--- | :---: | :---: | :---: | :--- |
| **100,000 Random Int32** | **2.28 ms** | 9.00 ms | **3.95x faster** | 100% (Z3) |
| **1,000,000 Random Int32** | **24.46 ms** | 103.95 ms | **4.25x faster** | 100% (Z3) |
| **10,000,000 Random Int32** | **257.92 ms** | 1193.65 ms | **4.63x faster** | 100% (Z3) |
| **1,000,000 High-Duplicate** | **2.88 ms** | 14.49 ms | **5.02x faster** | 100% (Z3) |

## Small-Array Vectorization Breakthrough (AVX2 256-bit SIMD, 16M Arrays)
| Engine | Total Time (16M Arrays) | Latency / Sort | Throughput | Speedup | Verification |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **C Standard `qsort`** | 1930.89 ms | 120.68 ns | 8.3 M sorts/s | 1.00x | Baseline |
| **Scalar Proven C (`neuro_sort.h`)** | 649.42 ms | 40.59 ns | 24.6 M sorts/s | **2.94x faster** | 100% (Z3) |
| **AVX2 SIMD Engine (`neuro_sort_avx2.h`)** | **41.24 ms** | **2.58 ns** | **388.0 M sorts/s** | **46.82x faster** | 100% (Z3) |

## Architecture
- `main.py`: Two-phase evolutionary-symbolic discovery loop, Z3 formal verifier, ASCII circuit visualizer, and single-header C compiler.
- `avx2_simd_compiler.py`: Compiles Z3-proven parallel layers into 256-bit AVX2 vector intrinsics (`neuro_sort_avx2.h`).
- `hybrid_vector_sort.py`: Proves 16-element AVX2 Bitonic Merge via Z3 and generates `neuro_hybrid_sort.h`.
- `avx2_partition_engine.py`: Proves 256-mask AVX2 permutation table via Z3 and generates branchless `neuro_vqsort.h`.
- `neural_proposer.py`: Interface for LLM hypothesis generation via GitHub Models.
