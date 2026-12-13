# NeuroSymbolic-Algo-Lab (v5.0)

Autonomous Neuro-Symbolic Algorithm Discovery, Formal Verification, and **256-bit AVX2 SIMD Sorting Engine** powered by **Bitwise 0-1 Synthesis**, **Z3 Theorem Prover**, and **LLM-guided Search**.

## General-Purpose Huge Array Benchmarks (`neuro_hybrid_sort.h`)
Combining Z3-proven 8-wire networks + Z3-proven 16-element AVX2 Bitonic Merge on AMD Ryzen 5 PRO 5655G:

| Contiguous Array Size | Hybrid AVX2 Engine | C Standard `qsort` | Speedup | Verification |
| :--- | :---: | :---: | :---: | :--- |
| **100,000 Integers** | **5.96 ms** | 12.27 ms | **2.06x faster** | 100% (Z3) |
| **1,000,000 Integers** | **59.11 ms** | 112.51 ms | **1.90x faster** | 100% (Z3) |
| **10,000,000 Integers** | **662.21 ms** | 1189.80 ms | **1.80x faster** | 100% (Z3) |

## Small-Array Vectorization Breakthrough (AVX2 256-bit SIMD, 16M Arrays)
| Engine | Total Time (16M Arrays) | Latency / Sort | Throughput | Speedup | Verification |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **C Standard `qsort`** | 1930.89 ms | 120.68 ns | 8.3 M sorts/s | 1.00x | Baseline |
| **Scalar Proven C (`neuro_sort.h`)** | 649.42 ms | 40.59 ns | 24.6 M sorts/s | **2.94x faster** | 100% (Z3) |
| **AVX2 SIMD Engine (`neuro_sort_avx2.h`)** | **41.24 ms** | **2.58 ns** | **388.0 M sorts/s** | **46.82x faster** | 100% (Z3) |

## Architecture
- `main.py`: Two-phase evolutionary-symbolic discovery loop, Z3 formal verifier, ASCII circuit visualizer, and single-header C compiler.
- `avx2_simd_compiler.py`: Compiles Z3-proven parallel layers into 256-bit AVX2 vector intrinsics (`neuro_sort_avx2.h`).
- `hybrid_vector_sort.py`: Proves 16-element AVX2 Bitonic Merge via Z3 and generates general-purpose `neuro_hybrid_sort.h`.
- `neural_proposer.py`: Interface for LLM hypothesis generation via GitHub Models.
