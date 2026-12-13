# NeuroSymbolic-Algo-Lab (v4.0)

Autonomous Neuro-Symbolic Algorithm Discovery, Formal Verification, and **256-bit AVX2 SIMD Code Generation Engine** powered by **Bitwise 0-1 Synthesis**, **Z3 Theorem Prover**, and **LLM-guided Search**.

## Hardware Vectorization Breakthrough (AVX2 256-bit SIMD)
Auto-compiled from Z3-proven 8-wire network (19 gates, 6 cycles) into `vpminsd` / `vpmaxsd` YMM register instructions and benchmarked across **16,000,000 arrays (128,000,000 integers)** on AMD Ryzen 5 PRO 5655G:

| Engine | Total Time (16M Arrays) | Latency / Sort | Throughput | Speedup | Verification |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **C Standard `qsort`** | 1930.89 ms | 120.68 ns | 8.3 M sorts/s | 1.00x | Baseline |
| **Scalar Proven C (`neuro_sort.h`)** | 649.42 ms | 40.59 ns | 24.6 M sorts/s | **2.94x faster** | 100% (Z3) |
| **AVX2 SIMD Engine (`neuro_sort_avx2.h`)** | **41.24 ms** | **2.58 ns** | **388.0 M sorts/s** | **46.82x faster** | 100% (Z3) |

## Verified Scalar Pareto-Optimal Discoveries (10M Arrays / Size)
| Elements ($) | Min Gates (CAS) | Parallel Depth | Latency / Sort | C `qsort` (10M) | Proven Algo (10M) | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **4 Wires** | 5 | **3 cycles** | **14.42 ns** | 511.66 ms | **144.15 ms** | **3.55x faster** |
| **5 Wires** | 9 | **5 cycles** | **18.17 ns** | 628.68 ms | **181.66 ms** | **3.46x faster** |
| **6 Wires** | 12 | **5 cycles** | **25.55 ns** | 818.97 ms | **255.47 ms** | **3.21x faster** |
| **7 Wires** | 16 | **6 cycles** | **32.83 ns** | 1034.41 ms | **328.35 ms** | **3.15x faster** |
| **8 Wires** | 19 | **6 cycles** | **40.59 ns** | 1191.56 ms | **405.89 ms** | **2.94x faster** |

## Architecture
- `main.py`: Two-phase evolutionary-symbolic discovery loop, Z3 formal verifier, ASCII circuit visualizer, and single-header C compiler.
- `avx2_simd_compiler.py`: Compiles Z3-proven parallel layers into 256-bit AVX2 vector intrinsics (`neuro_sort_avx2.h`) with x86-64 assembly inspection.
- `neural_proposer.py`: Interface for LLM hypothesis generation via GitHub Models.
- `hardware_benchmark.py`: Native x86-64 compiler & nanosecond-level benchmark harness.
