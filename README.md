# NeuroSymbolic-Algo-Lab (v3.1)

Autonomous Neuro-Symbolic Algorithm Discovery & Formal Verification Engine powered by **Bitwise 0-1 Synthesis**, **Two-Phase Parallel Depth Optimization**, **Z3 Theorem Prover**, and **LLM-guided Search**.

## Verified Pareto-Optimal Discoveries & Hardware Benchmarks
Compiled with `GCC 16.2 (-O3 -march=native)` and benchmarked across **10,000,000 random arrays** per size (**50,000,000 arrays total**) on AMD Ryzen 5 PRO 5655G:

| Elements ($) | Min Gates (CAS) | Parallel Depth | Latency / Sort | C `qsort` (10M) | Proven Algo (10M) | Speedup | Verification |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **4 Wires** | 5 | **3 cycles** | **14.42 ns** | 511.66 ms | **144.15 ms** | **3.55x faster** | 100% (Z3) |
| **5 Wires** | 9 | **5 cycles** | **18.17 ns** | 628.68 ms | **181.66 ms** | **3.46x faster** | 100% (Z3) |
| **6 Wires** | 12 | **5 cycles** | **25.55 ns** | 818.97 ms | **255.47 ms** | **3.21x faster** | 100% (Z3) |
| **7 Wires** | 16 | **6 cycles** | **32.83 ns** | 1034.41 ms | **328.35 ms** | **3.15x faster** | 100% (Z3) |
| **8 Wires** | 19 | **6 cycles** | **40.59 ns** | 1191.56 ms | **405.89 ms** | **2.94x faster** | 100% (Z3) |

## Architecture
- `main.py`: Two-phase evolutionary-symbolic discovery loop, Z3 formal verifier, ASCII circuit visualizer, and single-header C compiler.
- `neural_proposer.py`: Interface for LLM hypothesis generation via GitHub Models.
- `hardware_benchmark.py`: Native x86-64 compiler & nanosecond-level benchmark harness.
- `discovered_algorithms.json`: Formal proof & parallel stage registry.
- `neuro_sort.h`: Production-ready single-header C/C++ branchless sorting library.
