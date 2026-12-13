# NeuroSymbolic-Algo-Lab

Autonomous Neuro-Symbolic Algorithm Discovery & Formal Verification Engine powered by **Bitwise 0-1 Synthesis**, **Multi-Objective Parallel Depth Optimization**, **Z3 Theorem Prover**, and **LLM-guided Search**.

## Verified Pareto-Optimal Discoveries & Hardware Benchmarks
Compiled with `GCC 16.2 (-O3 -march=native)` and benchmarked across **10,000,000 random arrays** per size on AMD Ryzen 5 PRO 5655G:

| Elements ($) | Min Gates (CAS) | Parallel Depth | Latency / Sort | C `qsort` (10M) | Proven Algo (10M) | Speedup | Verification |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **4 Wires** | 5 | **3 cycles** | **13.40 ns** | 453.70 ms | **133.97 ms** | **3.39x faster** | 100% (Z3) |
| **5 Wires** | 9 | **5 cycles** | **18.64 ns** | 628.53 ms | **186.40 ms** | **3.37x faster** | 100% (Z3) |
| **6 Wires** | 12 | **5 cycles** | **25.43 ns** | 815.98 ms | **254.30 ms** | **3.21x faster** | 100% (Z3) |
| **7 Wires** | 16 | **6 cycles** | **33.31 ns** | 1045.73 ms | **333.07 ms** | **3.14x faster** | 100% (Z3) |

## Architecture
- `main.py`: Multi-objective evolutionary-symbolic discovery loop, Z3 formal verifier, ASCII circuit visualizer, and parallel C header compiler.
- `neural_proposer.py`: Interface for LLM hypothesis generation via GitHub Models.
- `hardware_benchmark.py`: Native x86-64 compiler & nanosecond-level benchmark harness.
- `discovered_algorithms.json`: Formal proof & parallel stage registry.
- `neuro_sort.h`: Production-ready single-header C/C++ branchless sorting library.
