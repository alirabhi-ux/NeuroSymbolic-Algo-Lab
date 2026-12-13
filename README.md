# NeuroSymbolic-Algo-Lab (v2.0)

Autonomous Neuro-Symbolic Algorithm Discovery & Formal Verification Engine powered by **Bitwise 0-1 Synthesis**, **Multi-Objective Parallel Depth Optimization**, **Z3 Theorem Prover**, and **LLM-guided Search**.

## Verified Pareto-Optimal Discoveries (100% Proven via Z3)
| Elements ($) | Min Gates (CAS) | Min Parallel Depth | Discovery Time | Status |
| :--- | :---: | :---: | :---: | :--- |
| **4 Wires** | 5 | **3 cycles** | 0.011s | Proven (Z3) |
| **5 Wires** | 9 | **5 cycles** | 0.018s | Proven (Z3) |
| **6 Wires** | 12 | **5 cycles** | 0.050s | Proven (Z3) |
| **7 Wires** | 16 | **6 cycles** | 12.214s | Proven (Z3) |

## Architecture
- main.py: Multi-objective evolutionary-symbolic discovery loop, Z3 formal verifier, ASCII circuit visualizer, and parallel C compiler.
- 
eural_proposer.py: Interface for LLM hypothesis generation via GitHub Models.
- discovered_algorithms.json: Formal proof & parallel stage registry.
- proven_algorithms.c: Parallel-staged branchless C implementation for CPU pipelines.
