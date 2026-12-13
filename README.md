# NeuroSymbolic-Algo-Lab

Autonomous Neuro-Symbolic Algorithm Discovery & Formal Verification Engine powered by **Bitwise 0-1 Synthesis**, **Z3 Theorem Prover**, and **LLM-guided Search**.

## Verified Discoveries (100% Mathematically Proven via Z3)
- **4-Wire Sorting Network:** 5 Compare-and-Swap gates (Proven in 0.010s)
- **5-Wire Sorting Network:** 9 Compare-and-Swap gates (Proven in 0.013s)
- **6-Wire Sorting Network:** 12 Compare-and-Swap gates (Proven in 0.020s)
- **7-Wire Sorting Network:** 16 Compare-and-Swap gates (Proven in 0.464s)

## Architecture
- main.py: Hybrid evolutionary-symbolic discovery loop, Z3 formal verifier, and C code compiler.
- neural_proposer.py: Interface for LLM hypothesis generation via GitHub Models.
- discovered_algorithms.json: Formal proof registry.
- proven_algorithms.c: Zero-loop branchless C implementation.
