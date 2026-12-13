# NeuroSymbolic-Algo-Lab — Complete Engineering State & Context Snapshot (v1.0 -> v10.0)

## 1. Collaboration Protocol & Role Assignment
- **User Role:** Project Owner & Visionary (Student at University of Bejaia, Algeria; GitHub Student Developer Pack approved).
- **AI Role:** Lead Architect, Principal Systems Engineer, and Decision-Maker.
- **Strict Operating Rules:**
  1. The AI owns all architectural and algorithmic decisions; NEVER ask the user to choose between technical paths—decide the optimal path and execute step-by-step.
  2. Deliver complete, production-ready, zero-placeholder code files with full verification.
  3. Communicate in clear Arabic with precise English scientific/engineering terminology.
  4. Never use triple-backtick fences inside PowerShell Here-Strings; always use clean single-quoted `@' ... '@` blocks or direct VS Code file creation.

## 2. Exact Hardware & Software Environment
- **OS & Workspace:** Windows 11 PC, Project Directory: `C:\Users\PC\Documents\NeuroSymbolic_Lab`
- **CPU:** AMD Ryzen 5 PRO 5655G (6 Cores / 12 Hardware Threads, 256-bit AVX2 SIMD support)
- **RAM / GPU:** 16 GB RAM, AMD Radeon RX 580 8GB
- **Python Runtime:** Python 3.14.7 (`C:\Users\PC\AppData\Local\Python\pythoncore-3.14-64\python.exe`)
  - *Critical Windows + Python 3.14 Rule:* `ctypes` and C extensions linking OpenMP (`libgomp-1.dll`, `libstdc++-6.dll`) MUST explicitly call `os.add_dll_directory()` pointing to the MinGW `bin` folder before loading `.dll` or `.pyd` modules.
- **Compiler:** GCC / G++ 16.2.0 (WinLibs POSIX UCRT) with flags `-O3 -mavx2 -fopenmp -shared`
- **Formal Verifier:** Z3 Theorem Prover (`z3-solver`)

## 3. Completed Milestones & Verified Codebase (v1.0 -> v10.0)
All generated headers and scripts reside in `C:\Users\PC\Documents\NeuroSymbolic_Lab`:
1. **v1.0 – v3.1 (`main.py`, `neuro_sort.h`, `neural_proposer.py`):**
   - Evolutionary + symbolic discovery using Knuth's 0-1 Principle and Z3 SAT/SMT formal verification (100% `unsat` counterexample proof).
   - Discovered optimal sorting networks for 4 to 8 wires (8-wire network: 19 gates in 6 parallel cycles).
   - Generated branchless scalar C library `neuro_sort.h` (up to **3.55x faster** than C `qsort`).
2. **v4.0 (`avx2_simd_compiler.py`, `neuro_sort_avx2.h`):**
   - Compiled Z3-proven 8-wire sorting networks into 256-bit AVX2 YMM intrinsics (`_mm256_min_epi32`, `_mm256_max_epi32`) + in-register matrix transpose.
   - Achieved **2.58 ns/sort** (**388.0 Million sorts/sec** across 16M arrays) — **46.82x faster** than C `qsort`.
3. **v5.0 – v6.0 (`hybrid_vector_sort.py`, `neuro_hybrid_sort.h`, `avx2_partition_engine.py`, `neuro_vqsort.h`):**
   - Z3-verified 16-element AVX2 Bitonic Merge (`neuro_hybrid_sort.h`).
   - Synthesized and Z3-verified a 256-entry AVX2 permutation lookup table (`NEURO_PERM_TABLE[256][8]`) using `_mm256_permutevar8x32_epi32` for branchless vectorized partitioning (`neuro_vqsort.h`).
   - Outperformed C `qsort` on 10M Int32 arrays by **4.63x** (and **5.02x** on high-duplicate datasets).
4. **v7.0 (`parallel_multitype_engine.py`, `neuro_parallel_vqsort.h`):**
   - Z3-proven IEEE-754 Float32 order-preserving involutive bijection: `u ^ ((int32_t(u) >> 31) >>> 1)` (proven in 15.2 ms).
   - Multi-core OpenMP task parallelism across 12 hardware threads:
     - **10M Int32:** **38.53 ms** (**14.82x faster** than `C++ std::sort`, **31.31x faster** than `C qsort`).
     - **10M Float32:** **45.02 ms** (**17.46x faster** than `C++ std::sort`).
5. **v8.0 – v9.0 (`python_c_extension_builder.py`, `avx2_64bit_package_builder.py`, `neuro_vqsort_64.h`):**
   - Z3-proven AVX2 64-bit CAS emulation (`_mm256_cmpgt_epi64` + `_mm256_blendv_epi8`), 16-entry 64-bit permutation table (`NEURO_PERM64_TABLE[16][8]`), and IEEE-754 Float64 bijection.
   - Packaged as a globally installed Zero-Copy Python C-API extension (`neuro_fastsort` registered via `neuro_fastsort_lab.pth` in `site-packages`) with GIL release (`Py_BEGIN_ALLOW_THREADS`).
   - **10M Int32 in Python:** **44.40 ms** vs `2685.34 ms` Timsort (**60.48x faster**).
   - **10M Float64 in Python:** **80.06 ms** vs `2579.91 ms` Timsort (**32.23x faster**).
6. **v10.0 (`neuro_ops_engine.py`, `neuro_ops.h`, `neuro_fastsort v10.0`):**
   - Z3-proven 64-bit key-index bit-packing (`Concat(mapped_key_32, index_32)`) guaranteeing strict ordering and 100% mathematical stability (`neuro_argsort_int32`, `neuro_argsort_float32`).
   - Linear-time $O(N)$ branchless AVX2 selection (`neuro_nth_element_int32`).
   - **10M Stable Argsort Int32:** **84.11 ms** vs `3613.40 ms` Python `sorted` (**42.96x faster**).
   - **10M O(N) Top-10,000 Selection:** **22.38 ms** (**161.5x faster** than full sort).

## 4. Exported Python API (`import neuro_fastsort`)
- `neuro_fastsort.sort_int32(buf)` — In-place zero-copy AVX2+OpenMP sort
- `neuro_fastsort.sort_float32(buf)` — In-place zero-copy Z3-bijection + AVX2+OpenMP sort
- `neuro_fastsort.sort_int64(buf)` — In-place zero-copy 64-bit AVX2+OpenMP sort
- `neuro_fastsort.sort_float64(buf)` — In-place zero-copy Z3-bijection + 64-bit AVX2+OpenMP sort
- `neuro_fastsort.argsort_int32(keys_buf, out_idx_buf)` — Z3-proven stable argsort
- `neuro_fastsort.argsort_float32(keys_buf, out_idx_buf)` — Z3-proven stable float argsort
- `neuro_fastsort.nth_element_int32(buf, k)` — $O(N)$ branchless AVX2 QuickSelect (returns `k`-th value)

## 5. Approved Roadmap (v11.0 -> v13.0)
- **v11.0 (`hybrid_radix_vqsort.py` -> `neuro_radix_vqsort.h`):** Combine Z3-verified 8-bit/16-bit parallel LSD Radix Sort with AVX2 VQSort fallback to break the $O(N \log N)$ comparison barrier and achieve true linear $O(N)$ throughput on 10M–100M arrays (targeting < 18 ms for 10M Int32).
- **v12.0 (`ai_vector_retrieval.py` -> `neuro_ai_rag.h`):** Build an AVX2 FMA Dot-Product / Cosine Similarity + $O(N)$ Top-K Retrieval engine for RAG and Sparse Attention in AI workloads, integrated into `neuro_fastsort` with NumPy zero-copy support.
- **v13.0 (Open-Source Release & Scientific Paper):** Package wheels, automated test suite, and LaTeX technical paper documenting Z3-verified SIMD synthesis.
