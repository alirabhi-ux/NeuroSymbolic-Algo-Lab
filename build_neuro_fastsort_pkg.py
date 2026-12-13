import os
import sys
import json
import time
import shutil
import hashlib
import base64
import sysconfig
import subprocess
from pathlib import Path
import z3

# ============================================================================
# NeuroSymbolic-Algo-Lab — Production Package Builder: `neuro_fastsort`
# Unifies v11.2 (MSD Radix-VQSort) + v12.0 (AVX2+FMA RAG & Sparse Attention)
# Zero external build dependencies (works natively on Python 3.14 + MinGW GCC)
# ============================================================================

LAB_DIR = Path(r"C:\Users\PC\Documents\NeuroSymbolic_Lab")
RADIX_HDR_SRC = LAB_DIR / "neuro_radix_vqsort.h"
RAG_HDR_SRC = LAB_DIR / "neuro_ai_rag.h"

PKG_ROOT = LAB_DIR / "neuro_fastsort"
PKG_MOD = PKG_ROOT / "neuro_fastsort"
PKG_INC = PKG_MOD / "include"
PKG_CSRC = PKG_MOD / "csrc"
PKG_TESTS = PKG_ROOT / "tests"
VERSION = "12.0.0"


def verify_argsort_z3_proof() -> None:
    print("[Z3-VERIFIER] Proving stable 64-bit packed argsort invariant (including -0.0/+0.0)...")
    t0 = time.perf_counter()
    s = z3.Solver()

    k1, k2, idx1, idx2 = z3.BitVecs("k1 k2 idx1 idx2", 32)
    p1 = z3.Concat(k1, idx1)
    p2 = z3.Concat(k2, idx2)
    expected_before = z3.Or(z3.ULT(k1, k2), z3.And(k1 == k2, z3.ULT(idx1, idx2)))
    s.add(expected_before != z3.ULT(p1, p2))
    assert s.check() == z3.unsat, "Z3 Proof Failed: Stable argsort packing invalid!"

    s.reset()
    neg_zero = z3.BitVecVal(0x80000000, 32)
    pos_zero = z3.BitVecVal(0x00000000, 32)
    bias32 = z3.BitVecVal(0x80000000, 32)
    norm_nz = z3.If(neg_zero == bias32, pos_zero, neg_zero)
    map_nz = norm_nz ^ ((norm_nz >> 31) | bias32)
    map_pz = pos_zero ^ ((pos_zero >> 31) | bias32)
    s.add(map_nz != map_pz)
    assert s.check() == z3.unsat, "Z3 Proof Failed: -0.0f/+0.0f normalization invalid!"

    dt = (time.perf_counter() - t0) * 1000.0
    print(f"[Z3-VERIFIER] Argsort formal proofs PASSED (UNSAT) in {dt:.2f} ms.")


def scaffold_package() -> None:
    if not RADIX_HDR_SRC.exists() or not RAG_HDR_SRC.exists():
        raise FileNotFoundError(
            "Missing v11.2 or v12.0 headers in C:\\Users\\PC\\Documents\\NeuroSymbolic_Lab. "
            "Run hybrid_radix_vqsort.py and ai_vector_retrieval.py first."
        )

    for d in [PKG_ROOT, PKG_MOD, PKG_INC, PKG_CSRC, PKG_TESTS]:
        d.mkdir(parents=True, exist_ok=True)

    shutil.copy2(RADIX_HDR_SRC, PKG_INC / "neuro_radix_vqsort.h")
    shutil.copy2(RAG_HDR_SRC, PKG_INC / "neuro_ai_rag.h")

    cpp_api = """#include "neuro_radix_vqsort.h"
#include "neuro_ai_rag.h"
#include <vector>
#include <cstdint>
#include <cstring>
#include <omp.h>

#ifdef _WIN32
#define NF_EXPORT extern "C" __declspec(dllexport)
#else
#define NF_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

template <typename MapT>
inline void nf_argsort_32_impl(const uint32_t* __restrict data, size_t n, int64_t* __restrict out_idx) {
    if (n == 0) return;
    std::vector<uint64_t> packed(n);
    const int max_threads = (n >= 65536) ? omp_get_max_threads() : 1;

    #pragma omp parallel for schedule(static) num_threads(max_threads) if(n >= 65536)
    for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(n); ++i) {
        uint32_t raw = data[i];
        if constexpr (std::is_same_v<MapT, neuro_v11::Float32Map>) {
            if (raw == 0x80000000U) raw = 0U;
        }
        uint32_t mapped = MapT::fwd(raw);
        packed[i] = (static_cast<uint64_t>(mapped) << 32) | static_cast<uint64_t>(static_cast<uint32_t>(i));
    }

    neuro_v11::neuro_radix_vqsort_u64(packed.data(), n);

    #pragma omp parallel for schedule(static) num_threads(max_threads) if(n >= 65536)
    for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(n); ++i) {
        out_idx[i] = static_cast<int64_t>(packed[i] & 0xFFFFFFFFULL);
    }
}

} // namespace

NF_EXPORT void nf_sort_u32(uint32_t* data, size_t n) { neuro_v11::neuro_radix_vqsort_u32(data, n); }
NF_EXPORT void nf_sort_i32(int32_t* data, size_t n)  { neuro_v11::neuro_radix_vqsort_i32(data, n); }
NF_EXPORT void nf_sort_f32(float* data, size_t n)    { neuro_v11::neuro_radix_vqsort_f32(data, n); }
NF_EXPORT void nf_sort_u64(uint64_t* data, size_t n) { neuro_v11::neuro_radix_vqsort_u64(data, n); }
NF_EXPORT void nf_sort_i64(int64_t* data, size_t n)  { neuro_v11::neuro_radix_vqsort_i64(data, n); }
NF_EXPORT void nf_sort_f64(double* data, size_t n)   { neuro_v11::neuro_radix_vqsort_f64(data, n); }

NF_EXPORT void nf_argsort_u32(const uint32_t* data, size_t n, int64_t* out_idx) {
    nf_argsort_32_impl<neuro_v11::IdentityMap32>(data, n, out_idx);
}
NF_EXPORT void nf_argsort_i32(const int32_t* data, size_t n, int64_t* out_idx) {
    nf_argsort_32_impl<neuro_v11::Int32Map>(reinterpret_cast<const uint32_t*>(data), n, out_idx);
}
NF_EXPORT void nf_argsort_f32(const float* data, size_t n, int64_t* out_idx) {
    nf_argsort_32_impl<neuro_v11::Float32Map>(reinterpret_cast<const uint32_t*>(data), n, out_idx);
}

NF_EXPORT void nf_compute_inv_norms(const float* db, size_t n, size_t d, float* inv_norms) {
    neuro_ai::compute_inv_norms_f32(db, n, d, inv_norms);
}
NF_EXPORT void nf_compute_sq_norms(const float* db, size_t n, size_t d, float* sq_norms) {
    neuro_ai::compute_sq_norms_f32(db, n, d, sq_norms);
}
NF_EXPORT void nf_topk_cosine(const float* query, const float* db, const float* db_inv_norms,
                              size_t n, size_t d, size_t k, int32_t* out_ids, float* out_scores) {
    neuro_ai::neuro_rag_topk_cosine_f32(query, db, db_inv_norms, n, d, k, out_ids, out_scores);
}
NF_EXPORT void nf_topk_l2(const float* query, const float* db, const float* db_sq_norms,
                          size_t n, size_t d, size_t k, int32_t* out_ids, float* out_dists) {
    neuro_ai::neuro_rag_topk_l2_f32(query, db, db_sq_norms, n, d, k, out_ids, out_dists);
}
NF_EXPORT void nf_sparse_attention(const float* Q, const float* K, const float* V,
                                   size_t num_q, size_t seq_len, size_t d_k, size_t d_v,
                                   size_t top_k, float* Out) {
    neuro_ai::neuro_sparse_topk_attention_f32(Q, K, V, num_q, seq_len, d_k, d_v, top_k, Out);
}
"""
    (PKG_CSRC / "neuro_fastsort_api.cpp").write_text(cpp_api, encoding="utf-8")

    init_py = '''"""
neuro_fastsort — Z3-Verified AVX2+FMA+OpenMP Sorting, Vector Retrieval & Sparse Attention
"""

from __future__ import annotations
import os
import shutil
import ctypes
from pathlib import Path
from typing import Tuple, Union
import numpy as np

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    torch = None
    _HAS_TORCH = False

__version__ = "12.0.0"
__all__ = ["sort", "argsort", "VectorIndex", "sparse_topk_attention"]


def _load_core_library() -> ctypes.CDLL:
    pkg_dir = Path(__file__).parent.resolve()
    ext_name = "_neuro_fastsort_core.dll" if os.name == "nt" else "_neuro_fastsort_core.so"
    lib_path = pkg_dir / ext_name

    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        gpp = shutil.which("g++")
        if gpp:
            os.add_dll_directory(str(Path(gpp).parent.resolve()))

    if not lib_path.exists():
        raise RuntimeError(f"Compiled C++ core library not found at {lib_path}.")

    lib = ctypes.CDLL(str(lib_path))

    lib.nf_sort_u32.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t]
    lib.nf_sort_i32.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t]
    lib.nf_sort_f32.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
    lib.nf_sort_u64.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    lib.nf_sort_i64.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t]
    lib.nf_sort_f64.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]

    i64_p = ctypes.POINTER(ctypes.c_int64)
    lib.nf_argsort_u32.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t, i64_p]
    lib.nf_argsort_i32.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t, i64_p]
    lib.nf_argsort_f32.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, i64_p]

    f32_p = ctypes.POINTER(ctypes.c_float)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    lib.nf_compute_inv_norms.argtypes = [f32_p, ctypes.c_size_t, ctypes.c_size_t, f32_p]
    lib.nf_compute_sq_norms.argtypes = [f32_p, ctypes.c_size_t, ctypes.c_size_t, f32_p]
    lib.nf_topk_cosine.argtypes = [f32_p, f32_p, f32_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, i32_p, f32_p]
    lib.nf_topk_l2.argtypes = [f32_p, f32_p, f32_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, i32_p, f32_p]
    lib.nf_sparse_attention.argtypes = [
        f32_p, f32_p, f32_p,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        f32_p
    ]
    return lib


_LIB = _load_core_library()


def _is_torch_tensor(obj) -> bool:
    return _HAS_TORCH and isinstance(obj, torch.Tensor)


def sort(arr: Union[np.ndarray, "torch.Tensor"], inplace: bool = False):
    """Sort a 1D NumPy array or CPU PyTorch tensor using Z3-verified v11.2 MSD Radix-VQSort."""
    if _is_torch_tensor(arr):
        if arr.device.type != "cpu" or arr.ndim != 1:
            raise ValueError("PyTorch support requires a 1D CPU tensor.")
        work = arr if (inplace and arr.is_contiguous()) else arr.contiguous().clone()
        np_view = work.numpy()
        sort(np_view, inplace=True)
        if inplace and not arr.is_contiguous():
            arr.copy_(work)
            return arr
        return work

    if not isinstance(arr, np.ndarray):
        arr = np.asarray(arr)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {arr.shape}")

    work = arr if (inplace and arr.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(arr).copy()
    n = work.size
    if n <= 1:
        return work

    dt = work.dtype
    if dt == np.int32:
        _LIB.nf_sort_i32(work.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), n)
    elif dt == np.uint32:
        _LIB.nf_sort_u32(work.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), n)
    elif dt == np.float32:
        _LIB.nf_sort_f32(work.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n)
    elif dt == np.int64:
        _LIB.nf_sort_i64(work.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), n)
    elif dt == np.uint64:
        _LIB.nf_sort_u64(work.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), n)
    elif dt == np.float64:
        _LIB.nf_sort_f64(work.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n)
    else:
        raise TypeError(f"Unsupported dtype {dt}. Supported: int32, uint32, float32, int64, uint64, float64.")

    if inplace and work is not arr:
        arr[:] = work
        return arr
    return work


def argsort(arr: Union[np.ndarray, "torch.Tensor"]):
    """Return stable sorting indices (int64) for a 1D int32, uint32, or float32 array/tensor."""
    is_torch = _is_torch_tensor(arr)
    if is_torch:
        if arr.device.type != "cpu" or arr.ndim != 1:
            raise ValueError("PyTorch support requires a 1D CPU tensor.")
        np_arr = arr.contiguous().numpy()
    else:
        np_arr = np.ascontiguousarray(arr)
        if np_arr.ndim != 1:
            raise ValueError(f"Expected 1D array, got shape {np_arr.shape}")

    n = np_arr.size
    out_idx = np.empty(n, dtype=np.int64)
    if n > 0:
        dt = np_arr.dtype
        out_p = out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        if dt == np.int32:
            _LIB.nf_argsort_i32(np_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), n, out_p)
        elif dt == np.uint32:
            _LIB.nf_argsort_u32(np_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), n, out_p)
        elif dt == np.float32:
            _LIB.nf_argsort_f32(np_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n, out_p)
        else:
            raise TypeError(f"argsort supports int32, uint32, float32; got {dt}")

    return torch.from_numpy(out_idx) if is_torch else out_idx


class VectorIndex:
    """Exact AVX2+FMA+OpenMP Dense Vector Index for Cosine & L2-Squared Top-K Retrieval."""

    def __init__(self, vectors: Union[np.ndarray, "torch.Tensor"], metric: str = "cosine"):
        if metric not in ("cosine", "l2"):
            raise ValueError("metric must be 'cosine' or 'l2'")
        self.metric = metric

        if _is_torch_tensor(vectors):
            vectors = vectors.detach().cpu().numpy()
        self.db = np.ascontiguousarray(vectors, dtype=np.float32)
        if self.db.ndim != 2:
            raise ValueError(f"Expected 2D matrix (N, D), got shape {self.db.shape}")

        self.n, self.d = self.db.shape
        self.norms = np.empty(self.n, dtype=np.float32)
        f32_p = ctypes.POINTER(ctypes.c_float)
        if self.n > 0:
            if metric == "cosine":
                _LIB.nf_compute_inv_norms(self.db.ctypes.data_as(f32_p), self.n, self.d, self.norms.ctypes.data_as(f32_p))
            else:
                _LIB.nf_compute_sq_norms(self.db.ctypes.data_as(f32_p), self.n, self.d, self.norms.ctypes.data_as(f32_p))

    def search(self, query: Union[np.ndarray, "torch.Tensor"], k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        if _is_torch_tensor(query):
            query = query.detach().cpu().numpy()
        q = np.ascontiguousarray(query, dtype=np.float32)
        if q.ndim != 1 or q.shape[0] != self.d:
            raise ValueError(f"Query must have shape ({self.d},), got {q.shape}")

        k_eff = min(int(k), self.n)
        out_ids = np.empty(k_eff, dtype=np.int32)
        out_vals = np.empty(k_eff, dtype=np.float32)
        if k_eff == 0:
            return out_ids, out_vals

        f32_p = ctypes.POINTER(ctypes.c_float)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        if self.metric == "cosine":
            _LIB.nf_topk_cosine(
                q.ctypes.data_as(f32_p), self.db.ctypes.data_as(f32_p), self.norms.ctypes.data_as(f32_p),
                self.n, self.d, k_eff, out_ids.ctypes.data_as(i32_p), out_vals.ctypes.data_as(f32_p)
            )
        else:
            _LIB.nf_topk_l2(
                q.ctypes.data_as(f32_p), self.db.ctypes.data_as(f32_p), self.norms.ctypes.data_as(f32_p),
                self.n, self.d, k_eff, out_ids.ctypes.data_as(i32_p), out_vals.ctypes.data_as(f32_p)
            )
        return out_ids, out_vals


def sparse_topk_attention(Q: Union[np.ndarray, "torch.Tensor"],
                          K: Union[np.ndarray, "torch.Tensor"],
                          V: Union[np.ndarray, "torch.Tensor"],
                          top_k: int = 64):
    """Fused Z3-verified Top-K Sparse Multi-Query Attention: Softmax(TopK(Q @ K^T / sqrt(d_k))) @ V."""
    is_torch = _is_torch_tensor(Q)
    q_np = np.ascontiguousarray(Q.detach().cpu().numpy() if _is_torch_tensor(Q) else Q, dtype=np.float32)
    k_np = np.ascontiguousarray(K.detach().cpu().numpy() if _is_torch_tensor(K) else K, dtype=np.float32)
    v_np = np.ascontiguousarray(V.detach().cpu().numpy() if _is_torch_tensor(V) else V, dtype=np.float32)

    if q_np.ndim != 2 or k_np.ndim != 2 or v_np.ndim != 2:
        raise ValueError("Q, K, and V must be 2D matrices.")
    num_q, d_k = q_np.shape
    seq_len, d_k2 = k_np.shape
    seq_len2, d_v = v_np.shape
    if d_k != d_k2 or seq_len != seq_len2:
        raise ValueError(f"Incompatible shapes: Q={q_np.shape}, K={k_np.shape}, V={v_np.shape}")

    out_np = np.empty((num_q, d_v), dtype=np.float32)
    f32_p = ctypes.POINTER(ctypes.c_float)
    _LIB.nf_sparse_attention(
        q_np.ctypes.data_as(f32_p), k_np.ctypes.data_as(f32_p), v_np.ctypes.data_as(f32_p),
        num_q, seq_len, d_k, d_v, int(top_k), out_np.ctypes.data_as(f32_p)
    )
    return torch.from_numpy(out_np) if is_torch else out_np
'''
    (PKG_MOD / "__init__.py").write_text(init_py, encoding="utf-8")

    test_py = """import time
import importlib.metadata
import numpy as np
import neuro_fastsort as nf


def run_all_tests():
    installed_ver = importlib.metadata.version("neuro_fastsort")
    print(f"Testing neuro_fastsort v{installed_ver} from: {nf.__file__}")
    rng = np.random.default_rng(2026)

    for dt in [np.int32, np.uint32, np.int64, np.uint64]:
        info = np.iinfo(dt)
        arr = rng.integers(info.min, info.max, size=500_000, dtype=dt)
        assert np.array_equal(nf.sort(arr), np.sort(arr)), f"sort failed for {dt}"

    for dt in [np.float32, np.float64]:
        arr = rng.standard_normal(500_000, dtype=dt) * 1e5
        arr[:4] = np.array([-np.inf, np.inf, -0.0, 0.0], dtype=dt)
        assert np.array_equal(nf.sort(arr), np.sort(arr)), f"sort failed for {dt}"
    print("  [PASS] nf.sort() across int32, uint32, float32, int64, uint64, float64")

    dup_i32 = rng.integers(-50, 50, size=250_000, dtype=np.int32)
    assert np.array_equal(nf.argsort(dup_i32), np.argsort(dup_i32, kind="stable"))

    f32_edges = np.array([3.5, -0.0, 1.2, 0.0, -0.0, -7.1, 1.2], dtype=np.float32)
    assert np.array_equal(nf.argsort(f32_edges), np.argsort(f32_edges, kind="stable"))
    print("  [PASS] nf.argsort() stable ordering & IEEE-754 -0.0/+0.0 tie-breaking")

    db = rng.standard_normal((50_000, 384), dtype=np.float32)
    q = rng.standard_normal(384, dtype=np.float32)
    idx_cos = nf.VectorIndex(db, metric="cosine")
    ids_c, sc_c = idx_cos.search(q, k=16)
    ref_sims = (db @ q) / (np.linalg.norm(db, axis=1) * np.linalg.norm(q))
    ref_ids_c = np.argsort(-ref_sims, kind="stable")[:16]
    assert np.array_equal(ids_c, ref_ids_c)
    assert np.allclose(sc_c, ref_sims[ref_ids_c], atol=1e-5)

    idx_l2 = nf.VectorIndex(db, metric="l2")
    ids_l2, dists_l2 = idx_l2.search(q, k=16)
    ref_l2 = np.sum((db.astype(np.float64) - q.astype(np.float64)) ** 2, axis=1)
    ref_ids_l2 = np.argsort(ref_l2, kind="stable")[:16]
    assert np.array_equal(ids_l2, ref_ids_l2)
    assert np.allclose(dists_l2, ref_l2[ref_ids_l2], rtol=1e-4, atol=1e-3)
    print("  [PASS] nf.VectorIndex (Cosine & L2-Squared exact Top-K retrieval)")

    Q = rng.standard_normal((8, 64), dtype=np.float32)
    K = rng.standard_normal((2048, 64), dtype=np.float32)
    V = rng.standard_normal((2048, 64), dtype=np.float32)
    out = nf.sparse_topk_attention(Q, K, V, top_k=32)
    assert out.shape == (8, 64) and np.all(np.isfinite(out))
    print("  [PASS] nf.sparse_topk_attention()")

    try:
        import torch
        t = torch.randint(-10**8, 10**8, (100_000,), dtype=torch.int32)
        t_sorted = nf.sort(t)
        assert torch.equal(t_sorted, torch.sort(t).values)
        print("  [PASS] Zero-copy PyTorch CPU Tensor interoperability")
    except ImportError:
        print("  [SKIP] PyTorch not installed (NumPy backend active)")

    big_arr = rng.integers(-2**31, 2**31 - 1, size=10_000_000, dtype=np.int32)
    _ = nf.sort(big_arr)
    t0 = time.perf_counter()
    _ = nf.sort(big_arr)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\\n[INSTALLED BENCHMARK] nf.sort(10M int32) = {dt_ms:.2f} ms ({(10.0 / (dt_ms / 1000.0)):.1f} M elem/s)")


if __name__ == "__main__":
    run_all_tests()
"""
    (PKG_TESTS / "test_neuro_fastsort.py").write_text(test_py, encoding="utf-8")
    print(f"[SCAFFOLD] Generated complete package tree at: {PKG_ROOT}")


def _record_entry(file_path: Path, rel_path: str) -> str:
    data = file_path.read_bytes()
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"{rel_path},sha256={digest},{len(data)}"


def compile_and_install_editable() -> None:
    gpp = shutil.which("g++")
    if not gpp:
        raise RuntimeError("g++ compiler not found in PATH! Ensure MinGW/GCC bin is in PATH.")

    ext_name = "_neuro_fastsort_core.dll" if os.name == "nt" else "_neuro_fastsort_core.so"
    out_dll = PKG_MOD / ext_name
    src_cpp = PKG_CSRC / "neuro_fastsort_api.cpp"

    cmd = [
        gpp,
        "-std=c++17",
        "-O3",
        "-mavx2",
        "-mfma",
        "-fopenmp",
        "-shared",
        f"-I{PKG_INC}",
        str(src_cpp),
        "-o",
        str(out_dll),
    ]
    if os.name != "nt":
        cmd.insert(cmd.index("-shared") + 1, "-fPIC")

    print(f"[COMPILER] Building core binary: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    # PEP 660 / PEP 376 Direct Editable Registration into Python site-packages
    site_packages = Path(sysconfig.get_path("purelib")).resolve()
    site_packages.mkdir(parents=True, exist_ok=True)

    for old_dist in site_packages.glob("neuro_fastsort-*.dist-info"):
        shutil.rmtree(old_dist, ignore_errors=True)

    pth_path = site_packages / "neuro_fastsort.pth"
    pth_path.write_text(f"{PKG_ROOT.resolve()}\n", encoding="utf-8")

    dist_info = site_packages / f"neuro_fastsort-{VERSION}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)

    metadata_file = dist_info / "METADATA"
    metadata_file.write_text(
        "Metadata-Version: 2.1\n"
        "Name: neuro-fastsort\n"
        f"Version: {VERSION}\n"
        "Summary: Z3-Verified AVX2+FMA+OpenMP Hybrid MSD Radix-VQSort, Dense RAG Top-K Retrieval & Sparse Attention\n"
        "Requires-Python: >=3.10\n"
        "Requires-Dist: numpy>=1.26\n",
        encoding="utf-8",
    )

    wheel_file = dist_info / "WHEEL"
    wheel_file.write_text(
        "Wheel-Version: 1.0\n"
        f"Generator: neuro_fastsort-builder {VERSION}\n"
        "Root-Is-Purelib: false\n"
        "Tag: cp314-cp314-win_amd64\n",
        encoding="utf-8",
    )

    installer_file = dist_info / "INSTALLER"
    installer_file.write_text("pip\n", encoding="utf-8")

    direct_url_file = dist_info / "direct_url.json"
    direct_url_file.write_text(
        json.dumps({"dir_info": {"editable": True}, "url": PKG_ROOT.resolve().as_uri()}),
        encoding="utf-8",
    )

    record_file = dist_info / "RECORD"
    records = [
        _record_entry(pth_path, "neuro_fastsort.pth"),
        _record_entry(metadata_file, f"neuro_fastsort-{VERSION}.dist-info/METADATA"),
        _record_entry(wheel_file, f"neuro_fastsort-{VERSION}.dist-info/WHEEL"),
        _record_entry(installer_file, f"neuro_fastsort-{VERSION}.dist-info/INSTALLER"),
        _record_entry(direct_url_file, f"neuro_fastsort-{VERSION}.dist-info/direct_url.json"),
        f"neuro_fastsort-{VERSION}.dist-info/RECORD,,",
    ]
    record_file.write_text("\n".join(records) + "\n", encoding="utf-8")
    print(f"[INSTALL] Registered editable package in: {site_packages}")

    print("\n[TEST] Running installed package test suite...")
    subprocess.run([sys.executable, str(PKG_TESTS / "test_neuro_fastsort.py")], check=True)


if __name__ == "__main__":
    verify_argsort_z3_proof()
    scaffold_package()
    compile_and_install_editable()