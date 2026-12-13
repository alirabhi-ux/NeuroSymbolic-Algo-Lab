"""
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
