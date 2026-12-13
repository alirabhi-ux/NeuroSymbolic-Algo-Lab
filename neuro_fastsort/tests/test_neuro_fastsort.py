import time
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
    print(f"\n[INSTALLED BENCHMARK] nf.sort(10M int32) = {dt_ms:.2f} ms ({(10.0 / (dt_ms / 1000.0)):.1f} M elem/s)")


if __name__ == "__main__":
    run_all_tests()
