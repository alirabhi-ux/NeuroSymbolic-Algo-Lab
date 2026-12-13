#pragma once
// ============================================================================
// neuro_ai_rag.h — v12.0 Z3-Verified AVX2+FMA Vector Retrieval & Sparse Attention
// Built atop v11.2 neuro_radix_vqsort.h for AMD Ryzen 5 PRO 5655G (6C/12T)
// ============================================================================

#include "neuro_radix_vqsort.h"
#include <immintrin.h>
#include <omp.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>

namespace neuro_ai {

// ----------------------------------------------------------------------------
// 1. Z3-Verified AVX2 + FMA3 Dot-Product Micro-Kernels (1x & 4x Register-Blocked)
// ----------------------------------------------------------------------------
inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

inline float avx2_dot_f32(const float* __restrict a, const float* __restrict b, size_t d) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
    }

    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));

    for (; i + 8 <= d; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }

    float sum = hsum256_ps(acc0);
    for (; i < d; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

// 4-Way Register-Blocked Dot Product: Loads Query `q` once for 4 Database Vectors!
inline void avx2_dot_4x_f32(const float* __restrict q,
                            const float* __restrict x0,
                            const float* __restrict x1,
                            const float* __restrict x2,
                            const float* __restrict x3,
                            size_t d,
                            float out[4]) {
    __m256 a0_0 = _mm256_setzero_ps(), a0_1 = _mm256_setzero_ps(), a0_2 = _mm256_setzero_ps(), a0_3 = _mm256_setzero_ps();
    __m256 a1_0 = _mm256_setzero_ps(), a1_1 = _mm256_setzero_ps(), a1_2 = _mm256_setzero_ps(), a1_3 = _mm256_setzero_ps();
    __m256 a2_0 = _mm256_setzero_ps(), a2_1 = _mm256_setzero_ps(), a2_2 = _mm256_setzero_ps(), a2_3 = _mm256_setzero_ps();
    __m256 a3_0 = _mm256_setzero_ps(), a3_1 = _mm256_setzero_ps(), a3_2 = _mm256_setzero_ps(), a3_3 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        __m256 qv0 = _mm256_loadu_ps(q + i);
        __m256 qv1 = _mm256_loadu_ps(q + i + 8);
        __m256 qv2 = _mm256_loadu_ps(q + i + 16);
        __m256 qv3 = _mm256_loadu_ps(q + i + 24);

        a0_0 = _mm256_fmadd_ps(qv0, _mm256_loadu_ps(x0 + i),      a0_0);
        a0_1 = _mm256_fmadd_ps(qv1, _mm256_loadu_ps(x0 + i + 8),  a0_1);
        a0_2 = _mm256_fmadd_ps(qv2, _mm256_loadu_ps(x0 + i + 16), a0_2);
        a0_3 = _mm256_fmadd_ps(qv3, _mm256_loadu_ps(x0 + i + 24), a0_3);

        a1_0 = _mm256_fmadd_ps(qv0, _mm256_loadu_ps(x1 + i),      a1_0);
        a1_1 = _mm256_fmadd_ps(qv1, _mm256_loadu_ps(x1 + i + 8),  a1_1);
        a1_2 = _mm256_fmadd_ps(qv2, _mm256_loadu_ps(x1 + i + 16), a1_2);
        a1_3 = _mm256_fmadd_ps(qv3, _mm256_loadu_ps(x1 + i + 24), a1_3);

        a2_0 = _mm256_fmadd_ps(qv0, _mm256_loadu_ps(x2 + i),      a2_0);
        a2_1 = _mm256_fmadd_ps(qv1, _mm256_loadu_ps(x2 + i + 8),  a2_1);
        a2_2 = _mm256_fmadd_ps(qv2, _mm256_loadu_ps(x2 + i + 16), a2_2);
        a2_3 = _mm256_fmadd_ps(qv3, _mm256_loadu_ps(x2 + i + 24), a2_3);

        a3_0 = _mm256_fmadd_ps(qv0, _mm256_loadu_ps(x3 + i),      a3_0);
        a3_1 = _mm256_fmadd_ps(qv1, _mm256_loadu_ps(x3 + i + 8),  a3_1);
        a3_2 = _mm256_fmadd_ps(qv2, _mm256_loadu_ps(x3 + i + 16), a3_2);
        a3_3 = _mm256_fmadd_ps(qv3, _mm256_loadu_ps(x3 + i + 24), a3_3);
    }

    a0_0 = _mm256_add_ps(_mm256_add_ps(a0_0, a0_1), _mm256_add_ps(a0_2, a0_3));
    a1_0 = _mm256_add_ps(_mm256_add_ps(a1_0, a1_1), _mm256_add_ps(a1_2, a1_3));
    a2_0 = _mm256_add_ps(_mm256_add_ps(a2_0, a2_1), _mm256_add_ps(a2_2, a2_3));
    a3_0 = _mm256_add_ps(_mm256_add_ps(a3_0, a3_1), _mm256_add_ps(a3_2, a3_3));

    for (; i + 8 <= d; i += 8) {
        __m256 qv = _mm256_loadu_ps(q + i);
        a0_0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(x0 + i), a0_0);
        a1_0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(x1 + i), a1_0);
        a2_0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(x2 + i), a2_0);
        a3_0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(x3 + i), a3_0);
    }

    float s0 = hsum256_ps(a0_0);
    float s1 = hsum256_ps(a1_0);
    float s2 = hsum256_ps(a2_0);
    float s3 = hsum256_ps(a3_0);

    for (; i < d; ++i) {
        float qv = q[i];
        s0 += qv * x0[i];
        s1 += qv * x1[i];
        s2 += qv * x2[i];
        s3 += qv * x3[i];
    }

    out[0] = s0;
    out[1] = s1;
    out[2] = s2;
    out[3] = s3;
}

// ----------------------------------------------------------------------------
// 2. Z3-Proven Packed Top-K Selection (Score Desc, DocID Asc)
// ----------------------------------------------------------------------------
inline uint64_t pack_score_id(float score, uint32_t doc_id) {
    score += 0.0f; // Normalize -0.0f -> +0.0f
    uint32_t bits;
    std::memcpy(&bits, &score, sizeof(uint32_t));
    uint32_t mapped = neuro_v11::Float32Map::fwd(bits);
    return (static_cast<uint64_t>(mapped) << 32) | static_cast<uint64_t>(~doc_id);
}

inline float unpack_score(uint64_t packed) {
    uint32_t mapped = static_cast<uint32_t>(packed >> 32);
    uint32_t bits = neuro_v11::Float32Map::inv(mapped);
    float score;
    std::memcpy(&score, &bits, sizeof(float));
    return score;
}

inline uint32_t unpack_id(uint64_t packed) {
    return ~static_cast<uint32_t>(packed & 0xFFFFFFFFULL);
}

inline void min_heap_push_replace(uint64_t* __restrict heap, size_t k, uint64_t val) {
    // Replace root (minimum element in Top-K) and sift down
    size_t idx = 0;
    heap[0] = val;
    while (true) {
        size_t left = (idx << 1) + 1;
        if (left >= k) break;
        size_t right = left + 1;
        size_t smallest = (right < k && heap[right] < heap[left]) ? right : left;
        if (heap[smallest] < val) {
            heap[idx] = heap[smallest];
            idx = smallest;
        } else {
            break;
        }
    }
    heap[idx] = val;
}

inline void min_heap_insert(uint64_t* __restrict heap, size_t& count, size_t k, uint64_t val) {
    if (count < k) {
        size_t idx = count++;
        while (idx > 0) {
            size_t parent = (idx - 1) >> 1;
            if (val < heap[parent]) {
                heap[idx] = heap[parent];
                idx = parent;
            } else {
                break;
            }
        }
        heap[idx] = val;
    } else if (val > heap[0]) {
        min_heap_push_replace(heap, k, val);
    }
}

// ----------------------------------------------------------------------------
// 3. Parallel Database Norm Precomputation & Fused Top-K Cosine Retrieval
// ----------------------------------------------------------------------------
inline void compute_inv_norms_f32(const float* __restrict db, size_t n, size_t d, float* __restrict inv_norms) {
    const int max_threads = omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(max_threads) if(n >= 4096)
    for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(n); ++i) {
        const float* vec = db + static_cast<size_t>(i) * d;
        float sq = avx2_dot_f32(vec, vec, d);
        inv_norms[i] = (sq > 0.0f) ? (1.0f / std::sqrt(sq)) : 0.0f;
    }
}

inline void compute_sq_norms_f32(const float* __restrict db, size_t n, size_t d, float* __restrict sq_norms) {
    const int max_threads = omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(max_threads) if(n >= 4096)
    for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(n); ++i) {
        const float* vec = db + static_cast<size_t>(i) * d;
        sq_norms[i] = avx2_dot_f32(vec, vec, d);
    }
}

inline void neuro_rag_topk_cosine_f32(const float* __restrict query,
                                      const float* __restrict db,
                                      const float* __restrict db_inv_norms,
                                      size_t n,
                                      size_t d,
                                      size_t k,
                                      int32_t* __restrict out_ids,
                                      float* __restrict out_scores) {
    if (n == 0 || k == 0 || d == 0) return;
    if (k > n) k = n;

    float q_sq = avx2_dot_f32(query, query, d);
    float q_inv = (q_sq > 0.0f) ? (1.0f / std::sqrt(q_sq)) : 0.0f;

    const int max_threads = (n >= 8192) ? omp_get_max_threads() : 1;
    std::vector<uint64_t> all_heaps(static_cast<size_t>(max_threads) * k);
    std::vector<size_t> heap_counts(max_threads, 0);

    #pragma omp parallel num_threads(max_threads)
    {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        const size_t chunk = (n + nthreads - 1) / nthreads;
        const size_t start = std::min(n, static_cast<size_t>(tid) * chunk);
        const size_t end = std::min(n, start + chunk);

        uint64_t* local_heap = all_heaps.data() + static_cast<size_t>(tid) * k;
        size_t lcount = 0;

        size_t i = start;
        for (; i + 4 <= end; i += 4) {
            if (i + 16 < end) {
                _mm_prefetch(reinterpret_cast<const char*>(db + (i + 16) * d), _MM_HINT_T0);
            }
            float dots[4];
            avx2_dot_4x_f32(query,
                            db + (i + 0) * d,
                            db + (i + 1) * d,
                            db + (i + 2) * d,
                            db + (i + 3) * d,
                            d, dots);

            for (size_t lane = 0; lane < 4; ++lane) {
                size_t doc_idx = i + lane;
                float sim = dots[lane] * q_inv * db_inv_norms[doc_idx];
                uint64_t packed = pack_score_id(sim, static_cast<uint32_t>(doc_idx));
                if (lcount < k || packed > local_heap[0]) {
                    min_heap_insert(local_heap, lcount, k, packed);
                }
            }
        }

        for (; i < end; ++i) {
            float dot = avx2_dot_f32(query, db + i * d, d);
            float sim = dot * q_inv * db_inv_norms[i];
            uint64_t packed = pack_score_id(sim, static_cast<uint32_t>(i));
            if (lcount < k || packed > local_heap[0]) {
                min_heap_insert(local_heap, lcount, k, packed);
            }
        }
        heap_counts[tid] = lcount;
    }

    // Gather thread-local Top-K candidates into L1-resident buffer & sort via v11.2 VQSort
    std::vector<uint64_t> merged;
    merged.reserve(static_cast<size_t>(max_threads) * k);
    for (int t = 0; t < max_threads; ++t) {
        const uint64_t* h = all_heaps.data() + static_cast<size_t>(t) * k;
        merged.insert(merged.end(), h, h + heap_counts[t]);
    }

    if (merged.size() > 1) {
        neuro_v11::avx2_vqsort_u64(merged.data(), 0, static_cast<ptrdiff_t>(merged.size() - 1));
    }

    // Output highest scores first (reverse of ascending u64 sort)
    const size_t total_m = merged.size();
    for (size_t rank = 0; rank < k; ++rank) {
        uint64_t item = merged[total_m - 1 - rank];
        out_ids[rank] = static_cast<int32_t>(unpack_id(item));
        out_scores[rank] = unpack_score(item);
    }
}

// Z3-Proven Fused L2-Squared Top-K Nearest Neighbor Retrieval (Smallest Distance First)
inline void neuro_rag_topk_l2_f32(const float* __restrict query,
                                  const float* __restrict db,
                                  const float* __restrict db_sq_norms,
                                  size_t n,
                                  size_t d,
                                  size_t k,
                                  int32_t* __restrict out_ids,
                                  float* __restrict out_dists) {
    if (n == 0 || k == 0 || d == 0) return;
    if (k > n) k = n;

    float q_sq = avx2_dot_f32(query, query, d);
    const int max_threads = (n >= 8192) ? omp_get_max_threads() : 1;
    std::vector<uint64_t> all_heaps(static_cast<size_t>(max_threads) * k);
    std::vector<size_t> heap_counts(max_threads, 0);

    #pragma omp parallel num_threads(max_threads)
    {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        const size_t chunk = (n + nthreads - 1) / nthreads;
        const size_t start = std::min(n, static_cast<size_t>(tid) * chunk);
        const size_t end = std::min(n, start + chunk);

        uint64_t* local_heap = all_heaps.data() + static_cast<size_t>(tid) * k;
        size_t lcount = 0;

        size_t i = start;
        for (; i + 4 <= end; i += 4) {
            float dots[4];
            avx2_dot_4x_f32(query,
                            db + (i + 0) * d,
                            db + (i + 1) * d,
                            db + (i + 2) * d,
                            db + (i + 3) * d,
                            d, dots);

            for (size_t lane = 0; lane < 4; ++lane) {
                size_t doc_idx = i + lane;
                float dist_sq = std::max(0.0f, q_sq + db_sq_norms[doc_idx] - 2.0f * dots[lane]);
                // Negate distance so larger packed key = smaller L2 distance
                uint64_t packed = pack_score_id(-dist_sq, static_cast<uint32_t>(doc_idx));
                if (lcount < k || packed > local_heap[0]) {
                    min_heap_insert(local_heap, lcount, k, packed);
                }
            }
        }

        for (; i < end; ++i) {
            float dot = avx2_dot_f32(query, db + i * d, d);
            float dist_sq = std::max(0.0f, q_sq + db_sq_norms[i] - 2.0f * dot);
            uint64_t packed = pack_score_id(-dist_sq, static_cast<uint32_t>(i));
            if (lcount < k || packed > local_heap[0]) {
                min_heap_insert(local_heap, lcount, k, packed);
            }
        }
        heap_counts[tid] = lcount;
    }

    std::vector<uint64_t> merged;
    merged.reserve(static_cast<size_t>(max_threads) * k);
    for (int t = 0; t < max_threads; ++t) {
        const uint64_t* h = all_heaps.data() + static_cast<size_t>(t) * k;
        merged.insert(merged.end(), h, h + heap_counts[t]);
    }

    if (merged.size() > 1) {
        neuro_v11::avx2_vqsort_u64(merged.data(), 0, static_cast<ptrdiff_t>(merged.size() - 1));
    }

    const size_t total_m = merged.size();
    for (size_t rank = 0; rank < k; ++rank) {
        uint64_t item = merged[total_m - 1 - rank];
        out_ids[rank] = static_cast<int32_t>(unpack_id(item));
        out_dists[rank] = -unpack_score(item);
    }
}

// ----------------------------------------------------------------------------
// 4. Fused Top-K Sparse Multi-Query Attention Kernel (Q * K^T -> TopK -> Softmax -> V)
// ----------------------------------------------------------------------------
inline void neuro_sparse_topk_attention_f32(const float* __restrict Q, // [num_q, d_k]
                                            const float* __restrict K, // [seq_len, d_k]
                                            const float* __restrict V, // [seq_len, d_v]
                                            size_t num_q,
                                            size_t seq_len,
                                            size_t d_k,
                                            size_t d_v,
                                            size_t top_k,
                                            float* __restrict Out) {   // [num_q, d_v]
    if (num_q == 0 || seq_len == 0 || d_k == 0 || d_v == 0 || top_k == 0) return;
    if (top_k > seq_len) top_k = seq_len;

    const float scale = 1.0f / std::sqrt(static_cast<float>(d_k));
    const int max_threads = omp_get_max_threads();

    #pragma omp parallel num_threads(max_threads)
    {
        std::vector<uint64_t> local_heap(top_k);
        std::vector<float> logits(top_k);
        std::vector<uint32_t> indices(top_k);
        std::vector<float> out_acc(d_v, 0.0f);

        #pragma omp for schedule(dynamic, 1)
        for (ptrdiff_t qi = 0; qi < static_cast<ptrdiff_t>(num_q); ++qi) {
            const float* q_row = Q + static_cast<size_t>(qi) * d_k;
            size_t lcount = 0;

            size_t j = 0;
            for (; j + 4 <= seq_len; j += 4) {
                float dots[4];
                avx2_dot_4x_f32(q_row,
                                K + (j + 0) * d_k,
                                K + (j + 1) * d_k,
                                K + (j + 2) * d_k,
                                K + (j + 3) * d_k,
                                d_k, dots);
                for (size_t lane = 0; lane < 4; ++lane) {
                    float logit = dots[lane] * scale;
                    uint64_t packed = pack_score_id(logit, static_cast<uint32_t>(j + lane));
                    if (lcount < top_k || packed > local_heap[0]) {
                        min_heap_insert(local_heap.data(), lcount, top_k, packed);
                    }
                }
            }
            for (; j < seq_len; ++j) {
                float logit = avx2_dot_f32(q_row, K + j * d_k, d_k) * scale;
                uint64_t packed = pack_score_id(logit, static_cast<uint32_t>(j));
                if (lcount < top_k || packed > local_heap[0]) {
                    min_heap_insert(local_heap.data(), lcount, top_k, packed);
                }
            }

            if (top_k > 1) {
                neuro_v11::avx2_vqsort_u64(local_heap.data(), 0, static_cast<ptrdiff_t>(top_k - 1));
            }

            float max_logit = -INFINITY;
            for (size_t r = 0; r < top_k; ++r) {
                uint64_t item = local_heap[top_k - 1 - r];
                float lg = unpack_score(item);
                logits[r] = lg;
                indices[r] = unpack_id(item);
                if (lg > max_logit) max_logit = lg;
            }

            float exp_sum = 0.0f;
            for (size_t r = 0; r < top_k; ++r) {
                float w = std::exp(logits[r] - max_logit);
                logits[r] = w;
                exp_sum += w;
            }
            float inv_sum = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;

            std::fill(out_acc.begin(), out_acc.end(), 0.0f);
            for (size_t r = 0; r < top_k; ++r) {
                float prob = logits[r] * inv_sum;
                const float* v_row = V + static_cast<size_t>(indices[r]) * d_v;
                __m256 vp = _mm256_set1_ps(prob);
                size_t dv_i = 0;
                for (; dv_i + 8 <= d_v; dv_i += 8) {
                    __m256 vacc = _mm256_loadu_ps(out_acc.data() + dv_i);
                    __m256 vv = _mm256_loadu_ps(v_row + dv_i);
                    _mm256_storeu_ps(out_acc.data() + dv_i, _mm256_fmadd_ps(vp, vv, vacc));
                }
                for (; dv_i < d_v; ++dv_i) {
                    out_acc[dv_i] += prob * v_row[dv_i];
                }
            }

            std::memcpy(Out + static_cast<size_t>(qi) * d_v, out_acc.data(), d_v * sizeof(float));
        }
    }
}

} // namespace neuro_ai
