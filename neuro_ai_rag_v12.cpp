#include "neuro_ai_rag.h"
#include <chrono>
#include <cmath>
#include <vector>
#include <algorithm>

#ifdef _WIN32
#define EXPORT_API extern "C" __declspec(dllexport)
#else
#define EXPORT_API extern "C"
#endif

EXPORT_API void v12_compute_inv_norms(const float* db, size_t n, size_t d, float* inv_norms) {
    neuro_ai::compute_inv_norms_f32(db, n, d, inv_norms);
}

EXPORT_API void v12_compute_sq_norms(const float* db, size_t n, size_t d, float* sq_norms) {
    neuro_ai::compute_sq_norms_f32(db, n, d, sq_norms);
}

EXPORT_API void v12_topk_cosine(const float* query, const float* db, const float* db_inv_norms,
                                size_t n, size_t d, size_t k, int32_t* out_ids, float* out_scores) {
    neuro_ai::neuro_rag_topk_cosine_f32(query, db, db_inv_norms, n, d, k, out_ids, out_scores);
}

EXPORT_API void v12_topk_l2(const float* query, const float* db, const float* db_sq_norms,
                            size_t n, size_t d, size_t k, int32_t* out_ids, float* out_dists) {
    neuro_ai::neuro_rag_topk_l2_f32(query, db, db_sq_norms, n, d, k, out_ids, out_dists);
}

EXPORT_API void v12_sparse_attention(const float* Q, const float* K, const float* V,
                                     size_t num_q, size_t seq_len, size_t d_k, size_t d_v,
                                     size_t top_k, float* Out) {
    neuro_ai::neuro_sparse_topk_attention_f32(Q, K, V, num_q, seq_len, d_k, d_v, top_k, Out);
}

// Fair Scalar C++ Baseline (Single-Thread + std::partial_sort) for Apples-to-Apples Comparison
EXPORT_API double v12_cpp_baseline_topk_cosine(const float* query, const float* db,
                                               const float* db_inv_norms, size_t n, size_t d,
                                               size_t k, int32_t* out_ids, float* out_scores) {
    auto t0 = std::chrono::high_resolution_clock::now();

    float q_sq = 0.0f;
    for (size_t j = 0; j < d; ++j) q_sq += query[j] * query[j];
    float q_inv = (q_sq > 0.0f) ? (1.0f / std::sqrt(q_sq)) : 0.0f;

    std::vector<std::pair<float, int32_t>> pairs(n);
    for (size_t i = 0; i < n; ++i) {
        const float* row = db + i * d;
        float dot = 0.0f;
        for (size_t j = 0; j < d; ++j) dot += query[j] * row[j];
        pairs[i] = {dot * q_inv * db_inv_norms[i], static_cast<int32_t>(i)};
    }

    std::partial_sort(pairs.begin(), pairs.begin() + k, pairs.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });

    for (size_t r = 0; r < k; ++r) {
        out_scores[r] = pairs[r].first;
        out_ids[r] = pairs[r].second;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}
