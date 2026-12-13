#include "neuro_radix_vqsort.h"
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
