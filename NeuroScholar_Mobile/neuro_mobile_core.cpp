#include "neuro_mobile_neon.h"

extern "C" {

NEURO_API int ns_is_neon_active(void) {
    return NEURO_HAS_NEON;
}

NEURO_API NeuroStudyIndex* ns_create_index(int dim, int capacity) {
    if (dim <= 0 || capacity <= 0) return NULL;
    NeuroStudyIndex* idx = (NeuroStudyIndex*)malloc(sizeof(NeuroStudyIndex));
    if (!idx) return NULL;

    idx->dim = dim;
    idx->capacity = capacity;
    idx->count = 0;
    idx->vectors = (float*)malloc((size_t)capacity * (size_t)dim * sizeof(float));
    idx->chunk_ids = (int32_t*)malloc((size_t)capacity * sizeof(int32_t));
    idx->book_ids  = (int32_t*)malloc((size_t)capacity * sizeof(int32_t));
    idx->page_nums = (int32_t*)malloc((size_t)capacity * sizeof(int32_t));

    if (!idx->vectors || !idx->chunk_ids || !idx->book_ids || !idx->page_nums) {
        ns_free_index(idx);
        return NULL;
    }
    return idx;
}

NEURO_API int ns_add_chunk(NeuroStudyIndex* idx, int32_t book_id, int32_t page_num, int32_t chunk_id, const float* embedding) {
    if (!idx || !embedding || idx->count >= idx->capacity) return -1;

    int pos = idx->count;
    float* dst = idx->vectors + ((size_t)pos * (size_t)idx->dim);

    // تطبيع L2 المسبق أثناء الفهرسة لجعل البحث Cosine مجاني الحسابات
    float norm_sq = neuro_mobile_dot_f32(embedding, embedding, idx->dim);
    float inv_norm = (norm_sq > 1e-12f) ? (1.0f / sqrtf(norm_sq)) : 0.0f;

    for (int i = 0; i < idx->dim; ++i) {
        dst[i] = embedding[i] * inv_norm;
    }

    idx->book_ids[pos]  = book_id;
    idx->page_nums[pos] = page_num;
    idx->chunk_ids[pos] = chunk_id;
    idx->count++;
    return pos;
}

NEURO_API int ns_search_topk(const NeuroStudyIndex* idx, const float* query, int k,
                           int32_t* out_book_ids, int32_t* out_page_nums,
                           int32_t* out_chunk_ids, float* out_scores) {
    if (!idx || !query || k <= 0 || idx->count == 0) return 0;
    if (k > idx->count) k = idx->count;

    float* q_norm = (float*)malloc((size_t)idx->dim * sizeof(float));
    if (!q_norm) return 0;

    float q_nsq = neuro_mobile_dot_f32(query, query, idx->dim);
    float q_inv = (q_nsq > 1e-12f) ? (1.0f / sqrtf(q_nsq)) : 0.0f;
    for (int i = 0; i < idx->dim; ++i) {
        q_norm[i] = query[i] * q_inv;
    }

    // مصفوفة Top-K خفيفة ومناسبة لذاكرة الكاش L1 في الهواتف
    int* top_idx = (int*)malloc((size_t)k * sizeof(int));
    for (int j = 0; j < k; ++j) {
        out_scores[j] = -2.0f;
        top_idx[j] = -1;
    }

    float min_score = -2.0f;
    int min_pos = 0;

    for (int n = 0; n < idx->count; ++n) {
        const float* vec = idx->vectors + ((size_t)n * (size_t)idx->dim);
        float score = neuro_mobile_dot_f32(q_norm, vec, idx->dim);

        if (score > min_score) {
            out_scores[min_pos] = score;
            top_idx[min_pos] = n;

            // تحديث أصغر عنصر في قائمة Top-K
            min_score = out_scores[0];
            min_pos = 0;
            for (int j = 1; j < k; ++j) {
                if (out_scores[j] < min_score) {
                    min_score = out_scores[j];
                    min_pos = j;
                }
            }
        }
    }

    // ترتيب النتائج النهائية تنازلياً (من الأعلى تطابقاً إلى الأدنى)
    for (int i = 0; i < k - 1; ++i) {
        for (int j = i + 1; j < k; ++j) {
            if (out_scores[j] > out_scores[i]) {
                float ts = out_scores[i]; out_scores[i] = out_scores[j]; out_scores[j] = ts;
                int ti = top_idx[i]; top_idx[i] = top_idx[j]; top_idx[j] = ti;
            }
        }
    }

    for (int j = 0; j < k; ++j) {
        int id = top_idx[j];
        if (id >= 0) {
            out_book_ids[j]  = idx->book_ids[id];
            out_page_nums[j] = idx->page_nums[id];
            out_chunk_ids[j] = idx->chunk_ids[id];
        }
    }

    free(top_idx);
    free(q_norm);
    return k;
}

NEURO_API void ns_free_index(NeuroStudyIndex* idx) {
    if (!idx) return;
    free(idx->vectors);
    free(idx->chunk_ids);
    free(idx->book_ids);
    free(idx->page_nums);
    free(idx);
}

} // extern "C"
