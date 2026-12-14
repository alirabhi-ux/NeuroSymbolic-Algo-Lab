#include "neuro_mobile_quantized.h"

static inline float quantize_l2_vector(const float* __restrict src,
                                       int8_t* __restrict dst,
                                       int dim) {
    float norm_sq = 0.0f;
    for (int i = 0; i < dim; ++i) norm_sq += src[i] * src[i];
    if (norm_sq <= 1e-12f) {
        for (int i = 0; i < dim; ++i) dst[i] = 0;
        return 0.0f;
    }
    float inv_norm = 1.0f / sqrtf(norm_sq);
    float max_abs = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float v = fabsf(src[i] * inv_norm);
        if (v > max_abs) max_abs = v;
    }
    float scale = (max_abs > 1e-12f) ? (max_abs / 127.0f) : 1.0f;
    float inv_scale = 1.0f / scale;
    for (int i = 0; i < dim; ++i) {
        float q = roundf((src[i] * inv_norm) * inv_scale);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        dst[i] = (int8_t)q;
    }
    return scale;
}

extern "C" {

NEURO_Q_API NeuroQuantizedIndex* nsq_create_index(int dim, int capacity) {
    if (dim <= 0 || capacity <= 0) return NULL;
    NeuroQuantizedIndex* idx = (NeuroQuantizedIndex*)malloc(sizeof(NeuroQuantizedIndex));
    if (!idx) return NULL;

    idx->dim = dim;
    idx->capacity = capacity;
    idx->count = 0;
    idx->q_vectors = (int8_t*)malloc((size_t)capacity * (size_t)dim * sizeof(int8_t));
    idx->scales    = (float*)malloc((size_t)capacity * sizeof(float));
    idx->chunk_ids = (int32_t*)malloc((size_t)capacity * sizeof(int32_t));
    idx->book_ids  = (int32_t*)malloc((size_t)capacity * sizeof(int32_t));
    idx->page_nums = (int32_t*)malloc((size_t)capacity * sizeof(int32_t));

    if (!idx->q_vectors || !idx->scales || !idx->chunk_ids || !idx->book_ids || !idx->page_nums) {
        nsq_free_index(idx);
        return NULL;
    }
    return idx;
}

NEURO_Q_API int nsq_add_chunk_f32(NeuroQuantizedIndex* idx, int32_t book_id, int32_t page_num, int32_t chunk_id, const float* embedding) {
    if (!idx || !embedding || idx->count >= idx->capacity) return -1;
    int pos = idx->count;
    int8_t* dst = idx->q_vectors + ((size_t)pos * (size_t)idx->dim);
    idx->scales[pos] = quantize_l2_vector(embedding, dst, idx->dim);
    idx->book_ids[pos]  = book_id;
    idx->page_nums[pos] = page_num;
    idx->chunk_ids[pos] = chunk_id;
    idx->count++;
    return pos;
}

NEURO_Q_API int nsq_search_topk_f32(const NeuroQuantizedIndex* idx, const float* query, int k,
                                    int32_t* out_book_ids, int32_t* out_page_nums,
                                    int32_t* out_chunk_ids, float* out_scores) {
    if (!idx || !query || k <= 0 || idx->count == 0) return 0;
    if (k > idx->count) k = idx->count;

    int8_t* q_vec = (int8_t*)malloc((size_t)idx->dim * sizeof(int8_t));
    if (!q_vec) return 0;
    float q_scale = quantize_l2_vector(query, q_vec, idx->dim);

    int* top_idx = (int*)malloc((size_t)k * sizeof(int));
    for (int j = 0; j < k; ++j) {
        out_scores[j] = -2.0f;
        top_idx[j] = -1;
    }

    float min_score = -2.0f;
    int min_pos = 0;

    for (int n = 0; n < idx->count; ++n) {
        const int8_t* doc_vec = idx->q_vectors + ((size_t)n * (size_t)idx->dim);
        int32_t raw_dot = neuro_mobile_dot_i8(q_vec, doc_vec, idx->dim);
        float score = (float)raw_dot * q_scale * idx->scales[n];

        if (score > min_score) {
            out_scores[min_pos] = score;
            top_idx[min_pos] = n;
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
    free(q_vec);
    return k;
}

// حفظ الفهرس المضغوط إلى ذاكرة الهاتف بصيغة NSQ1 الثنائية
NEURO_Q_API int nsq_save_index(const NeuroQuantizedIndex* idx, const char* filepath) {
    if (!idx || !filepath) return -1;
    FILE* fp = fopen(filepath, "wb");
    if (!fp) return -2;

    const char magic[4] = {'N', 'S', 'Q', '1'};
    int32_t header[3] = { (int32_t)idx->dim, (int32_t)idx->count, 1 };
    fwrite(magic, 1, 4, fp);
    fwrite(header, sizeof(int32_t), 3, fp);

    size_t n = (size_t)idx->count;
    if (n > 0) {
        fwrite(idx->q_vectors, sizeof(int8_t), n * (size_t)idx->dim, fp);
        fwrite(idx->scales, sizeof(float), n, fp);
        fwrite(idx->chunk_ids, sizeof(int32_t), n, fp);
        fwrite(idx->book_ids, sizeof(int32_t), n, fp);
        fwrite(idx->page_nums, sizeof(int32_t), n, fp);
    }
    fclose(fp);
    return 0;
}

// تحميل الفهرس المضغوط من ذاكرة الهاتف في أجزاء من المللي ثانية
NEURO_Q_API NeuroQuantizedIndex* nsq_load_index(const char* filepath) {
    if (!filepath) return NULL;
    FILE* fp = fopen(filepath, "rb");
    if (!fp) return NULL;

    char magic[4] = {0};
    int32_t header[3] = {0};
    if (fread(magic, 1, 4, fp) != 4 || memcmp(magic, "NSQ1", 4) != 0) {
        fclose(fp);
        return NULL;
    }
    if (fread(header, sizeof(int32_t), 3, fp) != 3) {
        fclose(fp);
        return NULL;
    }

    int dim = header[0];
    int count = header[1];
    int cap = (count > 0) ? count : 16;

    NeuroQuantizedIndex* idx = nsq_create_index(dim, cap);
    if (!idx) {
        fclose(fp);
        return NULL;
    }

    size_t n = (size_t)count;
    if (n > 0) {
        size_t r1 = fread(idx->q_vectors, sizeof(int8_t), n * (size_t)dim, fp);
        size_t r2 = fread(idx->scales, sizeof(float), n, fp);
        size_t r3 = fread(idx->chunk_ids, sizeof(int32_t), n, fp);
        size_t r4 = fread(idx->book_ids, sizeof(int32_t), n, fp);
        size_t r5 = fread(idx->page_nums, sizeof(int32_t), n, fp);
        if (r1 != n * (size_t)dim || r2 != n || r3 != n || r4 != n || r5 != n) {
            nsq_free_index(idx);
            fclose(fp);
            return NULL;
        }
    }
    idx->count = count;
    fclose(fp);
    return idx;
}

// نواة الانتباه المتناثر لاستخراج أدق الجمل الداعمة مع Shifted Softmax
NEURO_Q_API int nsq_sparse_sentence_attention(const float* query, const float* sentences,
                                              int num_sentences, int dim, int top_k,
                                              int32_t* out_indices, float* out_weights) {
    if (!query || !sentences || num_sentences <= 0 || dim <= 0 || top_k <= 0) return 0;
    if (top_k > num_sentences) top_k = num_sentences;

    float* scores = (float*)malloc((size_t)num_sentences * sizeof(float));
    int* indices = (int*)malloc((size_t)num_sentences * sizeof(int));
    if (!scores || !indices) {
        free(scores); free(indices);
        return 0;
    }

    for (int i = 0; i < num_sentences; ++i) {
        const float* s_vec = sentences + ((size_t)i * (size_t)dim);
        float dot = 0.0f;
        for (int d = 0; d < dim; ++d) dot += query[d] * s_vec[d];
        scores[i] = dot * 8.0f; // معامل تركيز الانتباه (Temperature scaling)
        indices[i] = i;
    }

    // استخراج أعلى top_k جملة
    for (int i = 0; i < top_k; ++i) {
        int best = i;
        for (int j = i + 1; j < num_sentences; ++j) {
            if (scores[j] > scores[best]) best = j;
        }
        float ts = scores[i]; scores[i] = scores[best]; scores[best] = ts;
        int ti = indices[i]; indices[i] = indices[best]; indices[best] = ti;
    }

    // Shifted Softmax المبرهن رياضياً
    float max_s = scores[0];
    float sum_exp = 0.0f;
    for (int i = 0; i < top_k; ++i) {
        out_weights[i] = expf(scores[i] - max_s);
        sum_exp += out_weights[i];
        out_indices[i] = indices[i];
    }
    float inv_sum = 1.0f / sum_exp;
    for (int i = 0; i < top_k; ++i) {
        out_weights[i] *= inv_sum;
    }

    free(scores);
    free(indices);
    return top_k;
}

NEURO_Q_API size_t nsq_memory_bytes(const NeuroQuantizedIndex* idx) {
    if (!idx) return 0;
    size_t n = (size_t)idx->count;
    return n * (size_t)idx->dim * sizeof(int8_t) + n * sizeof(float) + n * 3 * sizeof(int32_t);
}

NEURO_Q_API void nsq_free_index(NeuroQuantizedIndex* idx) {
    if (!idx) return;
    free(idx->q_vectors);
    free(idx->scales);
    free(idx->chunk_ids);
    free(idx->book_ids);
    free(idx->page_nums);
    free(idx);
}

} // extern "C"
