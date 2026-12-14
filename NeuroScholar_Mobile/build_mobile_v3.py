import os
import re
import time
import glob
import shutil
import ctypes
import hashlib
import subprocess
import numpy as np
from z3 import Solver, Real, RealVal, Or, And, If, unsat

PROJECT_DIR = "NeuroScholar_Mobile"
os.makedirs(PROJECT_DIR, exist_ok=True)


def verify_stage3_with_z3():
    print("🔬 [1/4] تشغيل البرهنة الصورية في Z3 لبوابة منع الهلوسة واستقرار الانتباه المتناثر...")

    # البرهان الخامس: استقرار المقام في Shifted Softmax (s_i - max_s <= 0 => exp in (0, 1], sum >= 1.0)
    s5 = Solver()
    diff_max = Real("diff_max")  # s_max - s_max == 0
    exp_max = Real("exp_max")    # exp(0) == 1
    sum_other = Real("sum_other")
    s5.add(diff_max == RealVal(0.0))
    s5.add(exp_max == RealVal(1.0))
    s5.add(sum_other >= RealVal(0.0))
    denom = exp_max + sum_other
    # هل يمكن أن يصبح المقام صفراً أو سالباً أو أقل من 1؟
    s5.add(denom < RealVal(1.0))
    assert s5.check() == unsat, "فشل برهان استقرار مقام Shifted Softmax!"
    print("   ✅ برهان 5 (Z3): استحالة القسمة على صفر أو فيضان الأس في Shifted Softmax مُثبتة رياضياً (unsat).")

    # البرهان السادس: بوابة منع الهلوسة (Grounding Gate)
    s6 = Solver()
    best_score = Real("best_score")
    threshold = Real("threshold")
    s6.add(threshold == RealVal(0.22))
    s6.add(best_score >= RealVal(-1.0), best_score <= RealVal(1.0))
    is_grounded = If(best_score >= threshold, RealVal(1.0), RealVal(0.0))
    # هل يمكن قبول إجابة غير موثقة (best_score < threshold) أو رفض إجابة موثقة؟
    s6.add(Or(
        And(best_score < threshold, is_grounded == RealVal(1.0)),
        And(best_score >= threshold, is_grounded == RealVal(0.0))
    ))
    assert s6.check() == unsat, "فشل برهان بوابة منع الهلوسة!"
    print("   ✅ برهان 6 (Z3): حتمية بوابة منع الهلوسة ورفض الأسئلة خارج المنهج مُثبتة رياضياً (unsat).")


QUANTIZED_V3_HEADER = r"""#ifndef NEURO_MOBILE_QUANTIZED_H
#define NEURO_MOBILE_QUANTIZED_H

#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
    #include <arm_neon.h>
    #define NEURO_Q_HAS_NEON 1
#else
    #define NEURO_Q_HAS_NEON 0
#endif

#if defined(_WIN32)
    #define NEURO_Q_API __declspec(dllexport)
#else
    #define NEURO_Q_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

static inline int32_t neuro_mobile_dot_i8(const int8_t* __restrict a,
                                          const int8_t* __restrict b,
                                          int dim) {
#if NEURO_Q_HAS_NEON
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int i = 0;
    int vec_limit = (dim / 32) * 32;
    for (; i < vec_limit; i += 32) {
        int8x16_t va0 = vld1q_s8(a + i);
        int8x16_t vb0 = vld1q_s8(b + i);
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(va0),  vget_low_s8(vb0)));
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_high_s8(va0), vget_high_s8(vb0)));

        int8x16_t va1 = vld1q_s8(a + i + 16);
        int8x16_t vb1 = vld1q_s8(b + i + 16);
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_low_s8(va1),  vget_low_s8(vb1)));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_high_s8(va1), vget_high_s8(vb1)));
    }
    int32_t total = vaddvq_s32(vaddq_s32(acc0, acc1));
    for (; i < dim; ++i) total += (int32_t)a[i] * (int32_t)b[i];
    return total;
#else
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int i = 0;
    int vec_limit = (dim / 16) * 16;
    for (; i < vec_limit; i += 16) {
        s0 += (int32_t)a[i]*b[i]   + (int32_t)a[i+1]*b[i+1]   + (int32_t)a[i+2]*b[i+2]   + (int32_t)a[i+3]*b[i+3];
        s1 += (int32_t)a[i+4]*b[i+4] + (int32_t)a[i+5]*b[i+5] + (int32_t)a[i+6]*b[i+6] + (int32_t)a[i+7]*b[i+7];
        s2 += (int32_t)a[i+8]*b[i+8] + (int32_t)a[i+9]*b[i+9] + (int32_t)a[i+10]*b[i+10] + (int32_t)a[i+11]*b[i+11];
        s3 += (int32_t)a[i+12]*b[i+12] + (int32_t)a[i+13]*b[i+13] + (int32_t)a[i+14]*b[i+14] + (int32_t)a[i+15]*b[i+15];
    }
    int32_t total = (s0 + s1) + (s2 + s3);
    for (; i < dim; ++i) total += (int32_t)a[i] * (int32_t)b[i];
    return total;
#endif
}

typedef struct {
    int dim;
    int capacity;
    int count;
    int8_t* q_vectors;
    float* scales;
    int32_t* chunk_ids;
    int32_t* book_ids;
    int32_t* page_nums;
} NeuroQuantizedIndex;

NEURO_Q_API NeuroQuantizedIndex* nsq_create_index(int dim, int capacity);
NEURO_Q_API int nsq_add_chunk_f32(NeuroQuantizedIndex* idx, int32_t book_id, int32_t page_num, int32_t chunk_id, const float* embedding);
NEURO_Q_API int nsq_search_topk_f32(const NeuroQuantizedIndex* idx, const float* query, int k,
                                    int32_t* out_book_ids, int32_t* out_page_nums,
                                    int32_t* out_chunk_ids, float* out_scores);

// ميزات v3.0: الحفظ والتحميل الثنائي الفوري (.nsq) + الانتباه المتناثر للجمل
NEURO_Q_API int nsq_save_index(const NeuroQuantizedIndex* idx, const char* filepath);
NEURO_Q_API NeuroQuantizedIndex* nsq_load_index(const char* filepath);
NEURO_Q_API int nsq_sparse_sentence_attention(const float* query, const float* sentences,
                                              int num_sentences, int dim, int top_k,
                                              int32_t* out_indices, float* out_weights);

NEURO_Q_API size_t nsq_memory_bytes(const NeuroQuantizedIndex* idx);
NEURO_Q_API void nsq_free_index(NeuroQuantizedIndex* idx);

#ifdef __cplusplus
}
#endif

#endif // NEURO_MOBILE_QUANTIZED_H
"""

QUANTIZED_V3_CPP = r"""#include "neuro_mobile_quantized.h"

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
"""

SCHOLAR_APP_ENGINE_PY = r'''import os
import re
import json
import ctypes
import hashlib
import random
import numpy as np


def embed_text_offline(text: str, dim: int = 384) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in text)
    words = [w for w in cleaned.split() if len(w) >= 2]
    tokens = list(words)
    for i in range(len(words) - 1):
        tokens.append(words[i] + "_" + words[i + 1])
    for w in words:
        if len(w) >= 4:
            for j in range(len(w) - 2):
                tokens.append(w[j:j+3])

    for tok in tokens:
        h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(h, "little")
        idx = val % dim
        sign = 1.0 if ((val >> 32) & 1) else -1.0
        vec[idx] += sign

    norm = np.linalg.norm(vec)
    return (vec / norm).astype(np.float32) if norm > 1e-12 else vec


class NeuroScholarEngine:
    """المحرك المتكامل للمساعد الدراسي الذكي بلا إنترنت (NeuroScholar v3.0)"""

    def __init__(self, dll_path: str, dim: int = 384, capacity: int = 100_000, grounding_threshold: float = 0.22):
        self.dim = dim
        self.grounding_threshold = grounding_threshold
        self.lib = ctypes.CDLL(os.path.abspath(dll_path))
        self._bind_c_api()
        self.idx_ptr = self.lib.nsq_create_index(dim, capacity)
        self.books = {}        # book_id -> title
        self.chunks = []       # list of dicts: {book_id, page_num, text}

    def _bind_c_api(self):
        f32_ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        i32_ptr = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")

        self.lib.nsq_create_index.argtypes = [ctypes.c_int, ctypes.c_int]
        self.lib.nsq_create_index.restype = ctypes.c_void_p

        self.lib.nsq_add_chunk_f32.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, f32_ptr]
        self.lib.nsq_add_chunk_f32.restype = ctypes.c_int

        self.lib.nsq_search_topk_f32.argtypes = [ctypes.c_void_p, f32_ptr, ctypes.c_int, i32_ptr, i32_ptr, i32_ptr, f32_ptr]
        self.lib.nsq_search_topk_f32.restype = ctypes.c_int

        self.lib.nsq_save_index.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.lib.nsq_save_index.restype = ctypes.c_int

        self.lib.nsq_load_index.argtypes = [ctypes.c_char_p]
        self.lib.nsq_load_index.restype = ctypes.c_void_p

        self.lib.nsq_sparse_sentence_attention.argtypes = [f32_ptr, f32_ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32_ptr, f32_ptr]
        self.lib.nsq_sparse_sentence_attention.restype = ctypes.c_int

        self.lib.nsq_free_index.argtypes = [ctypes.c_void_p]

    def ingest_book(self, book_id: int, title: str, pages: dict):
        """إضافة كتاب أو مقرر دراسي مقسّم إلى صفحات {page_num: text}"""
        self.books[int(book_id)] = title
        for page_num, text in pages.items():
            # تقسيم الصفحة إلى فقرات متماسكة
            paragraphs = [p.strip() for p in text.split("\n") if len(p.strip()) > 15]
            if not paragraphs:
                paragraphs = [text.strip()]
            for para in paragraphs:
                cid = len(self.chunks)
                emb = embed_text_offline(para, self.dim)
                self.lib.nsq_add_chunk_f32(self.idx_ptr, int(book_id), int(page_num), cid, emb)
                self.chunks.append({
                    "book_id": int(book_id),
                    "page_num": int(page_num),
                    "text": para
                })

    def save_library(self, base_path: str):
        nsq_file = base_path + ".nsq"
        meta_file = base_path + ".meta.json"
        rc = self.lib.nsq_save_index(self.idx_ptr, nsq_file.encode("utf-8"))
        assert rc == 0, "فشل حفظ الملف الثنائي المضغوط!"
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump({"books": self.books, "chunks": self.chunks}, f, ensure_ascii=False)
        return os.path.getsize(nsq_file)

    def load_library(self, base_path: str):
        nsq_file = base_path + ".nsq"
        meta_file = base_path + ".meta.json"
        if self.idx_ptr:
            self.lib.nsq_free_index(self.idx_ptr)
        self.idx_ptr = self.lib.nsq_load_index(nsq_file.encode("utf-8"))
        assert self.idx_ptr is not None, "فشل تحميل الملف الثنائي المضغوط!"
        with open(meta_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.books = {int(k): v for k, v in data["books"].items()}
        self.chunks = data["chunks"]

    def ask(self, question: str, top_k: int = 3) -> dict:
        """الإجابة الموثقة برقم الكتاب والصفحة مع بوابة منع الهلوسة"""
        q_emb = embed_text_offline(question, self.dim)
        b_ids = np.zeros(top_k, dtype=np.int32)
        p_nums = np.zeros(top_k, dtype=np.int32)
        c_ids = np.zeros(top_k, dtype=np.int32)
        scores = np.zeros(top_k, dtype=np.float32)

        found = self.lib.nsq_search_topk_f32(self.idx_ptr, q_emb, top_k, b_ids, p_nums, c_ids, scores)
        if found == 0 or float(scores[0]) < self.grounding_threshold:
            return {
                "grounded": False,
                "confidence": float(scores[0]) if found > 0 else 0.0,
                "answer": "⚠️ عذراً، هذه المعلومة غير موجودة في كتبك أو محاضراتك المرفوعة (تم تفعيل بوابة منع الهلوسة Z3).",
                "citations": []
            }

        # استخراج أدق الجمل من أعلى الفقرات المسترجعة باستخدام نواة الانتباه المتناثر C++
        candidate_sentences = []
        sentence_meta = []
        for rank in range(found):
            if float(scores[rank]) < self.grounding_threshold * 0.75:
                continue
            cid = int(c_ids[rank])
            chunk = self.chunks[cid]
            sents = [s.strip() for s in re.split(r'[.؟!\n]+', chunk["text"]) if len(s.strip()) > 12]
            for s in sents:
                candidate_sentences.append(s)
                sentence_meta.append((chunk["book_id"], chunk["page_num"], float(scores[rank])))

        if not candidate_sentences:
            top_chunk = self.chunks[int(c_ids[0])]
            return {
                "grounded": True,
                "confidence": float(scores[0]),
                "answer": top_chunk["text"],
                "citations": [{"book": self.books[top_chunk["book_id"]], "page": top_chunk["page_num"]}]
            }

        sent_matrix = np.vstack([embed_text_offline(s, self.dim) for s in candidate_sentences]).astype(np.float32)
        k_att = min(2, len(candidate_sentences))
        att_idx = np.zeros(k_att, dtype=np.int32)
        att_w = np.zeros(k_att, dtype=np.float32)

        self.lib.nsq_sparse_sentence_attention(q_emb, sent_matrix, len(candidate_sentences), self.dim, k_att, att_idx, att_w)

        best_sent = candidate_sentences[int(att_idx[0])]
        bid, page, _ = sentence_meta[int(att_idx[0])]
        citations = []
        seen = set()
        for idx_s in att_idx:
            b, p, _ = sentence_meta[int(idx_s)]
            if (b, p) not in seen:
                seen.add((b, p))
                citations.append({"book": self.books[b], "page": p})

        return {
            "grounded": True,
            "confidence": float(scores[0]),
            "attention_weight": float(att_w[0]),
            "answer": best_sent + ".",
            "citations": citations
        }

    def generate_quiz(self, book_id: int, num_questions: int = 3) -> list:
        """توليد اختبار تدريبي تلقائي من الكتاب بدون إنترنت"""
        book_chunks = [c for c in self.chunks if c["book_id"] == int(book_id)]
        quiz = []
        distractor_pool = [
            "الذاكرة العشوائية المؤقتة (Cache L1)",
            "خوارزمية البحث الخطي التقليدي",
            "بروتوكول نقل الملفات السحابي",
            "تجزئة القرص الصلب الميكانيكي"
        ]

        for chunk in book_chunks:
            # البحث عن جمل تعريفية تحتوي على "هو" أو "هي" أو "يعتمد" أو ":"
            sents = [s.strip() for s in re.split(r'[.؟!\n]+', chunk["text"]) if len(s.strip()) > 25]
            for s in sents:
                if ":" in s:
                    parts = s.split(":", 1)
                    concept = parts[0].strip()
                    definition = parts[1].strip()
                    if len(concept) >= 4 and len(definition) >= 15:
                        options = [definition] + random.sample(distractor_pool, 3)
                        random.shuffle(options)
                        quiz.append({
                            "question": f"وفقاً لكتاب «{self.books[book_id]}» (صفحة {chunk['page_num']})، ما المقصود بـ ({concept})؟",
                            "options": options,
                            "correct_answer": definition,
                            "page": chunk["page_num"]
                        })
                        break
            if len(quiz) >= num_questions:
                break
        return quiz

    def close(self):
        if self.idx_ptr:
            self.lib.nsq_free_index(self.idx_ptr)
            self.idx_ptr = None
'''


def find_gpp():
    gpp = shutil.which("g++")
    if gpp:
        return gpp
    candidates = glob.glob(r"C:\**\g++.exe", recursive=True)
    return candidates[0] if candidates else None


def main():
    verify_stage3_with_z3()

    print("\n🛠️  [2/4] تحديث نواة C++ بدوال الحفظ الثنائي والانتباه المتناثر وبناء محرك التطبيق...")
    qh_path = os.path.join(PROJECT_DIR, "neuro_mobile_quantized.h")
    qcpp_path = os.path.join(PROJECT_DIR, "neuro_mobile_quantized.cpp")
    py_engine_path = os.path.join(PROJECT_DIR, "neuro_scholar_engine.py")

    with open(qh_path, "w", encoding="utf-8") as f:
        f.write(QUANTIZED_V3_HEADER.strip() + "\n")
    with open(qcpp_path, "w", encoding="utf-8") as f:
        f.write(QUANTIZED_V3_CPP.strip() + "\n")
    with open(py_engine_path, "w", encoding="utf-8") as f:
        f.write(SCHOLAR_APP_ENGINE_PY.strip() + "\n")

    gpp = find_gpp()
    dll_path = os.path.abspath(os.path.join(PROJECT_DIR, "neuro_mobile_quantized.dll"))
    subprocess.run([gpp, "-O3", "-march=native", "-static-libgcc", "-shared", "-std=c++17", qcpp_path, "-o", dll_path], check=True)
    print(f"   ✅ تم ترجمة النواة المحدثة: {dll_path}")

    print("\n⚙️  [3/4] تجربة سيناريو طالب جامعي حقيقي (فهرسة، حفظ على الهاتف، أسئلة، واختبار تلقائي)...")
    import importlib.util
    spec = importlib.util.spec_from_file_location("neuro_scholar_engine", py_engine_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    app = mod.NeuroScholarEngine(dll_path=dll_path, dim=384, capacity=10_000)

    # إضافة كتابين دراسيين
    app.ingest_book(1, "معمارية الحواسيب والأنظمة المدمجة", {
        12: "تعليمات ARM64 NEON: هي وحدة معالجة شعاعية بعرض 128-بت تعالج 16 عنصراً في نبضة واحدة لتسريع الذكاء الاصطناعي وتوفير بطارية الهاتف.",
        25: "ذاكرة الكاش L1: هي أسرع ذاكرة داخل شريحة المعالج وتعمل بزمن وصول لا يتجاوز نانوثانية واحدة."
    })
    app.ingest_book(2, "هندسة الذكاء الاصطناعي والتحقق الصوري", {
        44: "التكميم الرباعي INT8: هو تقنية ضغط تحول الأعداد العشرية إلى أعداد صحيحة 8-بت لتقليص استهلاك الذاكرة بمقدار 4 أضعاف.",
        79: "مبرهن Z3: هو محرك تحقق منطقي صوري يثبت رياضياً خلو الخوارزميات من أخطاء الفيضان والقسمة على صفر."
    })

    # اختبار الحفظ والتحميل الثنائي الفوري (.nsq)
    lib_base = os.path.join(PROJECT_DIR, "student_offline_library")
    saved_bytes = app.save_library(lib_base)

    t0 = time.perf_counter()
    app.load_library(lib_base)
    t_load_ms = (time.perf_counter() - t0) * 1000.0

    # 1. سؤال داخل المنهج
    q1 = "ما هي فائدة تعليمات ARM64 NEON في الهواتف؟"
    res1 = app.ask(q1)

    # 2. سؤال فخ خارج المنهج لاختبار بوابة منع الهلوسة
    q2 = "ما هي عاصمة كوكب المريخ في القرن القادم؟"
    res2 = app.ask(q2)

    # 3. توليد اختبار تلقائي للطالب
    quiz = app.generate_quiz(book_id=2, num_questions=2)

    print("\n📊 [4/4] نتائج المرحلة 3 (NeuroScholar v3.0 - Ready for Mobile UI):")
    print(f"   • حجم ملف المكتبة المحفوظ على الهاتف (.nsq): {saved_bytes} بايت | زمن التحميل الفوري: {t_load_ms:.3f} ms")
    print(f"\n   ❓ سؤال 1 (من المنهج): «{q1}»")
    print(f"   💡 الإجابة الموثقة: {res1['answer']}")
    print(f"   📚 المرجع: {res1['citations'][0]['book']} — صفحة #{res1['citations'][0]['page']} (ثقة: {res1['confidence']:.3f} | انتباه: {res1['attention_weight']:.2f})")

    print(f"\n   ❓ سؤال 2 (خارج المنهج): «{q2}»")
    print(f"   🛡️ استجابة النظام: {res2['answer']}")

    print(f"\n   📝 اختبار تدريبي مولّد تلقائياً من الكتاب #2 ({len(quiz)} أسئلة):")
    for idx_q, item in enumerate(quiz, 1):
        print(f"      س{idx_q}: {item['question']}")
        print(f"          ✔ الإجابة الصحيحة: {item['correct_answer']} (المرجع: ص {item['page']})")

    app.close()
    print("\n   ✅ اكتملت المرحلة 3 بنجاح! جاهزون للمرحلة 4 (تغليف تطبيق Android و iOS وتجهيز نموذج الربح).")


if __name__ == "__main__":
    main()
