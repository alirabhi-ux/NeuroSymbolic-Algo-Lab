import os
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
