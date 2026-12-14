import 'dart:convert';
import 'dart:ffi';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';
import 'package:ffi/ffi.dart';

// تواقيع دوال C++ ARM64 NEON
typedef _CreateIndexC = Pointer<Void> Function(Int32 dim, Int32 capacity);
typedef _CreateIndexDart = Pointer<Void> Function(int dim, int capacity);

typedef _AddChunkC = Int32 Function(
    Pointer<Void> idx, Int32 bookId, Int32 pageNum, Int32 chunkId, Pointer<Float> emb);
typedef _AddChunkDart = int Function(
    Pointer<Void> idx, int bookId, int pageNum, int chunkId, Pointer<Float> emb);

typedef _SearchTopKC = Int32 Function(
    Pointer<Void> idx,
    Pointer<Float> query,
    Int32 k,
    Pointer<Int32> outBooks,
    Pointer<Int32> outPages,
    Pointer<Int32> outChunks,
    Pointer<Float> outScores);
typedef _SearchTopKDart = int Function(
    Pointer<Void> idx,
    Pointer<Float> query,
    int k,
    Pointer<Int32> outBooks,
    Pointer<Int32> outPages,
    Pointer<Int32> outChunks,
    Pointer<Float> outScores);

typedef _SaveIndexC = Int32 Function(Pointer<Void> idx, Pointer<Utf8> path);
typedef _SaveIndexDart = int Function(Pointer<Void> idx, Pointer<Utf8> path);

typedef _LoadIndexC = Pointer<Void> Function(Pointer<Utf8> path);
typedef _LoadIndexDart = Pointer<Void> Function(Pointer<Utf8> path);

typedef _MemoryBytesC = Size Function(Pointer<Void> idx);
typedef _MemoryBytesDart = int Function(Pointer<Void> idx);

typedef _FreeIndexC = Void Function(Pointer<Void> idx);
typedef _FreeIndexDart = void Function(Pointer<Void> idx);

class StudyCitation {
  final String bookTitle;
  final int pageNumber;
  final double score;
  final String excerpt;

  StudyCitation({
    required this.bookTitle,
    required this.pageNumber,
    required this.score,
    required this.excerpt,
  });
}

class StudyAnswer {
  final bool isGrounded;
  final String answerText;
  final double confidence;
  final List<StudyCitation> citations;

  StudyAnswer({
    required this.isGrounded,
    required this.answerText,
    required this.confidence,
    required this.citations,
  });
}

class NeuroScholarNativeBridge {
  static const int embeddingDim = 384;
  static const double groundingThreshold = 0.22;

  late final DynamicLibrary _lib;
  late final _CreateIndexDart _createIndex;
  late final _AddChunkDart _addChunk;
  late final _SearchTopKDart _searchTopK;
  late final _SaveIndexDart _saveIndex;
  late final _LoadIndexDart _loadIndex;
  late final _MemoryBytesDart _memoryBytes;
  late final _FreeIndexDart _freeIndex;

  Pointer<Void> _idxPtr = nullptr;
  final Map<int, String> bookTitles = {};
  final List> chunks = [];

  NeuroScholarNativeBridge() {
    _lib = _openNativeLibrary();
    _createIndex = _lib.lookupFunction<_CreateIndexC, _CreateIndexDart>('nsq_create_index');
    _addChunk = _lib.lookupFunction<_AddChunkC, _AddChunkDart>('nsq_add_chunk_f32');
    _searchTopK = _lib.lookupFunction<_SearchTopKC, _SearchTopKDart>('nsq_search_topk_f32');
    _saveIndex = _lib.lookupFunction<_SaveIndexC, _SaveIndexDart>('nsq_save_index');
    _loadIndex = _lib.lookupFunction<_LoadIndexC, _LoadIndexDart>('nsq_load_index');
    _memoryBytes = _lib.lookupFunction<_MemoryBytesC, _MemoryBytesDart>('nsq_memory_bytes');
    _freeIndex = _lib.lookupFunction<_FreeIndexC, _FreeIndexDart>('nsq_free_index');

    _idxPtr = _createIndex(embeddingDim, 100000);
  }

  DynamicLibrary _openNativeLibrary() {
    if (Platform.isAndroid) {
      return DynamicLibrary.open('libneuro_mobile_quantized.so');
    } else if (Platform.isIOS) {
      return DynamicLibrary.process();
    } else if (Platform.isWindows) {
      return DynamicLibrary.open('neuro_mobile_quantized.dll');
    }
    return DynamicLibrary.open('libneuro_mobile_quantized.so');
  }

  Float32List embedTextOffline(String text) {
    final vec = Float32List(embeddingDim);
    final cleaned = text.toLowerCase().replaceAll(RegExp(r'[^\p{L}\p{N}\s]', unicode: true), ' ');
    final words = cleaned.split(RegExp(r'\s+')).where((w) => w.length >= 2).toList();

    final tokens = <String>[...words];
    for (int i = 0; i < words.length - 1; i++) {
      tokens.add('${words[i]}_${words[i + 1]}');
    }
    for (final w in words) {
      if (w.length >= 4) {
        for (int j = 0; j <= w.length - 3; j++) {
          tokens.add(w.substring(j, j + 3));
        }
      }
    }

    for (final tok in tokens) {
      int hash = 2166136261;
      for (final byte in utf8.encode(tok)) {
        hash ^= byte;
        hash = (hash * 16777619) & 0xFFFFFFFF;
      }
      final idx = hash % embeddingDim;
      final sign = ((hash >> 16) & 1) == 1 ? 1.0 : -1.0;
      vec[idx] += sign;
    }

    double sumSq = 0.0;
    for (int i = 0; i < embeddingDim; i++) {
      sumSq += vec[i] * vec[i];
    }
    if (sumSq > 1e-12) {
      final inv = 1.0 / math.sqrt(sumSq);
      for (int i = 0; i < embeddingDim; i++) {
        vec[i] *= inv;
      }
    }
    return vec;
  }

  void addBook(int bookId, String title, Map<int, String> pages) {
    bookTitles[bookId] = title;
    final ptr = calloc<Float>(embeddingDim);
    try {
      pages.forEach((pageNum, content) {
        final paragraphs = content
            .split('\n')
            .map((e) => e.trim())
            .where((e) => e.length > 10)
            .toList();
        for (final para in paragraphs) {
          final emb = embedTextOffline(para);
          ptr.asTypedList(embeddingDim).setAll(0, emb);
          final cid = chunks.length;
          _addChunk(_idxPtr, bookId, pageNum, cid, ptr);
          chunks.add({'book_id': bookId, 'page_num': pageNum, 'text': para});
        }
      });
    } finally {
      calloc.free(ptr);
    }
  }

  StudyAnswer askQuestion(String question, {int topK = 3}) {
    if (chunks.isEmpty) {
      return StudyAnswer(
        isGrounded: false,
        answerText: 'يرجى إضافة كتاب أو ملخص دراسي أولاً للبدء.',
        confidence: 0.0,
        citations: [],
      );
    }

    final qEmb = embedTextOffline(question);
    final qPtr = calloc<Float>(embeddingDim);
    final outBooks = calloc<Int32>(topK);
    final outPages = calloc<Int32>(topK);
    final outChunks = calloc<Int32>(topK);
    final outScores = calloc<Float>(topK);

    try {
      qPtr.asTypedList(embeddingDim).setAll(0, qEmb);
      final found = _searchTopK(_idxPtr, qPtr, topK, outBooks, outPages, outChunks, outScores);

      if (found == 0 || outScores[0] < groundingThreshold) {
        return StudyAnswer(
          isGrounded: false,
          answerText:
              '⚠️ هذه المعلومة غير واردة في كتبك المحفوظة على الهاتف (بوابة منع الهلوسة Z3 نشطة).',
          confidence: found > 0 ? outScores[0] : 0.0,
          citations: [],
        );
      }

      final citations = <StudyCitation>[];
      for (int i = 0; i < found; i++) {
        if (outScores[i] >= groundingThreshold * 0.75) {
          final cid = outChunks[i];
          final bId = outBooks[i];
          citations.add(StudyCitation(
            bookTitle: bookTitles[bId] ?? 'كتاب #$bId',
            pageNumber: outPages[i],
            score: outScores[i],
            excerpt: chunks[cid]['text'] as String,
          ));
        }
      }

      return StudyAnswer(
        isGrounded: true,
        answerText: citations.first.excerpt,
        confidence: citations.first.score,
        citations: citations,
      );
    } finally {
      calloc.free(qPtr);
      calloc.free(outBooks);
      calloc.free(outPages);
      calloc.free(outChunks);
      calloc.free(outScores);
    }
  }

  int get compressedMemoryBytes => _idxPtr == nullptr ? 0 : _memoryBytes(_idxPtr);

  void dispose() {
    if (_idxPtr != nullptr) {
      _freeIndex(_idxPtr);
      _idxPtr = nullptr;
    }
  }
}
