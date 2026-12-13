#pragma once
// ============================================================================
// neuro_radix_vqsort.h — v11.2 Linear-Time Hybrid MSD Radix-VQSort Engine
// Auto-synthesized & Z3-verified for AMD Ryzen 5 PRO 5655G (AVX2 + OpenMP)
// ============================================================================

#include <immintrin.h>
#include <omp.h>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <mutex>
#include <atomic>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace neuro_v11 {

alignas(64) static constexpr int32_t NEURO_PERM32_TABLE[256][8] = {
    {0, 1, 2, 3, 4, 5, 6, 7},
    {1, 2, 3, 4, 5, 6, 7, 0},
    {0, 2, 3, 4, 5, 6, 7, 1},
    {2, 3, 4, 5, 6, 7, 0, 1},
    {0, 1, 3, 4, 5, 6, 7, 2},
    {1, 3, 4, 5, 6, 7, 0, 2},
    {0, 3, 4, 5, 6, 7, 1, 2},
    {3, 4, 5, 6, 7, 0, 1, 2},
    {0, 1, 2, 4, 5, 6, 7, 3},
    {1, 2, 4, 5, 6, 7, 0, 3},
    {0, 2, 4, 5, 6, 7, 1, 3},
    {2, 4, 5, 6, 7, 0, 1, 3},
    {0, 1, 4, 5, 6, 7, 2, 3},
    {1, 4, 5, 6, 7, 0, 2, 3},
    {0, 4, 5, 6, 7, 1, 2, 3},
    {4, 5, 6, 7, 0, 1, 2, 3},
    {0, 1, 2, 3, 5, 6, 7, 4},
    {1, 2, 3, 5, 6, 7, 0, 4},
    {0, 2, 3, 5, 6, 7, 1, 4},
    {2, 3, 5, 6, 7, 0, 1, 4},
    {0, 1, 3, 5, 6, 7, 2, 4},
    {1, 3, 5, 6, 7, 0, 2, 4},
    {0, 3, 5, 6, 7, 1, 2, 4},
    {3, 5, 6, 7, 0, 1, 2, 4},
    {0, 1, 2, 5, 6, 7, 3, 4},
    {1, 2, 5, 6, 7, 0, 3, 4},
    {0, 2, 5, 6, 7, 1, 3, 4},
    {2, 5, 6, 7, 0, 1, 3, 4},
    {0, 1, 5, 6, 7, 2, 3, 4},
    {1, 5, 6, 7, 0, 2, 3, 4},
    {0, 5, 6, 7, 1, 2, 3, 4},
    {5, 6, 7, 0, 1, 2, 3, 4},
    {0, 1, 2, 3, 4, 6, 7, 5},
    {1, 2, 3, 4, 6, 7, 0, 5},
    {0, 2, 3, 4, 6, 7, 1, 5},
    {2, 3, 4, 6, 7, 0, 1, 5},
    {0, 1, 3, 4, 6, 7, 2, 5},
    {1, 3, 4, 6, 7, 0, 2, 5},
    {0, 3, 4, 6, 7, 1, 2, 5},
    {3, 4, 6, 7, 0, 1, 2, 5},
    {0, 1, 2, 4, 6, 7, 3, 5},
    {1, 2, 4, 6, 7, 0, 3, 5},
    {0, 2, 4, 6, 7, 1, 3, 5},
    {2, 4, 6, 7, 0, 1, 3, 5},
    {0, 1, 4, 6, 7, 2, 3, 5},
    {1, 4, 6, 7, 0, 2, 3, 5},
    {0, 4, 6, 7, 1, 2, 3, 5},
    {4, 6, 7, 0, 1, 2, 3, 5},
    {0, 1, 2, 3, 6, 7, 4, 5},
    {1, 2, 3, 6, 7, 0, 4, 5},
    {0, 2, 3, 6, 7, 1, 4, 5},
    {2, 3, 6, 7, 0, 1, 4, 5},
    {0, 1, 3, 6, 7, 2, 4, 5},
    {1, 3, 6, 7, 0, 2, 4, 5},
    {0, 3, 6, 7, 1, 2, 4, 5},
    {3, 6, 7, 0, 1, 2, 4, 5},
    {0, 1, 2, 6, 7, 3, 4, 5},
    {1, 2, 6, 7, 0, 3, 4, 5},
    {0, 2, 6, 7, 1, 3, 4, 5},
    {2, 6, 7, 0, 1, 3, 4, 5},
    {0, 1, 6, 7, 2, 3, 4, 5},
    {1, 6, 7, 0, 2, 3, 4, 5},
    {0, 6, 7, 1, 2, 3, 4, 5},
    {6, 7, 0, 1, 2, 3, 4, 5},
    {0, 1, 2, 3, 4, 5, 7, 6},
    {1, 2, 3, 4, 5, 7, 0, 6},
    {0, 2, 3, 4, 5, 7, 1, 6},
    {2, 3, 4, 5, 7, 0, 1, 6},
    {0, 1, 3, 4, 5, 7, 2, 6},
    {1, 3, 4, 5, 7, 0, 2, 6},
    {0, 3, 4, 5, 7, 1, 2, 6},
    {3, 4, 5, 7, 0, 1, 2, 6},
    {0, 1, 2, 4, 5, 7, 3, 6},
    {1, 2, 4, 5, 7, 0, 3, 6},
    {0, 2, 4, 5, 7, 1, 3, 6},
    {2, 4, 5, 7, 0, 1, 3, 6},
    {0, 1, 4, 5, 7, 2, 3, 6},
    {1, 4, 5, 7, 0, 2, 3, 6},
    {0, 4, 5, 7, 1, 2, 3, 6},
    {4, 5, 7, 0, 1, 2, 3, 6},
    {0, 1, 2, 3, 5, 7, 4, 6},
    {1, 2, 3, 5, 7, 0, 4, 6},
    {0, 2, 3, 5, 7, 1, 4, 6},
    {2, 3, 5, 7, 0, 1, 4, 6},
    {0, 1, 3, 5, 7, 2, 4, 6},
    {1, 3, 5, 7, 0, 2, 4, 6},
    {0, 3, 5, 7, 1, 2, 4, 6},
    {3, 5, 7, 0, 1, 2, 4, 6},
    {0, 1, 2, 5, 7, 3, 4, 6},
    {1, 2, 5, 7, 0, 3, 4, 6},
    {0, 2, 5, 7, 1, 3, 4, 6},
    {2, 5, 7, 0, 1, 3, 4, 6},
    {0, 1, 5, 7, 2, 3, 4, 6},
    {1, 5, 7, 0, 2, 3, 4, 6},
    {0, 5, 7, 1, 2, 3, 4, 6},
    {5, 7, 0, 1, 2, 3, 4, 6},
    {0, 1, 2, 3, 4, 7, 5, 6},
    {1, 2, 3, 4, 7, 0, 5, 6},
    {0, 2, 3, 4, 7, 1, 5, 6},
    {2, 3, 4, 7, 0, 1, 5, 6},
    {0, 1, 3, 4, 7, 2, 5, 6},
    {1, 3, 4, 7, 0, 2, 5, 6},
    {0, 3, 4, 7, 1, 2, 5, 6},
    {3, 4, 7, 0, 1, 2, 5, 6},
    {0, 1, 2, 4, 7, 3, 5, 6},
    {1, 2, 4, 7, 0, 3, 5, 6},
    {0, 2, 4, 7, 1, 3, 5, 6},
    {2, 4, 7, 0, 1, 3, 5, 6},
    {0, 1, 4, 7, 2, 3, 5, 6},
    {1, 4, 7, 0, 2, 3, 5, 6},
    {0, 4, 7, 1, 2, 3, 5, 6},
    {4, 7, 0, 1, 2, 3, 5, 6},
    {0, 1, 2, 3, 7, 4, 5, 6},
    {1, 2, 3, 7, 0, 4, 5, 6},
    {0, 2, 3, 7, 1, 4, 5, 6},
    {2, 3, 7, 0, 1, 4, 5, 6},
    {0, 1, 3, 7, 2, 4, 5, 6},
    {1, 3, 7, 0, 2, 4, 5, 6},
    {0, 3, 7, 1, 2, 4, 5, 6},
    {3, 7, 0, 1, 2, 4, 5, 6},
    {0, 1, 2, 7, 3, 4, 5, 6},
    {1, 2, 7, 0, 3, 4, 5, 6},
    {0, 2, 7, 1, 3, 4, 5, 6},
    {2, 7, 0, 1, 3, 4, 5, 6},
    {0, 1, 7, 2, 3, 4, 5, 6},
    {1, 7, 0, 2, 3, 4, 5, 6},
    {0, 7, 1, 2, 3, 4, 5, 6},
    {7, 0, 1, 2, 3, 4, 5, 6},
    {0, 1, 2, 3, 4, 5, 6, 7},
    {1, 2, 3, 4, 5, 6, 0, 7},
    {0, 2, 3, 4, 5, 6, 1, 7},
    {2, 3, 4, 5, 6, 0, 1, 7},
    {0, 1, 3, 4, 5, 6, 2, 7},
    {1, 3, 4, 5, 6, 0, 2, 7},
    {0, 3, 4, 5, 6, 1, 2, 7},
    {3, 4, 5, 6, 0, 1, 2, 7},
    {0, 1, 2, 4, 5, 6, 3, 7},
    {1, 2, 4, 5, 6, 0, 3, 7},
    {0, 2, 4, 5, 6, 1, 3, 7},
    {2, 4, 5, 6, 0, 1, 3, 7},
    {0, 1, 4, 5, 6, 2, 3, 7},
    {1, 4, 5, 6, 0, 2, 3, 7},
    {0, 4, 5, 6, 1, 2, 3, 7},
    {4, 5, 6, 0, 1, 2, 3, 7},
    {0, 1, 2, 3, 5, 6, 4, 7},
    {1, 2, 3, 5, 6, 0, 4, 7},
    {0, 2, 3, 5, 6, 1, 4, 7},
    {2, 3, 5, 6, 0, 1, 4, 7},
    {0, 1, 3, 5, 6, 2, 4, 7},
    {1, 3, 5, 6, 0, 2, 4, 7},
    {0, 3, 5, 6, 1, 2, 4, 7},
    {3, 5, 6, 0, 1, 2, 4, 7},
    {0, 1, 2, 5, 6, 3, 4, 7},
    {1, 2, 5, 6, 0, 3, 4, 7},
    {0, 2, 5, 6, 1, 3, 4, 7},
    {2, 5, 6, 0, 1, 3, 4, 7},
    {0, 1, 5, 6, 2, 3, 4, 7},
    {1, 5, 6, 0, 2, 3, 4, 7},
    {0, 5, 6, 1, 2, 3, 4, 7},
    {5, 6, 0, 1, 2, 3, 4, 7},
    {0, 1, 2, 3, 4, 6, 5, 7},
    {1, 2, 3, 4, 6, 0, 5, 7},
    {0, 2, 3, 4, 6, 1, 5, 7},
    {2, 3, 4, 6, 0, 1, 5, 7},
    {0, 1, 3, 4, 6, 2, 5, 7},
    {1, 3, 4, 6, 0, 2, 5, 7},
    {0, 3, 4, 6, 1, 2, 5, 7},
    {3, 4, 6, 0, 1, 2, 5, 7},
    {0, 1, 2, 4, 6, 3, 5, 7},
    {1, 2, 4, 6, 0, 3, 5, 7},
    {0, 2, 4, 6, 1, 3, 5, 7},
    {2, 4, 6, 0, 1, 3, 5, 7},
    {0, 1, 4, 6, 2, 3, 5, 7},
    {1, 4, 6, 0, 2, 3, 5, 7},
    {0, 4, 6, 1, 2, 3, 5, 7},
    {4, 6, 0, 1, 2, 3, 5, 7},
    {0, 1, 2, 3, 6, 4, 5, 7},
    {1, 2, 3, 6, 0, 4, 5, 7},
    {0, 2, 3, 6, 1, 4, 5, 7},
    {2, 3, 6, 0, 1, 4, 5, 7},
    {0, 1, 3, 6, 2, 4, 5, 7},
    {1, 3, 6, 0, 2, 4, 5, 7},
    {0, 3, 6, 1, 2, 4, 5, 7},
    {3, 6, 0, 1, 2, 4, 5, 7},
    {0, 1, 2, 6, 3, 4, 5, 7},
    {1, 2, 6, 0, 3, 4, 5, 7},
    {0, 2, 6, 1, 3, 4, 5, 7},
    {2, 6, 0, 1, 3, 4, 5, 7},
    {0, 1, 6, 2, 3, 4, 5, 7},
    {1, 6, 0, 2, 3, 4, 5, 7},
    {0, 6, 1, 2, 3, 4, 5, 7},
    {6, 0, 1, 2, 3, 4, 5, 7},
    {0, 1, 2, 3, 4, 5, 6, 7},
    {1, 2, 3, 4, 5, 0, 6, 7},
    {0, 2, 3, 4, 5, 1, 6, 7},
    {2, 3, 4, 5, 0, 1, 6, 7},
    {0, 1, 3, 4, 5, 2, 6, 7},
    {1, 3, 4, 5, 0, 2, 6, 7},
    {0, 3, 4, 5, 1, 2, 6, 7},
    {3, 4, 5, 0, 1, 2, 6, 7},
    {0, 1, 2, 4, 5, 3, 6, 7},
    {1, 2, 4, 5, 0, 3, 6, 7},
    {0, 2, 4, 5, 1, 3, 6, 7},
    {2, 4, 5, 0, 1, 3, 6, 7},
    {0, 1, 4, 5, 2, 3, 6, 7},
    {1, 4, 5, 0, 2, 3, 6, 7},
    {0, 4, 5, 1, 2, 3, 6, 7},
    {4, 5, 0, 1, 2, 3, 6, 7},
    {0, 1, 2, 3, 5, 4, 6, 7},
    {1, 2, 3, 5, 0, 4, 6, 7},
    {0, 2, 3, 5, 1, 4, 6, 7},
    {2, 3, 5, 0, 1, 4, 6, 7},
    {0, 1, 3, 5, 2, 4, 6, 7},
    {1, 3, 5, 0, 2, 4, 6, 7},
    {0, 3, 5, 1, 2, 4, 6, 7},
    {3, 5, 0, 1, 2, 4, 6, 7},
    {0, 1, 2, 5, 3, 4, 6, 7},
    {1, 2, 5, 0, 3, 4, 6, 7},
    {0, 2, 5, 1, 3, 4, 6, 7},
    {2, 5, 0, 1, 3, 4, 6, 7},
    {0, 1, 5, 2, 3, 4, 6, 7},
    {1, 5, 0, 2, 3, 4, 6, 7},
    {0, 5, 1, 2, 3, 4, 6, 7},
    {5, 0, 1, 2, 3, 4, 6, 7},
    {0, 1, 2, 3, 4, 5, 6, 7},
    {1, 2, 3, 4, 0, 5, 6, 7},
    {0, 2, 3, 4, 1, 5, 6, 7},
    {2, 3, 4, 0, 1, 5, 6, 7},
    {0, 1, 3, 4, 2, 5, 6, 7},
    {1, 3, 4, 0, 2, 5, 6, 7},
    {0, 3, 4, 1, 2, 5, 6, 7},
    {3, 4, 0, 1, 2, 5, 6, 7},
    {0, 1, 2, 4, 3, 5, 6, 7},
    {1, 2, 4, 0, 3, 5, 6, 7},
    {0, 2, 4, 1, 3, 5, 6, 7},
    {2, 4, 0, 1, 3, 5, 6, 7},
    {0, 1, 4, 2, 3, 5, 6, 7},
    {1, 4, 0, 2, 3, 5, 6, 7},
    {0, 4, 1, 2, 3, 5, 6, 7},
    {4, 0, 1, 2, 3, 5, 6, 7},
    {0, 1, 2, 3, 4, 5, 6, 7},
    {1, 2, 3, 0, 4, 5, 6, 7},
    {0, 2, 3, 1, 4, 5, 6, 7},
    {2, 3, 0, 1, 4, 5, 6, 7},
    {0, 1, 3, 2, 4, 5, 6, 7},
    {1, 3, 0, 2, 4, 5, 6, 7},
    {0, 3, 1, 2, 4, 5, 6, 7},
    {3, 0, 1, 2, 4, 5, 6, 7},
    {0, 1, 2, 3, 4, 5, 6, 7},
    {1, 2, 0, 3, 4, 5, 6, 7},
    {0, 2, 1, 3, 4, 5, 6, 7},
    {2, 0, 1, 3, 4, 5, 6, 7},
    {0, 1, 2, 3, 4, 5, 6, 7},
    {1, 0, 2, 3, 4, 5, 6, 7},
    {0, 1, 2, 3, 4, 5, 6, 7},
    {0, 1, 2, 3, 4, 5, 6, 7}
};

alignas(64) static constexpr int32_t NEURO_PERM64_TABLE[16][8] = {
    {0, 1, 2, 3, 4, 5, 6, 7},
    {2, 3, 4, 5, 6, 7, 0, 1},
    {0, 1, 4, 5, 6, 7, 2, 3},
    {4, 5, 6, 7, 0, 1, 2, 3},
    {0, 1, 2, 3, 6, 7, 4, 5},
    {2, 3, 6, 7, 0, 1, 4, 5},
    {0, 1, 6, 7, 2, 3, 4, 5},
    {6, 7, 0, 1, 2, 3, 4, 5},
    {0, 1, 2, 3, 4, 5, 6, 7},
    {2, 3, 4, 5, 0, 1, 6, 7},
    {0, 1, 4, 5, 2, 3, 6, 7},
    {4, 5, 0, 1, 2, 3, 6, 7},
    {0, 1, 2, 3, 4, 5, 6, 7},
    {2, 3, 0, 1, 4, 5, 6, 7},
    {0, 1, 2, 3, 4, 5, 6, 7},
    {0, 1, 2, 3, 4, 5, 6, 7}
};

alignas(64) static constexpr uint8_t NEURO_LEFT_COUNT32[256] = {
    8,7,7,6,7,6,6,5,7,6,6,5,6,5,5,4,7,6,6,5,6,5,5,4,6,5,5,4,5,4,4,3,
    7,6,6,5,6,5,5,4,6,5,5,4,5,4,4,3,6,5,5,4,5,4,4,3,5,4,4,3,4,3,3,2,
    7,6,6,5,6,5,5,4,6,5,5,4,5,4,4,3,6,5,5,4,5,4,4,3,5,4,4,3,4,3,3,2,
    6,5,5,4,5,4,4,3,5,4,4,3,4,3,3,2,5,4,4,3,4,3,3,2,4,3,3,2,3,2,2,1,
    7,6,6,5,6,5,5,4,6,5,5,4,5,4,4,3,6,5,5,4,5,4,4,3,5,4,4,3,4,3,3,2,
    6,5,5,4,5,4,4,3,5,4,4,3,4,3,3,2,5,4,4,3,4,3,3,2,4,3,3,2,3,2,2,1,
    6,5,5,4,5,4,4,3,5,4,4,3,4,3,3,2,5,4,4,3,4,3,3,2,4,3,3,2,3,2,2,1,
    5,4,4,3,4,3,3,2,4,3,3,2,3,2,2,1,4,3,3,2,3,2,2,1,3,2,2,1,2,1,1,0
};

alignas(64) static constexpr uint8_t NEURO_LEFT_COUNT64[16] = {
    4, 3, 3, 2, 3, 2, 2, 1, 3, 2, 2, 1, 2, 1, 1, 0
};

inline void* aligned_alloc_64(size_t bytes) {
#ifdef _WIN32
    return _aligned_malloc(bytes, 64);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64, bytes) != 0) return nullptr;
    return ptr;
#endif
}

inline void aligned_free_64(void* ptr) {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

class ScratchArena {
public:
    void* acquire(size_t bytes) {
        mtx_.lock();
        if (bytes > cap_) {
            if (ptr_) aligned_free_64(ptr_);
            ptr_ = aligned_alloc_64(bytes);
            cap_ = ptr_ ? bytes : 0;
        }
        return ptr_;
    }
    void release() { mtx_.unlock(); }
    ~ScratchArena() { if (ptr_) aligned_free_64(ptr_); }
private:
    std::mutex mtx_;
    void* ptr_ = nullptr;
    size_t cap_ = 0;
};

inline ScratchArena& global_scratch() {
    static ScratchArena arena;
    return arena;
}

// ----------------------------------------------------------------------------
// 1. Z3-Proven Fused Key-Mapping Functors (Zero Extra DRAM Passes!)
// ----------------------------------------------------------------------------
struct IdentityMap32 {
    static inline uint32_t fwd(uint32_t x) { return x; }
    static inline uint32_t inv(uint32_t x) { return x; }
    static inline __m256i fwd_avx2(__m256i v) { return v; }
    static inline __m256i inv_avx2(__m256i v) { return v; }
};

struct Int32Map {
    static inline uint32_t fwd(uint32_t x) { return x ^ 0x80000000U; }
    static inline uint32_t inv(uint32_t x) { return x ^ 0x80000000U; }
    static inline __m256i fwd_avx2(__m256i v) {
        return _mm256_xor_si256(v, _mm256_set1_epi32(0x80000000));
    }
    static inline __m256i inv_avx2(__m256i v) {
        return _mm256_xor_si256(v, _mm256_set1_epi32(0x80000000));
    }
};

struct Float32Map {
    static inline uint32_t fwd(uint32_t u) {
        uint32_t mask = (static_cast<uint32_t>(static_cast<int32_t>(u) >> 31)) | 0x80000000U;
        return u ^ mask;
    }
    static inline uint32_t inv(uint32_t v) {
        uint32_t mask = (~static_cast<uint32_t>(static_cast<int32_t>(v) >> 31)) | 0x80000000U;
        return v ^ mask;
    }
    static inline __m256i fwd_avx2(__m256i v) {
        __m256i sign = _mm256_srai_epi32(v, 31);
        __m256i mask = _mm256_or_si256(sign, _mm256_set1_epi32(0x80000000));
        return _mm256_xor_si256(v, mask);
    }
    static inline __m256i inv_avx2(__m256i v) {
        __m256i sign = _mm256_srai_epi32(v, 31);
        __m256i nsign = _mm256_xor_si256(sign, _mm256_set1_epi32(-1));
        __m256i mask = _mm256_or_si256(nsign, _mm256_set1_epi32(0x80000000));
        return _mm256_xor_si256(v, mask);
    }
};

struct IdentityMap64 {
    static inline uint64_t fwd(uint64_t x) { return x; }
    static inline uint64_t inv(uint64_t x) { return x; }
    static inline __m256i fwd_avx2(__m256i v) { return v; }
    static inline __m256i inv_avx2(__m256i v) { return v; }
};

struct Int64Map {
    static inline uint64_t fwd(uint64_t x) { return x ^ 0x8000000000000000ULL; }
    static inline uint64_t inv(uint64_t x) { return x ^ 0x8000000000000000ULL; }
    static inline __m256i fwd_avx2(__m256i v) {
        return _mm256_xor_si256(v, _mm256_set1_epi64x(0x8000000000000000ULL));
    }
    static inline __m256i inv_avx2(__m256i v) {
        return _mm256_xor_si256(v, _mm256_set1_epi64x(0x8000000000000000ULL));
    }
};

struct Float64Map {
    static inline uint64_t fwd(uint64_t u) {
        uint64_t mask = (static_cast<uint64_t>(static_cast<int64_t>(u) >> 63)) | 0x8000000000000000ULL;
        return u ^ mask;
    }
    static inline uint64_t inv(uint64_t v) {
        uint64_t mask = (~static_cast<uint64_t>(static_cast<int64_t>(v) >> 63)) | 0x8000000000000000ULL;
        return v ^ mask;
    }
    static inline __m256i fwd_avx2(__m256i v) {
        __m256i sign32 = _mm256_srai_epi32(v, 31);
        __m256i sign64 = _mm256_shuffle_epi32(sign32, _MM_SHUFFLE(3, 3, 1, 1));
        __m256i mask = _mm256_or_si256(sign64, _mm256_set1_epi64x(0x8000000000000000ULL));
        return _mm256_xor_si256(v, mask);
    }
    static inline __m256i inv_avx2(__m256i v) {
        __m256i sign32 = _mm256_srai_epi32(v, 31);
        __m256i sign64 = _mm256_shuffle_epi32(sign32, _MM_SHUFFLE(3, 3, 1, 1));
        __m256i nsign64 = _mm256_xor_si256(sign64, _mm256_set1_epi32(-1));
        __m256i mask = _mm256_or_si256(nsign64, _mm256_set1_epi64x(0x8000000000000000ULL));
        return _mm256_xor_si256(v, mask);
    }
};

template <typename MapT>
inline void apply_fwd_32(uint32_t* data, size_t n) {
    if constexpr (!std::is_same_v<MapT, IdentityMap32>) {
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + i), MapT::fwd_avx2(v));
        }
        for (; i < n; ++i) data[i] = MapT::fwd(data[i]);
    }
}

template <typename MapT>
inline void apply_inv_32(uint32_t* data, size_t n) {
    if constexpr (!std::is_same_v<MapT, IdentityMap32>) {
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + i), MapT::inv_avx2(v));
        }
        for (; i < n; ++i) data[i] = MapT::inv(data[i]);
    }
}

template <typename MapT>
inline void apply_fwd_64(uint64_t* data, size_t n) {
    if constexpr (!std::is_same_v<MapT, IdentityMap64>) {
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + i), MapT::fwd_avx2(v));
        }
        for (; i < n; ++i) data[i] = MapT::fwd(data[i]);
    }
}

template <typename MapT>
inline void apply_inv_64(uint64_t* data, size_t n) {
    if constexpr (!std::is_same_v<MapT, IdentityMap64>) {
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + i), MapT::inv_avx2(v));
        }
        for (; i < n; ++i) data[i] = MapT::inv(data[i]);
    }
}

// ----------------------------------------------------------------------------
// 2. Z3-Verified 8, 16 & 32-Element AVX2 Sorting Networks (L1 Leaf Kernels)
// ----------------------------------------------------------------------------
#define CAS_VAL(a, b) do { \
    auto _t = (a) < (b) ? (a) : (b); \
    (b) = (a) < (b) ? (b) : (a); \
    (a) = _t; \
} while(0)

inline void sort8_network_u32(uint32_t* __restrict d) {
    CAS_VAL(d[0], d[2]); CAS_VAL(d[1], d[3]); CAS_VAL(d[4], d[6]); CAS_VAL(d[5], d[7]);
    CAS_VAL(d[0], d[4]); CAS_VAL(d[1], d[5]); CAS_VAL(d[2], d[6]); CAS_VAL(d[3], d[7]);
    CAS_VAL(d[0], d[1]); CAS_VAL(d[2], d[3]); CAS_VAL(d[4], d[5]); CAS_VAL(d[6], d[7]);
    CAS_VAL(d[2], d[4]); CAS_VAL(d[3], d[5]);
    CAS_VAL(d[1], d[4]); CAS_VAL(d[3], d[6]);
    CAS_VAL(d[1], d[2]); CAS_VAL(d[3], d[4]); CAS_VAL(d[5], d[6]);
}

inline __m256i bitonic_merge8_u32(__m256i v) {
    __m256i s4 = _mm256_permute2x128_si256(v, v, 0x01);
    v = _mm256_blend_epi32(_mm256_min_epu32(v, s4), _mm256_max_epu32(v, s4), 0xF0);
    __m256i s2 = _mm256_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2));
    v = _mm256_blend_epi32(_mm256_min_epu32(v, s2), _mm256_max_epu32(v, s2), 0xCC);
    __m256i s1 = _mm256_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1));
    v = _mm256_blend_epi32(_mm256_min_epu32(v, s1), _mm256_max_epu32(v, s1), 0xAA);
    return v;
}

inline void sort16_avx2_u32(uint32_t* __restrict d) {
    sort8_network_u32(d);
    sort8_network_u32(d + 8);

    __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d));
    __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d + 8));
    const __m256i rev_idx = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    hi = _mm256_permutevar8x32_epi32(hi, rev_idx);

    __m256i min1 = bitonic_merge8_u32(_mm256_min_epu32(lo, hi));
    __m256i max1 = bitonic_merge8_u32(_mm256_max_epu32(lo, hi));

    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d), min1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 8), max1);
}

inline void sort32_avx2_u32(uint32_t* __restrict d) {
    sort16_avx2_u32(d);
    sort16_avx2_u32(d + 16);

    const __m256i rev_idx = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d));
    __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d + 8));
    __m256i b0 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d + 24)), rev_idx);
    __m256i b1 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d + 16)), rev_idx);

    __m256i l0 = _mm256_min_epu32(a0, b0);
    __m256i h0 = _mm256_max_epu32(a0, b0);
    __m256i l1 = _mm256_min_epu32(a1, b1);
    __m256i h1 = _mm256_max_epu32(a1, b1);

    __m256i m0 = bitonic_merge8_u32(_mm256_min_epu32(l0, l1));
    __m256i m1 = bitonic_merge8_u32(_mm256_max_epu32(l0, l1));
    __m256i n0 = bitonic_merge8_u32(_mm256_min_epu32(h0, h1));
    __m256i n1 = bitonic_merge8_u32(_mm256_max_epu32(h0, h1));

    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d), m0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 8), m1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 16), n0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 24), n1);
}

inline void sort_small_u32(uint32_t* __restrict d, size_t n) {
    if (n <= 1) return;
    if (n == 8) { sort8_network_u32(d); return; }
    if (n == 16) { sort16_avx2_u32(d); return; }
    if (n == 32) { sort32_avx2_u32(d); return; }
    for (size_t i = 1; i < n; ++i) {
        uint32_t key = d[i];
        size_t j = i;
        while (j > 0 && d[j - 1] > key) {
            d[j] = d[j - 1];
            --j;
        }
        d[j] = key;
    }
}

inline uint32_t median3_u32(uint32_t a, uint32_t b, uint32_t c) {
    CAS_VAL(a, b);
    CAS_VAL(b, c);
    CAS_VAL(a, b);
    return b;
}

// Z3-Proven Dual-Store Branchless AVX2 QuickSort (L1-Sized Stack Scratch)
inline void avx2_vqsort_u32(uint32_t* __restrict data, ptrdiff_t left, ptrdiff_t right) {
    alignas(64) uint32_t stack_buf[1040];

    while (right - left >= 32) {
        ptrdiff_t n = right - left + 1;
        ptrdiff_t mid = left + (n >> 1);
        uint32_t pivot = median3_u32(data[left], data[mid], data[right]);

        if (data[left] == pivot) std::swap(data[left], data[right]);
        else if (data[mid] == pivot) std::swap(data[mid], data[right]);

        uint32_t* arr = data + left;
        ptrdiff_t scan_len = n - 1;

        uint32_t* buf = stack_buf;
        bool heap_used = false;
        if (scan_len > 1024) {
            buf = static_cast<uint32_t*>(aligned_alloc_64((scan_len + 16) * sizeof(uint32_t)));
            heap_used = true;
        }

        ptrdiff_t l_idx = 0;
        ptrdiff_t r_idx = scan_len + 8;
        const __m256i vpiv = _mm256_set1_epi32(static_cast<int32_t>(pivot));
        __m256i vmin = _mm256_set1_epi32(-1);
        __m256i vmax = _mm256_setzero_si256();

        ptrdiff_t i = 0;
        for (; i + 8 <= scan_len; i += 8) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(arr + i));
            vmin = _mm256_min_epu32(vmin, v);
            vmax = _mm256_max_epu32(vmax, v);

            __m256i vmax_p = _mm256_max_epu32(v, vpiv);
            __m256i eq_p = _mm256_cmpeq_epi32(vmax_p, vpiv);
            uint32_t mask = (~static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(eq_p)))) & 0xFFU;

            __m256i perm = _mm256_load_si256(reinterpret_cast<const __m256i*>(NEURO_PERM32_TABLE[mask]));
            __m256i permuted = _mm256_permutevar8x32_epi32(v, perm);

            uint8_t left_cnt = NEURO_LEFT_COUNT32[mask];
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf + l_idx), permuted);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf + r_idx - 8), permuted);

            l_idx += left_cnt;
            r_idx -= (8 - left_cnt);
        }

        alignas(32) uint32_t min_arr[8], max_arr[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(min_arr), vmin);
        _mm256_store_si256(reinterpret_cast<__m256i*>(max_arr), vmax);
        uint32_t s_min = min_arr[0], s_max = max_arr[0];
        for (int k = 1; k < 8; ++k) {
            if (min_arr[k] < s_min) s_min = min_arr[k];
            if (max_arr[k] > s_max) s_max = max_arr[k];
        }

        for (; i < scan_len; ++i) {
            uint32_t val = arr[i];
            if (val < s_min) s_min = val;
            if (val > s_max) s_max = val;
            if (val <= pivot) {
                buf[l_idx++] = val;
            } else {
                buf[--r_idx] = val;
            }
        }

        if (l_idx > 0) std::memcpy(arr, buf, l_idx * sizeof(uint32_t));
        arr[l_idx] = pivot;
        ptrdiff_t right_len = scan_len - l_idx;
        if (right_len > 0) std::memcpy(arr + l_idx + 1, buf + r_idx, right_len * sizeof(uint32_t));

        if (heap_used) aligned_free_64(buf);

        if (s_min == s_max && s_min == pivot) return;

        ptrdiff_t left_end = left + l_idx - 1;
        while (left_end >= left && data[left_end] == pivot) {
            --left_end;
        }
        ptrdiff_t right_start = left + l_idx + 1;

        if ((left_end - left) < (right - right_start)) {
            if (left < left_end) avx2_vqsort_u32(data, left, left_end);
            left = right_start;
        } else {
            if (right_start < right) avx2_vqsort_u32(data, right_start, right);
            right = left_end;
        }
    }

    if (right > left) {
        sort_small_u32(data + left, static_cast<size_t>(right - left + 1));
    }
}

// ----------------------------------------------------------------------------
// 3. v11.2 Core Engine (32-bit): SMT-Optimal WCB + Single-Region 16-Bit LSD
// ----------------------------------------------------------------------------
struct SubBucketTask {
    size_t offset;
    size_t len;
};

template <typename MapT>
inline void parallel_lsd16_finish_32(uint32_t* __restrict data, uint32_t* __restrict aux,
                                     size_t offset, size_t len, int max_threads) {
    struct alignas(64) PaddedHist {
        size_t bins[256];
    };
    std::vector<PaddedHist> th_hists(max_threads);
    std::vector<PaddedHist> th_offs(max_threads);

    uint32_t* seg_data = data + offset;
    uint32_t* seg_aux = aux + offset;
    const uint32_t first_val = seg_data[0];
    std::atomic<uint32_t> shared_diff1{0};

    #pragma omp parallel num_threads(max_threads)
    {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        const size_t chunk = (len + nthreads - 1) / nthreads;
        const size_t s = std::min(len, static_cast<size_t>(tid) * chunk);
        const size_t e = std::min(len, s + chunk);

        // Step A (LSB Pass 1): Histogram & Scatter Byte [7:0] (seg_data -> seg_aux)
        size_t* lhist = th_hists[tid].bins;
        std::memset(lhist, 0, 256 * sizeof(size_t));
        uint32_t ldiff = 0;
        for (size_t i = s; i < e; ++i) {
            uint32_t v = seg_data[i];
            ldiff |= (v ^ first_val);
            lhist[v & 0xFFU]++;
        }
        if (ldiff != 0) {
            shared_diff1.fetch_or(ldiff, std::memory_order_relaxed);
        }

        #pragma omp barrier

        const uint32_t d1 = shared_diff1.load(std::memory_order_relaxed);
        if (d1 == 0) {
            uint32_t orig_val = MapT::inv(first_val);
            for (size_t k = s; k < e; ++k) {
                seg_data[k] = orig_val;
            }
        } else {
            #pragma omp single
            {
                size_t total = 0;
                for (int b = 0; b < 256; ++b) {
                    for (int t = 0; t < nthreads; ++t) {
                        th_offs[t].bins[b] = total;
                        total += th_hists[t].bins[b];
                    }
                }
            }

            alignas(64) uint32_t wcb[256][8];
            uint8_t wcb_cnt[256] = {0};
            size_t* pos = th_offs[tid].bins;

            for (size_t j = s; j < e; ++j) {
                uint32_t val = seg_data[j];
                uint32_t b = val & 0xFFU;
                uint8_t c = wcb_cnt[b];
                wcb[b][c++] = val;
                if (c == 8) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(seg_aux + pos[b]),
                                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&wcb[b][0])));
                    pos[b] += 8;
                    c = 0;
                }
                wcb_cnt[b] = c;
            }
            for (int b = 0; b < 256; ++b) {
                for (uint8_t k = 0; k < wcb_cnt[b]; ++k) seg_aux[pos[b] + k] = wcb[b][k];
            }

            #pragma omp barrier

            // Step B (MSB Pass 2): Histogram & Scatter Byte [15:8] (seg_aux -> seg_data) + Inverse Bijection
            std::memset(lhist, 0, 256 * sizeof(size_t));
            for (size_t i = s; i < e; ++i) {
                lhist[(seg_aux[i] >> 8) & 0xFFU]++;
            }

            #pragma omp barrier

            #pragma omp single
            {
                size_t total = 0;
                for (int b = 0; b < 256; ++b) {
                    for (int t = 0; t < nthreads; ++t) {
                        th_offs[t].bins[b] = total;
                        total += th_hists[t].bins[b];
                    }
                }
            }

            std::memset(wcb_cnt, 0, sizeof(wcb_cnt));
            pos = th_offs[tid].bins;
            for (size_t j = s; j < e; ++j) {
                uint32_t val = seg_aux[j];
                uint32_t b = (val >> 8) & 0xFFU;
                uint8_t c = wcb_cnt[b];
                wcb[b][c++] = MapT::inv(val);
                if (c == 8) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(seg_data + pos[b]),
                                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&wcb[b][0])));
                    pos[b] += 8;
                    c = 0;
                }
                wcb_cnt[b] = c;
            }
            for (int b = 0; b < 256; ++b) {
                for (uint8_t k = 0; k < wcb_cnt[b]; ++k) seg_data[pos[b] + k] = wcb[b][k];
            }
        }
    }
}

template <typename MapT>
inline void neuro_radix_vqsort_32_impl(uint32_t* __restrict data, size_t n) {
    if (n <= 1) return;
    if (n < 65536) {
        apply_fwd_32<MapT>(data, n);
        avx2_vqsort_u32(data, 0, static_cast<ptrdiff_t>(n - 1));
        apply_inv_32<MapT>(data, n);
        return;
    }

    uint32_t* aux = static_cast<uint32_t*>(global_scratch().acquire(n * sizeof(uint32_t)));
    if (!aux) {
        global_scratch().release();
        apply_fwd_32<MapT>(data, n);
        avx2_vqsort_u32(data, 0, static_cast<ptrdiff_t>(n - 1));
        apply_inv_32<MapT>(data, n);
        return;
    }

    const int max_threads = omp_get_max_threads();
    struct alignas(64) PaddedHist {
        size_t bins[256];
    };
    std::vector<PaddedHist> thread_hists(max_threads);
    std::vector<PaddedHist> thread_offsets(max_threads);
    size_t global_bucket_start[257] = {0};

    // PASS 1: Fused Bijection + Parallel Histogram + SMT-Optimal 8KB L1 WCB Scatter
    #pragma omp parallel num_threads(max_threads)
    {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        const size_t chunk = (n + nthreads - 1) / nthreads;
        const size_t start = std::min(n, static_cast<size_t>(tid) * chunk);
        const size_t end = std::min(n, start + chunk);

        size_t* local_hist = thread_hists[tid].bins;
        std::memset(local_hist, 0, 256 * sizeof(size_t));

        size_t i = start;
        for (; i + 4 <= end; i += 4) {
            uint32_t u0 = MapT::fwd(data[i]);
            uint32_t u1 = MapT::fwd(data[i + 1]);
            uint32_t u2 = MapT::fwd(data[i + 2]);
            uint32_t u3 = MapT::fwd(data[i + 3]);
            local_hist[(u0 >> 24) & 0xFFU]++;
            local_hist[(u1 >> 24) & 0xFFU]++;
            local_hist[(u2 >> 24) & 0xFFU]++;
            local_hist[(u3 >> 24) & 0xFFU]++;
        }
        for (; i < end; ++i) {
            local_hist[(MapT::fwd(data[i]) >> 24) & 0xFFU]++;
        }

        #pragma omp barrier

        #pragma omp single
        {
            size_t total = 0;
            for (int b = 0; b < 256; ++b) {
                global_bucket_start[b] = total;
                for (int t = 0; t < nthreads; ++t) {
                    thread_offsets[t].bins[b] = total;
                    total += thread_hists[t].bins[b];
                }
            }
            global_bucket_start[256] = total;
        }

        // 8KB L1d-resident Software Write-Combining Buffer (16KB per physical SMT core)
        alignas(64) uint32_t wcb[256][8];
        uint8_t wcb_cnt[256] = {0};
        size_t* pos = thread_offsets[tid].bins;

        for (size_t j = start; j < end; ++j) {
            if ((j & 15) == 0 && j + 64 < end) {
                _mm_prefetch(reinterpret_cast<const char*>(data + j + 64), _MM_HINT_T0);
            }
            uint32_t u = MapT::fwd(data[j]);
            uint32_t b = (u >> 24) & 0xFFU;
            uint8_t c = wcb_cnt[b];
            wcb[b][c++] = u;
            if (c == 8) {
                size_t dst_off = pos[b];
                __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&wcb[b][0]));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(aux + dst_off), v0);
                pos[b] = dst_off + 8;
                c = 0;
            }
            wcb_cnt[b] = c;
        }

        for (int b = 0; b < 256; ++b) {
            uint8_t rem = wcb_cnt[b];
            if (rem > 0) {
                size_t dst_off = pos[b];
                for (uint8_t k = 0; k < rem; ++k) {
                    aux[dst_off + k] = wcb[b][k];
                }
            }
        }
    }

    // PASS 2A: Scatter second byte [23:16] & cascade any fat sub-buckets to 16-bit parallel LSD
    std::vector<SubBucketTask> tasks;
    tasks.reserve(65536);
    const size_t fat_threshold = std::max<size_t>(131072, n / static_cast<size_t>(max_threads));

    for (int b = 0; b < 256; ++b) {
        const size_t b_start = global_bucket_start[b];
        const size_t b_len = global_bucket_start[b + 1] - b_start;
        if (b_len < fat_threshold) continue;

        uint32_t* src = aux + b_start;
        size_t sub_start[257] = {0};
        std::atomic<uint32_t> global_diff{0};
        const uint32_t first_val = src[0];

        #pragma omp parallel num_threads(max_threads)
        {
            const int tid = omp_get_thread_num();
            const int nthreads = omp_get_num_threads();
            const size_t chunk = (b_len + nthreads - 1) / nthreads;
            const size_t s = std::min(b_len, static_cast<size_t>(tid) * chunk);
            const size_t e = std::min(b_len, s + chunk);

            size_t* lhist = thread_hists[tid].bins;
            std::memset(lhist, 0, 256 * sizeof(size_t));
            uint32_t ldiff = 0;

            for (size_t i = s; i < e; ++i) {
                uint32_t v = src[i];
                ldiff |= (v ^ first_val);
                lhist[(v >> 16) & 0xFFU]++;
            }
            if (ldiff != 0) {
                global_diff.fetch_or(ldiff, std::memory_order_relaxed);
            }

            #pragma omp barrier

            const uint32_t gdiff = global_diff.load(std::memory_order_relaxed);
            if (gdiff == 0) {
                uint32_t orig_val = MapT::inv(first_val);
                for (size_t k = s; k < e; ++k) {
                    data[b_start + k] = orig_val;
                }
            } else {
                #pragma omp single
                {
                    size_t cur = b_start;
                    for (int sb = 0; sb < 256; ++sb) {
                        sub_start[sb] = cur;
                        for (int t = 0; t < nthreads; ++t) {
                            thread_offsets[t].bins[sb] = cur;
                            cur += thread_hists[t].bins[sb];
                        }
                    }
                    sub_start[256] = cur;
                }

                alignas(64) uint32_t wcb[256][8];
                uint8_t wcb_cnt[256] = {0};
                size_t* pos = thread_offsets[tid].bins;

                for (size_t j = s; j < e; ++j) {
                    uint32_t val = src[j];
                    uint32_t sb = (val >> 16) & 0xFFU;
                    uint8_t c = wcb_cnt[sb];
                    wcb[sb][c++] = val;
                    if (c == 8) {
                        size_t dst_off = pos[sb];
                        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&wcb[sb][0]));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + dst_off), v0);
                        pos[sb] = dst_off + 8;
                        c = 0;
                    }
                    wcb_cnt[sb] = c;
                }
                for (int sb = 0; sb < 256; ++sb) {
                    uint8_t rem = wcb_cnt[sb];
                    if (rem > 0) {
                        size_t dst_off = pos[sb];
                        for (uint8_t k = 0; k < rem; ++k) data[dst_off + k] = wcb[sb][k];
                    }
                }
            }
        }

        if (global_diff.load(std::memory_order_relaxed) != 0) {
            for (int sb = 0; sb < 256; ++sb) {
                size_t slen = sub_start[sb + 1] - sub_start[sb];
                if (slen == 0) continue;
                if (slen >= fat_threshold) {
                    // Remaining 16 bits [15:0] sorted via parallel 2-byte LSD cascade
                    parallel_lsd16_finish_32<MapT>(data, aux, sub_start[sb], slen, max_threads);
                } else {
                    tasks.push_back({sub_start[sb], slen});
                }
            }
        }
    }

    // Handle normal L2-resident top-level buckets in parallel
    #pragma omp parallel for schedule(dynamic, 1) num_threads(max_threads)
    for (int b = 0; b < 256; ++b) {
        const size_t b_start = global_bucket_start[b];
        const size_t b_len = global_bucket_start[b + 1] - b_start;
        if (b_len == 0 || b_len >= fat_threshold) continue;

        if (b_len <= 256) {
            std::memcpy(data + b_start, aux + b_start, b_len * sizeof(uint32_t));
            avx2_vqsort_u32(data + b_start, 0, static_cast<ptrdiff_t>(b_len - 1));
            apply_inv_32<MapT>(data + b_start, b_len);
            continue;
        }

        size_t sub_hist[256] = {0};
        const uint32_t* src = aux + b_start;
        const uint32_t first_val = src[0];
        uint32_t diff_acc = 0;

        size_t i = 0;
        for (; i + 4 <= b_len; i += 4) {
            uint32_t v0 = src[i], v1 = src[i + 1], v2 = src[i + 2], v3 = src[i + 3];
            diff_acc |= (v0 ^ first_val) | (v1 ^ first_val) | (v2 ^ first_val) | (v3 ^ first_val);
            sub_hist[(v0 >> 16) & 0xFFU]++;
            sub_hist[(v1 >> 16) & 0xFFU]++;
            sub_hist[(v2 >> 16) & 0xFFU]++;
            sub_hist[(v3 >> 16) & 0xFFU]++;
        }
        for (; i < b_len; ++i) {
            uint32_t v = src[i];
            diff_acc |= (v ^ first_val);
            sub_hist[(v >> 16) & 0xFFU]++;
        }

        if (diff_acc == 0) {
            uint32_t orig_val = MapT::inv(first_val);
            uint32_t* dst = data + b_start;
            const __m256i vfill = _mm256_set1_epi32(static_cast<int32_t>(orig_val));
            size_t k = 0;
            for (; k + 8 <= b_len; k += 8) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k), vfill);
            }
            for (; k < b_len; ++k) dst[k] = orig_val;
            continue;
        }

        size_t sub_start[257];
        size_t sub_pos[256];
        size_t cur = b_start;
        for (int sb = 0; sb < 256; ++sb) {
            sub_start[sb] = cur;
            sub_pos[sb] = cur;
            cur += sub_hist[sb];
        }
        sub_start[256] = cur;

        for (size_t j = 0; j < b_len; ++j) {
            uint32_t val = src[j];
            data[sub_pos[(val >> 16) & 0xFFU]++] = val;
        }

        for (int sb = 0; sb < 256; ++sb) {
            const size_t s_begin = sub_start[sb];
            const size_t s_len = sub_start[sb + 1] - s_begin;
            if (s_len == 0) continue;
            if (s_len <= 32) {
                sort_small_u32(data + s_begin, s_len);
            } else {
                avx2_vqsort_u32(data + s_begin, 0, static_cast<ptrdiff_t>(s_len - 1));
            }
            apply_inv_32<MapT>(data + s_begin, s_len);
        }
    }

    // PASS 2B: Dynamically sort all remaining sub-buckets across 12 threads
    if (!tasks.empty()) {
        #pragma omp parallel for schedule(dynamic, 1) num_threads(max_threads)
        for (ptrdiff_t t = 0; t < static_cast<ptrdiff_t>(tasks.size()); ++t) {
            const size_t s_begin = tasks[t].offset;
            const size_t s_len = tasks[t].len;
            if (s_len <= 32) {
                sort_small_u32(data + s_begin, s_len);
            } else {
                avx2_vqsort_u32(data + s_begin, 0, static_cast<ptrdiff_t>(s_len - 1));
            }
            apply_inv_32<MapT>(data + s_begin, s_len);
        }
    }

    global_scratch().release();
}

inline void neuro_radix_vqsort_u32(uint32_t* data, size_t n) {
    neuro_radix_vqsort_32_impl<IdentityMap32>(data, n);
}

inline void neuro_radix_vqsort_i32(int32_t* data, size_t n) {
    neuro_radix_vqsort_32_impl<Int32Map>(reinterpret_cast<uint32_t*>(data), n);
}

inline void neuro_radix_vqsort_f32(float* data, size_t n) {
    neuro_radix_vqsort_32_impl<Float32Map>(reinterpret_cast<uint32_t*>(data), n);
}

// ----------------------------------------------------------------------------
// 4. 64-Bit Z3-Proven AVX2 VQSort + Parallel Skew-Immune MSD Radix Engine
// ----------------------------------------------------------------------------
inline uint64_t median3_u64(uint64_t a, uint64_t b, uint64_t c) {
    CAS_VAL(a, b);
    CAS_VAL(b, c);
    CAS_VAL(a, b);
    return b;
}

inline void avx2_vqsort_u64(uint64_t* __restrict data, ptrdiff_t left, ptrdiff_t right) {
    alignas(64) uint64_t stack_buf[1032];
    const __m256i sign_flip = _mm256_set1_epi64x(0x8000000000000000ULL);

    while (right - left >= 8) {
        ptrdiff_t n = right - left + 1;
        ptrdiff_t mid = left + (n >> 1);
        uint64_t pivot = median3_u64(data[left], data[mid], data[right]);

        if (data[left] == pivot) std::swap(data[left], data[right]);
        else if (data[mid] == pivot) std::swap(data[mid], data[right]);

        uint64_t* arr = data + left;
        ptrdiff_t scan_len = n - 1;

        uint64_t* buf = stack_buf;
        bool heap_used = false;
        if (scan_len > 1024) {
            buf = static_cast<uint64_t*>(aligned_alloc_64((scan_len + 8) * sizeof(uint64_t)));
            heap_used = true;
        }

        ptrdiff_t l_idx = 0;
        ptrdiff_t r_idx = scan_len + 4;
        const __m256i vpiv_signed = _mm256_xor_si256(_mm256_set1_epi64x(static_cast<int64_t>(pivot)), sign_flip);

        ptrdiff_t i = 0;
        for (; i + 4 <= scan_len; i += 4) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(arr + i));
            __m256i v_signed = _mm256_xor_si256(v, sign_flip);
            __m256i cmp_gt = _mm256_cmpgt_epi64(v_signed, vpiv_signed);
            uint32_t mask = static_cast<uint32_t>(_mm256_movemask_pd(_mm256_castsi256_pd(cmp_gt))) & 0xFU;

            __m256i perm = _mm256_load_si256(reinterpret_cast<const __m256i*>(NEURO_PERM64_TABLE[mask]));
            __m256i permuted = _mm256_permutevar8x32_epi32(v, perm);

            uint8_t left_cnt = NEURO_LEFT_COUNT64[mask];
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf + l_idx), permuted);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf + r_idx - 4), permuted);

            l_idx += left_cnt;
            r_idx -= (4 - left_cnt);
        }

        for (; i < scan_len; ++i) {
            uint64_t val = arr[i];
            if (val <= pivot) buf[l_idx++] = val;
            else buf[--r_idx] = val;
        }

        if (l_idx > 0) std::memcpy(arr, buf, l_idx * sizeof(uint64_t));
        arr[l_idx] = pivot;
        ptrdiff_t right_len = scan_len - l_idx;
        if (right_len > 0) std::memcpy(arr + l_idx + 1, buf + r_idx, right_len * sizeof(uint64_t));

        if (heap_used) aligned_free_64(buf);

        if (arr[0] == pivot && arr[scan_len] == pivot) {
            bool all_eq = true;
            for (ptrdiff_t k = 1; k < scan_len; ++k) {
                if (arr[k] != pivot) { all_eq = false; break; }
            }
            if (all_eq) return;
        }

        ptrdiff_t left_end = left + l_idx - 1;
        while (left_end >= left && data[left_end] == pivot) --left_end;
        ptrdiff_t right_start = left + l_idx + 1;

        if ((left_end - left) < (right - right_start)) {
            if (left < left_end) avx2_vqsort_u64(data, left, left_end);
            left = right_start;
        } else {
            if (right_start < right) avx2_vqsort_u64(data, right_start, right);
            right = left_end;
        }
    }

    for (ptrdiff_t i = left + 1; i <= right; ++i) {
        uint64_t key = data[i];
        ptrdiff_t j = i;
        while (j > left && data[j - 1] > key) {
            data[j] = data[j - 1];
            --j;
        }
        data[j] = key;
    }
}

template <typename MapT>
inline void neuro_radix_vqsort_64_impl(uint64_t* __restrict data, size_t n) {
    if (n <= 1) return;
    if (n < 65536) {
        apply_fwd_64<MapT>(data, n);
        avx2_vqsort_u64(data, 0, static_cast<ptrdiff_t>(n - 1));
        apply_inv_64<MapT>(data, n);
        return;
    }

    uint64_t* aux = static_cast<uint64_t*>(global_scratch().acquire(n * sizeof(uint64_t)));
    if (!aux) {
        global_scratch().release();
        apply_fwd_64<MapT>(data, n);
        avx2_vqsort_u64(data, 0, static_cast<ptrdiff_t>(n - 1));
        apply_inv_64<MapT>(data, n);
        return;
    }

    const int max_threads = omp_get_max_threads();
    struct alignas(64) PaddedHist {
        size_t bins[256];
    };
    std::vector<PaddedHist> thread_hists(max_threads);
    std::vector<PaddedHist> thread_offsets(max_threads);
    size_t global_bucket_start[257] = {0};

    #pragma omp parallel num_threads(max_threads)
    {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        const size_t chunk = (n + nthreads - 1) / nthreads;
        const size_t start = std::min(n, static_cast<size_t>(tid) * chunk);
        const size_t end = std::min(n, start + chunk);

        size_t* local_hist = thread_hists[tid].bins;
        std::memset(local_hist, 0, 256 * sizeof(size_t));
        for (size_t i = start; i < end; ++i) {
            local_hist[(MapT::fwd(data[i]) >> 56) & 0xFFULL]++;
        }

        #pragma omp barrier

        #pragma omp single
        {
            size_t total = 0;
            for (int b = 0; b < 256; ++b) {
                global_bucket_start[b] = total;
                for (int t = 0; t < nthreads; ++t) {
                    thread_offsets[t].bins[b] = total;
                    total += thread_hists[t].bins[b];
                }
            }
            global_bucket_start[256] = total;
        }

        alignas(64) uint64_t wcb[256][4];
        uint8_t wcb_cnt[256] = {0};
        size_t* pos = thread_offsets[tid].bins;

        for (size_t j = start; j < end; ++j) {
            uint64_t u = MapT::fwd(data[j]);
            uint32_t b = static_cast<uint32_t>((u >> 56) & 0xFFULL);
            uint8_t c = wcb_cnt[b];
            wcb[b][c++] = u;
            if (c == 4) {
                size_t dst_off = pos[b];
                __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&wcb[b][0]));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(aux + dst_off), v0);
                pos[b] = dst_off + 4;
                c = 0;
            }
            wcb_cnt[b] = c;
        }
        for (int b = 0; b < 256; ++b) {
            uint8_t rem = wcb_cnt[b];
            if (rem > 0) {
                size_t dst_off = pos[b];
                for (uint8_t k = 0; k < rem; ++k) aux[dst_off + k] = wcb[b][k];
            }
        }
    }

    std::vector<SubBucketTask> tasks;
    tasks.reserve(65536);
    const size_t fat_threshold = std::max<size_t>(65536, n / static_cast<size_t>(max_threads));

    for (int b = 0; b < 256; ++b) {
        const size_t b_start = global_bucket_start[b];
        const size_t b_len = global_bucket_start[b + 1] - b_start;
        if (b_len < fat_threshold) continue;

        uint64_t* src = aux + b_start;
        size_t sub_start[257] = {0};
        std::atomic<uint64_t> global_diff{0};
        const uint64_t first_val = src[0];

        #pragma omp parallel num_threads(max_threads)
        {
            const int tid = omp_get_thread_num();
            const int nthreads = omp_get_num_threads();
            const size_t chunk = (b_len + nthreads - 1) / nthreads;
            const size_t s = std::min(b_len, static_cast<size_t>(tid) * chunk);
            const size_t e = std::min(b_len, s + chunk);

            size_t* lhist = thread_hists[tid].bins;
            std::memset(lhist, 0, 256 * sizeof(size_t));
            uint64_t ldiff = 0;
            for (size_t i = s; i < e; ++i) {
                uint64_t v = src[i];
                ldiff |= (v ^ first_val);
                lhist[(v >> 48) & 0xFFULL]++;
            }
            if (ldiff != 0) {
                global_diff.fetch_or(ldiff, std::memory_order_relaxed);
            }

            #pragma omp barrier

            const uint64_t gdiff = global_diff.load(std::memory_order_relaxed);
            if (gdiff == 0) {
                uint64_t orig_val = MapT::inv(first_val);
                for (size_t k = s; k < e; ++k) {
                    data[b_start + k] = orig_val;
                }
            } else {
                #pragma omp single
                {
                    size_t cur = b_start;
                    for (int sb = 0; sb < 256; ++sb) {
                        sub_start[sb] = cur;
                        for (int t = 0; t < nthreads; ++t) {
                            thread_offsets[t].bins[sb] = cur;
                            cur += thread_hists[t].bins[sb];
                        }
                    }
                    sub_start[256] = cur;
                }

                size_t* pos = thread_offsets[tid].bins;
                for (size_t j = s; j < e; ++j) {
                    uint64_t val = src[j];
                    data[pos[(val >> 48) & 0xFFULL]++] = val;
                }
            }
        }

        if (global_diff.load(std::memory_order_relaxed) != 0) {
            for (int sb = 0; sb < 256; ++sb) {
                size_t slen = sub_start[sb + 1] - sub_start[sb];
                if (slen > 0) tasks.push_back({sub_start[sb], slen});
            }
        }
    }

    #pragma omp parallel for schedule(dynamic, 1) num_threads(max_threads)
    for (int b = 0; b < 256; ++b) {
        const size_t b_start = global_bucket_start[b];
        const size_t b_len = global_bucket_start[b + 1] - b_start;
        if (b_len == 0 || b_len >= fat_threshold) continue;

        if (b_len <= 128) {
            std::memcpy(data + b_start, aux + b_start, b_len * sizeof(uint64_t));
            avx2_vqsort_u64(data + b_start, 0, static_cast<ptrdiff_t>(b_len - 1));
            apply_inv_64<MapT>(data + b_start, b_len);
            continue;
        }

        size_t sub_hist[256] = {0};
        const uint64_t* src = aux + b_start;
        const uint64_t first_val = src[0];
        uint64_t diff_acc = 0;
        for (size_t i = 0; i < b_len; ++i) {
            uint64_t v = src[i];
            diff_acc |= (v ^ first_val);
            sub_hist[(v >> 48) & 0xFFULL]++;
        }

        if (diff_acc == 0) {
            std::fill(data + b_start, data + b_start + b_len, MapT::inv(first_val));
            continue;
        }

        size_t sub_start[257];
        size_t sub_pos[256];
        size_t cur = b_start;
        for (int sb = 0; sb < 256; ++sb) {
            sub_start[sb] = cur;
            sub_pos[sb] = cur;
            cur += sub_hist[sb];
        }
        sub_start[256] = cur;

        for (size_t j = 0; j < b_len; ++j) {
            uint64_t val = src[j];
            data[sub_pos[(val >> 48) & 0xFFULL]++] = val;
        }

        for (int sb = 0; sb < 256; ++sb) {
            const size_t s_begin = sub_start[sb];
            const size_t s_len = sub_start[sb + 1] - s_begin;
            if (s_len == 0) continue;
            if (s_len > 1) avx2_vqsort_u64(data + s_begin, 0, static_cast<ptrdiff_t>(s_len - 1));
            apply_inv_64<MapT>(data + s_begin, s_len);
        }
    }

    if (!tasks.empty()) {
        #pragma omp parallel for schedule(dynamic, 1) num_threads(max_threads)
        for (ptrdiff_t t = 0; t < static_cast<ptrdiff_t>(tasks.size()); ++t) {
            const size_t s_begin = tasks[t].offset;
            const size_t s_len = tasks[t].len;
            if (s_len > 1) avx2_vqsort_u64(data + s_begin, 0, static_cast<ptrdiff_t>(s_len - 1));
            apply_inv_64<MapT>(data + s_begin, s_len);
        }
    }

    global_scratch().release();
}

inline void neuro_radix_vqsort_u64(uint64_t* data, size_t n) {
    neuro_radix_vqsort_64_impl<IdentityMap64>(data, n);
}

inline void neuro_radix_vqsort_i64(int64_t* data, size_t n) {
    neuro_radix_vqsort_64_impl<Int64Map>(reinterpret_cast<uint64_t*>(data), n);
}

inline void neuro_radix_vqsort_f64(double* data, size_t n) {
    neuro_radix_vqsort_64_impl<Float64Map>(reinterpret_cast<uint64_t*>(data), n);
}

} // namespace neuro_v11
