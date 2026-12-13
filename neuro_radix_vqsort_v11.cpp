#include "neuro_radix_vqsort.h"
#include <algorithm>
#include <chrono>

#ifdef _WIN32
#define EXPORT_API extern "C" __declspec(dllexport)
#else
#define EXPORT_API extern "C"
#endif

EXPORT_API void v11_sort_int32(int32_t* data, size_t n) {
    neuro_v11::neuro_radix_vqsort_i32(data, n);
}

EXPORT_API void v11_sort_float32(float* data, size_t n) {
    neuro_v11::neuro_radix_vqsort_f32(data, n);
}

EXPORT_API void v11_sort_int64(int64_t* data, size_t n) {
    neuro_v11::neuro_radix_vqsort_i64(data, n);
}

EXPORT_API void v11_sort_float64(double* data, size_t n) {
    neuro_v11::neuro_radix_vqsort_f64(data, n);
}

EXPORT_API double v11_bench_std_sort_i32(int32_t* data, size_t n) {
    auto t0 = std::chrono::high_resolution_clock::now();
    std::sort(data, data + n);
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

EXPORT_API double v11_bench_std_sort_f32(float* data, size_t n) {
    auto t0 = std::chrono::high_resolution_clock::now();
    std::sort(data, data + n);
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

EXPORT_API double v11_bench_std_sort_i64(int64_t* data, size_t n) {
    auto t0 = std::chrono::high_resolution_clock::now();
    std::sort(data, data + n);
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

EXPORT_API double v11_bench_std_sort_f64(double* data, size_t n) {
    auto t0 = std::chrono::high_resolution_clock::now();
    std::sort(data, data + n);
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}
