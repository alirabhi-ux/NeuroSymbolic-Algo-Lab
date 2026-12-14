cmake_minimum_required(VERSION 3.18)
project(neuro_scholar_mobile LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(neuro_scholar_core SHARED
    neuro_mobile_core.cpp
    neuro_mobile_quantized.cpp
)

target_include_directories(neuro_scholar_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    target_compile_options(neuro_scholar_core PRIVATE -O3 -ffast-math -march=armv8-a+simd)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "armv7")
    target_compile_options(neuro_scholar_core PRIVATE -O3 -ffast-math -mfpu=neon)
else()
    target_compile_options(neuro_scholar_core PRIVATE -O3 -march=native)
endif()
