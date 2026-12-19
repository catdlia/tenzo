# Reference quantizer of ggml for the T54 bridge test: quantize a float32 file with the REAL ggml code of a pinned llama.cpp
# checkout and write the dequantized values (and the raw blocks). Used by python/tests/test_ggml_quant.py to check the `ggml:*`
# schemes of tenzo.kv.
#
#   cmake -S tools/ggml_quant_ref -B ~/tenzo-refs/ggml-quant-ref-build -DCMAKE_BUILD_TYPE=Release \
#         -DLLAMA_CPP_DIR=$HOME/tenzo-refs/llama.cpp -DGGML_NATIVE=ON
#   cmake --build ~/tenzo-refs/ggml-quant-ref-build --target ggml_quant_ref -j4
#
# GGML_NATIVE=ON as in the scorer build, so the x86 AVX `quantize_row_q8_0` of the scorer is the one tested.
cmake_minimum_required(VERSION 3.14)
project(tenzo_ggml_quant_ref CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(LLAMA_CPP_DIR "" CACHE PATH "llama.cpp source tree (the pinned checkout)")
if(NOT LLAMA_CPP_DIR OR NOT EXISTS "${LLAMA_CPP_DIR}/include/llama.h")
  message(FATAL_ERROR "set -DLLAMA_CPP_DIR=<llama.cpp checkout>")
endif()
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
add_subdirectory(${LLAMA_CPP_DIR} llama.cpp EXCLUDE_FROM_ALL)

add_executable(ggml_quant_ref ggml_quant_ref.cpp)
target_link_libraries(ggml_quant_ref PRIVATE ggml)

# the attention-rotation op of the pinned llama.cpp (amendment B-A3): FWHT path and dense path of ggml_mul_mat
add_executable(ggml_hadamard_ref ggml_hadamard_ref.cpp)
target_link_libraries(ggml_hadamard_ref PRIVATE ggml)
