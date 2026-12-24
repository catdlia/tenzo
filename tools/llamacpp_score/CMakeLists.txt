# Scorer for tenzo's "real engines" experiment (T53): per-window next-token NLL from llama.cpp.
#
#   cmake -S tools/llamacpp_score -B build/llamacpp_score -DCMAKE_BUILD_TYPE=Release \
#         -DLLAMA_CPP_DIR=$HOME/tenzo-refs/llama.cpp -DGGML_NATIVE=ON            # CPU
#   (+ -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=75   for a T4)
#
# llama.cpp is built as a sub-project, so the scorer and the library always come from one commit.
cmake_minimum_required(VERSION 3.14)
project(tenzo_llamacpp_score CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(LLAMA_CPP_DIR "" CACHE PATH "llama.cpp source tree (a checkout of one release tag)")
if(NOT LLAMA_CPP_DIR OR NOT EXISTS "${LLAMA_CPP_DIR}/include/llama.h")
  message(FATAL_ERROR "set -DLLAMA_CPP_DIR=<llama.cpp checkout>")
endif()

# the commit is baked into every score file header
execute_process(COMMAND git -C ${LLAMA_CPP_DIR} rev-parse HEAD OUTPUT_VARIABLE LLAMACPP_COMMIT
                OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT LLAMACPP_COMMIT)
  set(LLAMACPP_COMMIT "unknown")
endif()

set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
add_subdirectory(${LLAMA_CPP_DIR} llama.cpp EXCLUDE_FROM_ALL)

find_package(OpenMP COMPONENTS CXX)
foreach(t llamacpp_score llamacpp_tok llamacpp_kl kv_cache_kl)
  add_executable(${t} ${t}.cpp)
  target_link_libraries(${t} PRIVATE llama ggml)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(${t} PRIVATE OpenMP::OpenMP_CXX)
  endif()
  target_compile_definitions(${t} PRIVATE LLAMACPP_COMMIT="${LLAMACPP_COMMIT}")
  # llama_batch / llama_decode are marked deprecated in favour of llama_batch_ext in this release; both end in
  # llama_context::decode, and the old struct API is the one that every earlier release has too.
  target_compile_options(${t} PRIVATE -Wno-deprecated-declarations)
endforeach()
# the softmax over the vocabulary dominates on a host with few cores: vectorized exp (libmvec) in double, checked against numpy by every run
target_compile_options(llamacpp_kl PRIVATE -O3 -ffast-math -march=native)
target_compile_options(kv_cache_kl PRIVATE -O3 -ffast-math -march=native)
