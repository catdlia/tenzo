cmake_minimum_required(VERSION 3.20)
project(tenzo-compiler VERSION 1.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)

# ============================================================
# 🚀 TURBO BOOST: Build Acceleration
# ============================================================

# CCache - MUST be set BEFORE project() takes effect on compilers
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    set(CMAKE_C_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    message(STATUS "🚀 Using CCache: ${CCACHE_PROGRAM}")
endif()

# LLD Linker - 10-20x faster than default ld
find_program(LLD_PATH lld)
if(LLD_PATH)
    add_link_options("-fuse-ld=lld")
    message(STATUS "🚀 Using LLD linker: ${LLD_PATH}")
endif()

# ============================================================
# Architecture & Optimization Flags
# ============================================================
option(TENZO_STANDALONE_RUNTIME "Build standalone C++ inference engine without MLIR compiler" OFF)
option(TENZO_USE_NATIVE_ARCH "Use -march=native for host CPU optimizations" ON)
option(TENZO_FAST_MATH "Enable -ffast-math (sacrifices precision for speed)" ON)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64" OR ANDROID)
    set(TENZO_RUNTIME_FLAGS -O3 -funroll-loops -fopenmp)
    if(TENZO_USE_NATIVE_ARCH AND NOT ANDROID)
        list(APPEND TENZO_RUNTIME_FLAGS -mcpu=native)
    endif()
    message(STATUS "🚀 Target Architecture: ARM64 / AArch64 (NEON / DotProd)")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(TENZO_RUNTIME_FLAGS -mavx2 -mfma -mf16c -O3 -funroll-loops -fopenmp)
    message(STATUS "🚀 Target Architecture: x86_64 (AVX2 / FMA / F16C)")
else()
    set(TENZO_RUNTIME_FLAGS -O3 -funroll-loops -fopenmp)
    message(STATUS "🚀 Target Architecture: Generic CPU")
endif()

if(TENZO_FAST_MATH)
    add_compile_options(-ffast-math -fno-math-errno)
endif()
add_compile_options(-funroll-loops)

# ============================================================
# LLVM / MLIR Detection (Full Compiler vs Standalone Runtime)
# ============================================================
if(NOT TENZO_STANDALONE_RUNTIME)
    find_package(LLVM QUIET CONFIG)
    find_package(MLIR QUIET CONFIG)
endif()

# Optional Vulkan support
option(TENZO_HAS_VULKAN "Enable Vulkan GPU runtime" ON)
if(TENZO_HAS_VULKAN)
    include(CheckIncludeFileCXX)
    find_package(Vulkan QUIET)
    if(Vulkan_FOUND)
        check_include_file_cxx("vulkan/vulkan.h" HAVE_VULKAN_H)
        if(HAVE_VULKAN_H)
            add_definitions(-DTENZO_HAS_VULKAN)
            message(STATUS "🚀 Vulkan GPU runtime enabled: ${Vulkan_LIBRARY}")
        else()
            set(TENZO_HAS_VULKAN OFF)
        endif()
    else()
        # Check Android /system/lib64/libvulkan.so fallback
        find_library(ANDROID_VULKAN_LIB vulkan PATHS /system/lib64 /system/lib)
        check_include_file_cxx("vulkan/vulkan.h" HAVE_VULKAN_H)
        if(ANDROID_VULKAN_LIB AND HAVE_VULKAN_H)
            add_definitions(-DTENZO_HAS_VULKAN)
            set(Vulkan_LIBRARIES ${ANDROID_VULKAN_LIB})
            message(STATUS "🚀 Android Vulkan GPU runtime enabled: ${ANDROID_VULKAN_LIB}")
        else()
            set(TENZO_HAS_VULKAN OFF)
        endif()
    endif()
endif()

if(LLVM_FOUND AND MLIR_FOUND AND NOT TENZO_STANDALONE_RUNTIME)
    set(TENZO_HAS_MLIR_COMPILER ON)
    message(STATUS "🚀 Full MLIR Compiler Pipeline Enabled")

    list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
    list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")

    include_directories(SYSTEM ${LLVM_INCLUDE_DIRS})
    include_directories(SYSTEM ${MLIR_INCLUDE_DIRS})
    include_directories(${CMAKE_CURRENT_BINARY_DIR})
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src)
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

    link_directories(${LLVM_BUILD_LIBRARY_DIR})
    add_definitions(${LLVM_DEFINITIONS})

    include(TableGen)
    include(AddMLIR)
else()
    set(TENZO_HAS_MLIR_COMPILER OFF)
    message(STATUS "⚡ Building Tenzo Standalone C++ Runtime & CLI (Zero LLVM/MLIR dependency)")
    include_directories(${CMAKE_CURRENT_BINARY_DIR})
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src)
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
endif()

# OpenMP for parallel loops
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    message(STATUS "🚀 OpenMP found: ${OpenMP_CXX_VERSION}")
endif()

# ============================================================
# Full Compiler Targets (Only when MLIR is present)
# ============================================================
if(TENZO_HAS_MLIR_COMPILER)
    # --- TABLEGEN ---
    set(LLVM_TARGET_DEFINITIONS src/dialect/TenzoOps.td)
    mlir_tablegen(TenzoOps.h.inc -gen-op-decls)
    mlir_tablegen(TenzoOps.cpp.inc -gen-op-defs)
    mlir_tablegen(TenzoDialect.h.inc -gen-dialect-decls)
    mlir_tablegen(TenzoDialect.cpp.inc -gen-dialect-defs)

    add_custom_target(TenzoOpsIncGen DEPENDS
            TenzoOps.h.inc TenzoOps.cpp.inc
            TenzoDialect.h.inc TenzoDialect.cpp.inc)

    # --- БІНАРНИК ---
    add_executable(tenzo-cli
            src/main.cpp
            src/dialect/TenzoDialect.cpp
            src/passes/Lowering.cpp
            src/context/TenzoContext.cpp
            src/context/HardwareProfile.cpp
            src/context/X86HardwareProfile.cpp
            src/context/ARMHardwareProfile.cpp
            src/tests/PipelineTests.cpp
            src/tests/MicroKernelBench.cpp
            src/tests/BLISBenchmark.cpp
            src/tests/GenerateMicroKernel.cpp
            src/passes/FusionPass.cpp
            src/passes/LinalgLowering.cpp
            src/passes/Bufferization.cpp
            src/passes/LLVMLowering.cpp
            src/passes/TransformStrategy.cpp
            src/passes/OptimalVectorization.cpp
            src/passes/PackingPass.cpp
            src/passes/ExplicitMicroKernelPass.cpp
            src/passes/FusedTernaryKernelPass.cpp
            src/passes/PackingKernels.cpp
            src/passes/MacroKernelPass.cpp
            # Tests
            src/tests/PackingBenchmark.cpp
            src/tests/FullGEMMBenchmark.cpp
            src/tests/GEMMEndToEnd.cpp
            src/tests/LinearLayer.cpp
            # GPU/SPIR-V
            src/passes/gpu/GPULowering.cpp
            src/runtime/TenzoEngine.cpp
            src/runtime/HeteroPipeline.cpp
            src/runtime/net/TenzoComm.cpp
            src/runtime/VulkanRuntime.cpp
            src/runtime/CUDARuntime.cpp
            src/runtime/ROCmRuntime.cpp
            src/runtime/MicroarchProfiler.cpp
            src/runtime/ThreadPool.cpp
            src/runtime/ExecutionContext.cpp
            src/runtime/KVCacheManager.cpp
            src/runtime/Sampler.cpp
            src/runtime/Tokenizer.cpp
            src/context/AutoTuner.cpp
            src/tests/GPUTests.cpp
            src/tests/DynamicInferenceTest.cpp
            src/tests/ZeroCopyBridgeTest.cpp
            src/tests/EndToEndMathTest.cpp src/tests/TestTL1.cpp
            src/tests/TestHFSemantics.cpp
            src/tests/TestEngineAPI.cpp
            src/tests/GenerationTest.cpp
            src/tests/HeteroTests.cpp
            src/tests/TernaryPackTest.cpp
            src/tests/BitwiseAttentionTest.cpp
            src/tests/AuditJITTest.cpp
    )

    add_dependencies(tenzo-cli TenzoOpsIncGen)
    target_link_libraries(tenzo-cli PRIVATE
            MLIRIR
            MLIRParser
            MLIRSupport
            MLIRInferTypeOpInterface
            MLIRBytecodeOpInterface
            MLIRFuncDialect
            MLIRArithDialect
            MLIRMathDialect
            MLIRMathToLLVM
            MLIRPass
            MLIRTransforms
            MLIRLinalgDialect
            MLIRTensorDialect
            MLIRAffineDialect
            MLIRAffineTransforms
            MLIRAffineUtils
            MLIRAffineToStandard
            MLIRVectorDialect
            MLIRLinalgTransforms
            MLIRBufferizationDialect
            MLIRBufferizationTransforms
            MLIRBufferizationToMemRef
            MLIRMemRefDialect
            MLIRMemRefTransforms
            MLIRLLVMDialect
            MLIRMemRefToLLVM
            MLIRFuncToLLVM
            MLIRArithToLLVM
            MLIRControlFlowToLLVM
            MLIRReconcileUnrealizedCasts
            MLIRLinalgToStandard
            MLIRSCFToControlFlow
            MLIRTargetLLVMIRExport
            MLIRExecutionEngine
            MLIRBuiltinToLLVMIRTranslation
            MLIRLLVMToLLVMIRTranslation
            MLIRIndexDialect
            MLIRIndexToLLVM
            MLIRSCFDialect
            MLIRSCFTransforms
            MLIRTransformDialect
            MLIRTransformDialectTransforms
            MLIRLinalgTransformOps
            MLIRSCFTransformOps
            MLIRTensorTransformOps
            MLIRVectorToLLVMPass
            MLIRVectorToLLVM
            MLIRVectorToSCF
            MLIRVectorTransforms
            MLIRAsyncDialect
            MLIRAsyncTransforms
            MLIRAsyncToLLVM
            MLIROpenMPDialect
            MLIRSCFToOpenMP
            MLIROpenMPToLLVM
            MLIROpenMPToLLVMIRTranslation
            MLIRGPUDialect
            MLIRGPUTransforms
            MLIRGPUToSPIRV
            MLIRSCFToGPU
            MLIRSPIRVDialect
            MLIRSPIRVTransforms
            MLIRSPIRVConversion
            MLIRSPIRVSerialization
            MLIRArithToSPIRV
            MLIRFuncToSPIRV
            MLIRMemRefToSPIRV
            MLIRSCFToSPIRV
            MLIRControlFlowToSPIRV
            ${LLVM_LIBRARIES}
    )

    if(TENZO_HAS_VULKAN AND Vulkan_FOUND)
        target_link_libraries(tenzo-cli PRIVATE Vulkan::Vulkan)
    endif()

    if(OpenMP_CXX_FOUND)
        target_link_libraries(tenzo-cli PRIVATE OpenMP::OpenMP_CXX)
    endif()

    target_compile_options(tenzo-cli PRIVATE ${TENZO_RUNTIME_FLAGS} -UNDEBUG)
    set_source_files_properties(src/tests/AuditJITTest.cpp PROPERTIES COMPILE_OPTIONS "-fno-finite-math-only;-fno-fast-math")

    # Ahead-of-time kernel compiler (build-time tool, links the LLVM/MLIR dylibs; nothing of it goes into the runtime).
    add_executable(tenzo-kernelc
            src/tools/tenzo_kernelc.cpp
            src/tools/LoweringProbe.cpp
            src/dialect/TenzoDialect.cpp
            src/context/TenzoContext.cpp
            src/context/HardwareProfile.cpp
            src/context/X86HardwareProfile.cpp
            src/context/ARMHardwareProfile.cpp
            src/context/KernelTarget.cpp
            src/passes/GemvI2SLowering.cpp
            src/passes/GemvI8Lowering.cpp
            src/passes/LinalgLowering.cpp
            src/passes/Bufferization.cpp
            src/passes/LLVMLowering.cpp
            src/passes/ExplicitMicroKernelPass.cpp
            src/passes/PackingPass.cpp
            src/passes/MacroKernelPass.cpp
    )
    add_dependencies(tenzo-kernelc TenzoOpsIncGen)
    target_link_libraries(tenzo-kernelc PRIVATE MLIR LLVM)
    # not a runtime target: cheap flags keep the build under ~1.5 GB per compiler process
    target_compile_options(tenzo-kernelc PRIVATE -O1 -g0 -fno-fast-math)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        target_compile_options(tenzo-kernelc PRIVATE -mavx2 -mfma) # ExplicitMicroKernelPass.cpp includes <immintrin.h>
    endif()

    add_executable(micro_bench
        src/tests/IsolatedMicroKernel.cpp
    )
    set_property(TARGET micro_bench PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)
    target_compile_options(micro_bench PRIVATE
        ${TENZO_RUNTIME_FLAGS}
        -fno-lto
    )
    target_link_libraries(micro_bench PRIVATE m)
endif()

# ============================================================
# Compiler-built kernels (src/kernels/*.mlir -> object files -> runtime)
# ============================================================
# With MLIR available the objects are built here by tenzo-kernelc. A standalone build (no LLVM) can link objects that were
# built elsewhere, e.g. cross-compiled: -DTENZO_KERNEL_OBJ_DIR=<dir with <kernel>_<target>.o>. Without either, the runtime
# builds as before and `--kernels mlir` reports an error.
set(TENZO_KERNEL_OBJ_DIR "" CACHE PATH "Directory with prebuilt kernel objects (<kernel>_<target>.o)")
set(TENZO_KERNELS gemv_i2s gemv_i8)   # src/kernels/<kernel>.mlir; a target is linked with all of them or not at all
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    set(TENZO_KERNEL_TARGETS neon dotprod)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(TENZO_KERNEL_TARGETS avx2 avxvnni)
endif()
set(TENZO_KERNEL_OBJS "")
set(TENZO_KERNEL_DEFS "")
set(TENZO_KERNEL_DIR ${CMAKE_CURRENT_BINARY_DIR}/kernels)
if(TENZO_KERNEL_OBJ_DIR)
    foreach(t ${TENZO_KERNEL_TARGETS})
        if(EXISTS ${TENZO_KERNEL_OBJ_DIR}/gemv_i2s_${t}.o AND EXISTS ${TENZO_KERNEL_OBJ_DIR}/gemv_i8_${t}.o)
            foreach(k ${TENZO_KERNELS})
                list(APPEND TENZO_KERNEL_OBJS ${TENZO_KERNEL_OBJ_DIR}/${k}_${t}.o)
            endforeach()
            string(TOUPPER ${t} T)
            list(APPEND TENZO_KERNEL_DEFS TENZO_KERNEL_${T})
        endif()
    endforeach()
    if(NOT TENZO_KERNEL_OBJS)
        message(FATAL_ERROR "TENZO_KERNEL_OBJ_DIR=${TENZO_KERNEL_OBJ_DIR} has no complete set of <kernel>_<target>.o for this CPU")
    endif()
elseif(TENZO_HAS_MLIR_COMPILER)
    # every profile is compiled on every host (the list matches src/context/KernelTarget.cpp); only native ones are linked
    foreach(t avx2 avxvnni avx2_widen neon dotprod)
        foreach(k ${TENZO_KERNELS})
            add_custom_command(
                OUTPUT ${TENZO_KERNEL_DIR}/${k}_${t}.o
                COMMAND ${CMAKE_COMMAND} -E make_directory ${TENZO_KERNEL_DIR}
                COMMAND tenzo-kernelc compile ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/${k}.mlir --target ${t} -o ${TENZO_KERNEL_DIR}/${k}_${t}.o
                DEPENDS tenzo-kernelc ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/${k}.mlir
                VERBATIM)
            list(APPEND TENZO_ALL_KERNEL_OBJS ${TENZO_KERNEL_DIR}/${k}_${t}.o)
        endforeach()
    endforeach()
    add_custom_target(tenzo-kernels DEPENDS ${TENZO_ALL_KERNEL_OBJS})
    foreach(t ${TENZO_KERNEL_TARGETS})
        foreach(k ${TENZO_KERNELS})
            list(APPEND TENZO_KERNEL_OBJS ${TENZO_KERNEL_DIR}/${k}_${t}.o)
        endforeach()
        string(TOUPPER ${t} T)
        list(APPEND TENZO_KERNEL_DEFS TENZO_KERNEL_${T})
    endforeach()
endif()
if(TENZO_KERNEL_OBJS)
    set_source_files_properties(${TENZO_KERNEL_OBJS} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    message(STATUS "🚀 Compiler-built kernels: ${TENZO_KERNEL_DEFS}")
endif()
function(tenzo_add_kernels target)
    target_sources(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/MlirKernels.cpp ${TENZO_KERNEL_OBJS})
    target_compile_definitions(${target} PRIVATE ${TENZO_KERNEL_DEFS})
    if(TARGET tenzo-kernels)
        add_dependencies(${target} tenzo-kernels)
    endif()
endfunction()
if(TENZO_HAS_MLIR_COMPILER)
    tenzo_add_kernels(tenzo-cli)
endif()

# ============================================================
# 📦 Tenzo C/C++ Standalone Runtime Libraries & Executables
# (Zero-dependency on LLVM/MLIR, builds natively on ARM, Termux, Android, x86)
# ============================================================

# Static runtime library
add_library(tenzo_runtime_static STATIC
    src/runtime/TenzoEngine.cpp
    src/runtime/HeteroPipeline.cpp
    src/runtime/net/TenzoComm.cpp
    src/runtime/VulkanRuntime.cpp
    src/runtime/CUDARuntime.cpp
    src/runtime/ROCmRuntime.cpp
    src/runtime/MicroarchProfiler.cpp
    src/runtime/ThreadPool.cpp
    # ExecutionContext.cpp / KVCacheManager.cpp are the MLIR-JIT executor; tenzo-cli compiles them itself.
    src/runtime/Sampler.cpp
    src/runtime/Tokenizer.cpp
)
target_include_directories(tenzo_runtime_static PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_options(tenzo_runtime_static PRIVATE
    ${TENZO_RUNTIME_FLAGS}
)
target_link_libraries(tenzo_runtime_static PUBLIC
    OpenMP::OpenMP_CXX
    m
    ${CMAKE_DL_LIBS}
)
if(TENZO_HAS_VULKAN)
    if(Vulkan_FOUND)
        target_link_libraries(tenzo_runtime_static PUBLIC Vulkan::Vulkan)
    elseif(Vulkan_LIBRARIES)
        target_link_libraries(tenzo_runtime_static PUBLIC ${Vulkan_LIBRARIES})
    endif()
endif()
set_target_properties(tenzo_runtime_static PROPERTIES OUTPUT_NAME "tenzo_runtime")
tenzo_add_kernels(tenzo_runtime_static)

# Shared runtime library
add_library(tenzo_runtime_shared SHARED
    src/runtime/TenzoEngine.cpp
    src/runtime/HeteroPipeline.cpp
    src/runtime/net/TenzoComm.cpp
    src/runtime/VulkanRuntime.cpp
    src/runtime/CUDARuntime.cpp
    src/runtime/ROCmRuntime.cpp
    src/runtime/MicroarchProfiler.cpp
    src/runtime/ThreadPool.cpp
    # ExecutionContext.cpp / KVCacheManager.cpp are the MLIR-JIT executor; tenzo-cli compiles them itself.
    src/runtime/Sampler.cpp
    src/runtime/Tokenizer.cpp
)
target_include_directories(tenzo_runtime_shared PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_options(tenzo_runtime_shared PRIVATE
    ${TENZO_RUNTIME_FLAGS} -DTENZO_BUILD_SHARED
)
target_link_libraries(tenzo_runtime_shared PUBLIC
    OpenMP::OpenMP_CXX
    m
    ${CMAKE_DL_LIBS}
)
if(TENZO_HAS_VULKAN)
    if(Vulkan_FOUND)
        target_link_libraries(tenzo_runtime_shared PUBLIC Vulkan::Vulkan)
    elseif(Vulkan_LIBRARIES)
        target_link_libraries(tenzo_runtime_shared PUBLIC ${Vulkan_LIBRARIES})
    endif()
endif()
set_target_properties(tenzo_runtime_shared PROPERTIES OUTPUT_NAME "tenzo_runtime")
tenzo_add_kernels(tenzo_runtime_shared)

# Standalone C++ Inference Executable (Example)
add_executable(tenzo_basic_inference
    examples/basic_inference.cpp
)
target_include_directories(tenzo_basic_inference PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(tenzo_basic_inference PRIVATE
    ${TENZO_RUNTIME_FLAGS}
)
target_link_libraries(tenzo_basic_inference PRIVATE
    tenzo_runtime_static
    OpenMP::OpenMP_CXX
    m
)

# Production Tenzo CLI Inference Tool
add_executable(tenzo-inference
    src/main_inference.cpp
)
target_include_directories(tenzo-inference PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(tenzo-inference PRIVATE
    ${TENZO_RUNTIME_FLAGS}
)
target_link_libraries(tenzo-inference PRIVATE
    tenzo_runtime_static
    OpenMP::OpenMP_CXX
    m
)

# Hardware & System Diagnostic Tool
add_executable(tenzo-diag
    src/tests/DeviceDiagnosticTest.cpp
)
target_include_directories(tenzo-diag PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_options(tenzo-diag PRIVATE
    ${TENZO_RUNTIME_FLAGS}
)
target_link_libraries(tenzo-diag PRIVATE
    tenzo_runtime_static
    OpenMP::OpenMP_CXX
    m
)

# ============================================================
# 📄 Paper Evaluation Micro-Benchmark (Standalone)
# ============================================================
add_executable(paper_benchmark
    src/tests/PaperMicroBenchmark.cpp
)
target_include_directories(paper_benchmark PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_options(paper_benchmark PRIVATE
    ${TENZO_RUNTIME_FLAGS}
)
if(TARGET OpenMP::OpenMP_CXX)
    target_link_libraries(paper_benchmark PRIVATE OpenMP::OpenMP_CXX)
endif()
target_link_libraries(paper_benchmark PRIVATE
    m
)

add_executable(SimdCompatTest
    src/tests/SimdCompatTest.cpp
)
target_include_directories(SimdCompatTest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_options(SimdCompatTest PRIVATE
    ${TENZO_RUNTIME_FLAGS}
)
target_link_libraries(SimdCompatTest PRIVATE
    m
)

# Compiler-built kernels against the scalar definition and the hand-written kernels: `<name> test` / `<name> bench`
foreach(k "gemv_i2s_check;GemvI2SCheck" "gemv_i8_check;GemvI8Check")
    list(GET k 0 exe)
    list(GET k 1 src)
    add_executable(${exe} src/tests/${src}.cpp)
    target_include_directories(${exe} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_options(${exe} PRIVATE ${TENZO_RUNTIME_FLAGS})
    tenzo_add_kernels(${exe})
    if(TENZO_HAS_MLIR_COMPILER AND NOT TENZO_KERNEL_OBJ_DIR AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        set(widen ${TENZO_KERNEL_DIR}/gemv_i2s_avx2_widen.o ${TENZO_KERNEL_DIR}/gemv_i8_avx2_widen.o)
        set_source_files_properties(${widen} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
        target_sources(${exe} PRIVATE ${widen})
        target_compile_definitions(${exe} PRIVATE TENZO_KERNEL_AVX2_WIDEN)
    endif()
endforeach()

# ============================================================
# 🐍 Python Bridge (pybind11 - optional)
# ============================================================
find_package(Python COMPONENTS Interpreter Development QUIET)
if(Python_FOUND)
    include(FetchContent)
    FetchContent_Declare(
      pybind11
      GIT_REPOSITORY https://github.com/pybind/pybind11.git
      GIT_TAG        v2.11.1
    )
    FetchContent_MakeAvailable(pybind11)

    pybind11_add_module(tenzo_runtime src/bindings/PybindModule.cpp)
    set_target_properties(tenzo_runtime PROPERTIES INCLUDE_DIRECTORIES "")
    target_include_directories(tenzo_runtime PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_options(tenzo_runtime PRIVATE ${TENZO_RUNTIME_FLAGS})
    target_link_libraries(tenzo_runtime PRIVATE
        OpenMP::OpenMP_CXX
    )
endif()

