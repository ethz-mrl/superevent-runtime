cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(superevent-runtime LANGUAGES CXX)
set(SUPEREVENT_CXX_STANDARD 17)

# Options
option(USE_GPU "Compile with GPU support" ON)
option(USE_SUPERLITE "Enable full performance optimization (network precompilation, graph capture, quantization of network and descriptors, etc.).
                      Requires TensorRT and precompiled TensorRT model." ON)
option(HAVE_OPENEB "Compile with OpenEB support for real-time camera streaming/ processing." ON)
option(HAVE_H5CPP "Enable support for H5 file reading (event loaders only)" ON)
option(BUILD_EVENT_LOADERS "Build the event loaders (superevent::event_loaders) for reading recorded
                            event streams from .csv/.h5/.raw files." ON)
option(BUILD_TESTS "Build unit tests and profiling scripts" OFF)
option(BUILD_EXAMPLE "Build example script for keypoint detection and matching." OFF)

# GPU section timing backend:
#   OFF     - disabled, zero overhead (default)
#   BUILTIN - lightweight self-contained stats timer (superevent::report())
#   OKVIS   - delegate to okvis's timer (requires the okvis::Timing target; use when building
#             SuperEvent as part of okvis so its sections appear in okvis's Timing report)
set(SUPEREVENT_TIMING "OFF" CACHE STRING "GPU timing backend: OFF, BUILTIN, or OKVIS")
set_property(CACHE SUPEREVENT_TIMING PROPERTY STRINGS OFF BUILTIN OKVIS)

if(NOT USE_GPU AND USE_SUPERLITE)
    message(FATAL_ERROR "SuperLitE is only supported with GPU.")
endif()

if(BUILD_EXAMPLE AND NOT BUILD_EVENT_LOADERS)
    message(FATAL_ERROR "BUILD_EXAMPLE requires BUILD_EVENT_LOADERS=ON (the example reads recorded "
        "sequences through superevent::event_loaders).")
endif()

find_package(OpenCV REQUIRED COMPONENTS core highgui features2d calib3d)
# Boost.System is header-only since Boost 1.69 and newer packaging may not expose a
# Boost::system target, so only filesystem is required; system is linked below if present.
find_package(Boost REQUIRED COMPONENTS filesystem)
# CONFIG mode for the glog::glog target: a parent project (e.g. okvis) may put a FindGlog.cmake
# module on CMAKE_MODULE_PATH that only sets variables.
find_package(glog CONFIG REQUIRED)
find_package(Torch REQUIRED)
if(BUILD_TESTS)
    find_package(GTest REQUIRED)
endif()
if(BUILD_EXAMPLE)
find_package(yaml-cpp REQUIRED)
endif()

if (NOT DEFINED ENV{Torch_DIR})
    message(WARNING "Torch_DIR not set. You might need to \"export Torch_DIR=/path/to/libtorch\".")
endif()

# When building for GPU, make sure the located LibTorch is actually a CUDA-enabled
# distribution. A CPU-only LibTorch would otherwise fail later with confusing errors about
# missing c10::cuda symbols; catch it here with a clear message instead.
if(USE_GPU)
    set(_SUPEREVENT_TORCH_HAS_CUDA_HEADER FALSE)
    foreach(_torch_inc_dir IN LISTS TORCH_INCLUDE_DIRS)
        if(EXISTS "${_torch_inc_dir}/c10/cuda/impl/cuda_cmake_macros.h")
            set(_SUPEREVENT_TORCH_HAS_CUDA_HEADER TRUE)
            break()
        endif()
    endforeach()
    if(NOT _SUPEREVENT_TORCH_HAS_CUDA_HEADER)
        message(FATAL_ERROR
            "USE_GPU=ON requires a CUDA-enabled LibTorch distribution.\n"
            "Current Torch_DIR: ${Torch_DIR}\n"
            "Missing header: c10/cuda/impl/cuda_cmake_macros.h\n"
            "Set Torch_DIR to a CUDA LibTorch install (for example cu12.x), or configure with -DUSE_GPU=OFF.")
    endif()
endif()

if(USE_SUPERLITE)
    # Locate TensorRT (nvinfer). The search covers the multi-arch layout used on
    # x86_64 (x86_64-linux-gnu) and Jetson/aarch64 (aarch64-linux-gnu) as well as
    # tarball installs. Override with -DTENSORRT_ROOT=/path/to/tensorrt if needed.
    find_path(TENSORRT_INCLUDE_DIR
        NAMES NvInfer.h
        HINTS ${TENSORRT_ROOT} ENV TENSORRT_ROOT ENV CUDA_PATH
        PATH_SUFFIXES include include/${CMAKE_LIBRARY_ARCHITECTURE})
    find_library(TENSORRT_NVINFER_LIBRARY
        NAMES nvinfer
        HINTS ${TENSORRT_ROOT} ENV TENSORRT_ROOT
        PATH_SUFFIXES lib lib64 lib/${CMAKE_LIBRARY_ARCHITECTURE})
    if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_NVINFER_LIBRARY)
        message(FATAL_ERROR "USE_SUPERLITE is ON but TensorRT was not found "
            "(NvInfer.h: '${TENSORRT_INCLUDE_DIR}', libnvinfer: '${TENSORRT_NVINFER_LIBRARY}'). "
            "Install TensorRT or set -DTENSORRT_ROOT=/path/to/tensorrt.")
    endif()
    message(STATUS "Found TensorRT: ${TENSORRT_NVINFER_LIBRARY}")
endif()

include(GNUInstallDirs)
set(INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/superevent")

set(LIB_NAME superevent)
add_library(${LIB_NAME}
    src/superevent.cpp
    src/tensor_ring_buffer.cpp
)

target_include_directories(${LIB_NAME}
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
        $<INSTALL_INTERFACE:include>
        ${OpenCV_INCLUDE_DIRS}
        ${TORCH_INCLUDE_DIRS}
)
# glog is PUBLIC: the public headers include <glog/logging.h> and the TSGenerator templates log.
target_link_libraries(${LIB_NAME}
    PUBLIC
        ${OpenCV_LIBS}
        ${TORCH_LIBRARIES}
        glog::glog
    PRIVATE
        Boost::filesystem
)
target_compile_options(${LIB_NAME}
    PUBLIC
        ${TORCH_CXX_FLAGS}
)

# Enable vector instructions.
if(${CMAKE_HOST_SYSTEM_PROCESSOR} MATCHES "arm*")
    message(STATUS "ARM processor detected, SuperEvent will attempt to use NEON.")
    target_compile_definitions(${LIB_NAME} PUBLIC -D__ARM_NEON__)
    target_compile_options(${LIB_NAME} PUBLIC -flax-vector-conversions)
else()
    message(STATUS "SuperEvent assumes AVX2 instructions available.")
endif()

# Boost.System is header-only on modern Boost; link the target only if this Boost exposes it.
if(TARGET Boost::system)
    target_link_libraries(${LIB_NAME} PRIVATE Boost::system)
endif()

target_compile_features(${LIB_NAME} PUBLIC cxx_std_${SUPEREVENT_CXX_STANDARD})
if(USE_GPU)
    target_compile_definitions(${LIB_NAME} PUBLIC SUPEREVENT_USE_GPU)
endif()
if(HAVE_OPENEB)
    find_package(MetavisionSDK COMPONENTS base REQUIRED)
    target_compile_definitions(${LIB_NAME} PUBLIC SUPEREVENT_HAVE_OPENEB)
    target_link_libraries(${LIB_NAME} PUBLIC MetavisionSDK::base)
endif()
if(USE_SUPERLITE)
    target_compile_definitions(${LIB_NAME} PUBLIC SUPEREVENT_USE_SUPERLITE)
    target_include_directories(${LIB_NAME} PRIVATE ${TENSORRT_INCLUDE_DIR})
    target_link_libraries(${LIB_NAME} PRIVATE ${TENSORRT_NVINFER_LIBRARY})
endif()

# Timing backend. Definitions are PUBLIC because superevent_gpu_timing.hpp is pulled into consumer
# translation units (via ts_generator_impl.hpp -> superevent.hpp), so the mode must be consistent.
if(SUPEREVENT_TIMING STREQUAL "BUILTIN")
    target_compile_definitions(${LIB_NAME} PUBLIC SUPEREVENT_TIMING_BUILTIN)
elseif(SUPEREVENT_TIMING STREQUAL "OKVIS")
    target_compile_definitions(${LIB_NAME} PUBLIC SUPEREVENT_TIMING_OKVIS)
    # okvis adds SuperEvent (via external/) *before* okvis_timing, so the okvis::Timing target does
    # not exist yet at this point. Do NOT guard with if(TARGET ...): link it by name and let CMake
    # resolve the dependency at generate time (targets defined later in the enclosing project are
    # fine). CMake emits a clear error at generate time if it is genuinely absent (e.g. standalone).
    # Override the name via -DSUPEREVENT_OKVIS_TIMING_TARGET=... if okvis ever renames it.
    set(SUPEREVENT_OKVIS_TIMING_TARGET "okvis::Timing" CACHE STRING
        "CMake target providing okvis::timing (linked when SUPEREVENT_TIMING=OKVIS)")
    target_link_libraries(${LIB_NAME} PUBLIC ${SUPEREVENT_OKVIS_TIMING_TARGET})
elseif(NOT SUPEREVENT_TIMING STREQUAL "OFF")
    message(FATAL_ERROR "SUPEREVENT_TIMING must be one of OFF, BUILTIN, OKVIS (got '${SUPEREVENT_TIMING}').")
endif()

add_library(superevent::superevent ALIAS ${LIB_NAME})

# SuperEvent exports itself (supereventTargets) even when embedded via add_subdirectory: a parent
# such as okvis PUBLIC-links superevent::superevent and exports its own targets, which requires
# superevent to be part of an export set. Its own PUBLIC dependency on okvis::Timing (OKVIS timing
# mode) is likewise satisfiable because okvis exports okvis_timing in the same build.
install(TARGETS ${LIB_NAME} EXPORT supereventTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
# Note the trailing slash: it installs the *contents* of include/ (i.e. include/superevent/*.hpp
# lands in <prefix>/include/superevent/), matching $<INSTALL_INTERFACE:include> above.
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} FILES_MATCHING PATTERN "*.hpp")

# The event loaders are a separate target in the same export set, so they must be added before the
# export set is installed below.
if(BUILD_EVENT_LOADERS)
    add_subdirectory(event_loaders)
endif()

install(EXPORT supereventTargets
    FILE supereventTargets.cmake
    NAMESPACE superevent::
    DESTINATION ${INSTALL_CMAKEDIR})

# Record which optional components this build produced, so that supereventConfig.cmake pulls in the
# matching transitive dependencies for installed consumers.
set(SUPEREVENT_HAS_EVENT_LOADERS ${BUILD_EVENT_LOADERS})
set(SUPEREVENT_HAS_H5CPP ${HAVE_H5CPP})
set(SUPEREVENT_HAS_OPENEB ${HAVE_OPENEB})
include(CMakePackageConfigHelpers)
configure_package_config_file(cmake/supereventConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/supereventConfig.cmake"
    INSTALL_DESTINATION ${INSTALL_CMAKEDIR})
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/supereventConfig.cmake"
    DESTINATION ${INSTALL_CMAKEDIR})

if(BUILD_TESTS)
    # GTest suite
    add_executable(run_tests test/unit_tests.cpp)
    target_link_libraries(run_tests
        PUBLIC
            superevent::superevent
        PRIVATE 
            ${TORCH_LIBRARIES} 
            ${OpenCV_LIBS} 
            GTest::gtest 
            GTest::gtest_main
    )
    target_include_directories(run_tests PRIVATE ${OpenCV_INCLUDE_DIRS})

    # The event loaders are optional, so the tests covering them are compiled in only when they were built.
    if(BUILD_EVENT_LOADERS)
        target_link_libraries(run_tests PRIVATE superevent::event_loaders)
        target_compile_definitions(run_tests PRIVATE SUPEREVENT_TEST_HAVE_EVENT_LOADERS)
    endif()

    # Set compiler flags for standard GTest discovery
    include(GoogleTest)
    gtest_discover_tests(run_tests)

    # Profiling benchmarks the TensorRT engine.
    if(USE_SUPERLITE)
        add_executable(run_profiling test/profiling.cpp)
        target_link_libraries(run_profiling
            PUBLIC
                superevent::superevent
            PRIVATE
                ${TORCH_LIBRARIES}
                ${OpenCV_LIBS}
                ${TENSORRT_NVINFER_LIBRARY}
        )
        target_include_directories(run_profiling PRIVATE
            ${OpenCV_INCLUDE_DIRS}
            ${TENSORRT_INCLUDE_DIR}
        )
    else()
        message(STATUS "USE_SUPERLITE is OFF: skipping run_profiling (it profiles the TensorRT engine).")
    endif()
endif()

if(BUILD_EXAMPLE)
    add_subdirectory(example)
endif()