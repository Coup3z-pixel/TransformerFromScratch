cmake_minimum_required(VERSION 3.28)

project(TransformerFromScratch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(NN)

target_sources(NN
  PUBLIC
    FILE_SET cxx_modules TYPE CXX_MODULES FILES
      nn/ActivationFunction.cppm
      nn/layers/adjustable/Adjustable.cppm
      nn/layers/adjustable/HiddenLayer.cppm
      nn/layers/Layer.cppm
      nn/layers/adjustable/utils.cppm
      nn/NeuralNetwork.cppm
      nn/utils/VectorUtils.cppm
      nn/utils/loss/loss.cppm
      loader/mnist/loader.cppm
)

add_library(matrixMath)

target_sources(matrixMath
    PUBLIC
        FILE_SET cxx_modules TYPE CXX_MODULES FILES
            matrix/math.cppm
)

add_library(database)

target_sources(database
    PUBLIC
        FILE_SET cxx_modules TYPE CXX_MODULES FILES
            db/retrieval.cppm
)

add_library(Transformer)

target_sources(Transformer
    PUBLIC
        FILE_SET cxx_modules TYPE CXX_MODULES FILES
            transformer/Transformer.cppm
)

target_include_directories(Transformer PRIVATE database NN matrixMath)
target_link_libraries(Transformer PRIVATE database NN matrixMath)


add_library(imdb)

target_sources(imdb
  PUBLIC
    FILE_SET cxx_modules TYPE CXX_MODULES FILES
      loader/imdb/loader.cppm
      loader/imdb/tokenizer/bpe.cppm
)

add_library(reverse)

target_sources(reverse
    PUBLIC
      FILE_SET cxx_modules TYPE CXX_MODULES FILES
        loader/reverse/synthesizer.cppm
)

add_executable(train)
target_sources(train PRIVATE main.cppm)

target_include_directories(train PRIVATE NN imdb database Transformer reverse)
target_link_libraries(train PRIVATE NN imdb database Transformer reverse)

# ---- Tests ----
option(TRIE_TEST_ADJUST "Build trie adjust() tests (needs adjust() to compile)" OFF)

enable_testing()
find_package(GTest REQUIRED)
include(GoogleTest)

add_executable(test_trie test/test_trie.cpp)
target_link_libraries(test_trie PRIVATE database GTest::gtest_main)
if(TRIE_TEST_ADJUST)
  target_compile_definitions(test_trie PRIVATE TRIE_TEST_ADJUST)
endif()
gtest_discover_tests(test_trie)

add_executable(test_bpe test/test_bpe.cpp)
target_link_libraries(test_bpe PRIVATE imdb GTest::gtest_main)
gtest_discover_tests(test_bpe)

# ---- Benchmarks ----
option(BUILD_BENCHMARKS "Build latency benchmarks in test/benchmark" ON)
if(BUILD_BENCHMARKS)
  find_package(benchmark QUIET)
  if(NOT benchmark_FOUND)
    include(FetchContent)
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(benchmark
      GIT_REPOSITORY https://github.com/google/benchmark.git
      GIT_TAG v1.9.1)
    FetchContent_MakeAvailable(benchmark)
  endif()

  add_executable(bench_retrieval test/benchmark/bench_retrieval.cpp)
  target_link_libraries(bench_retrieval PRIVATE database benchmark::benchmark_main)
endif()
