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

target_include_directories(Transformer PRIVATE database NN)
target_link_libraries(Transformer PRIVATE database NN)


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
