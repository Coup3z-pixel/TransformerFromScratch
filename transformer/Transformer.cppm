module;

#include <array>
#include <cassert>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

import trie;

import nn.ActivationFunction;
import nn.layers.adjustable.HiddenLayer;
import nn.Network;
import matMath;

export module transformer;

export struct TransformerConfig {
  std::size_t vectorDimension;
  std::size_t numOfAttentionHeads;
  std::size_t numOfEncodingLayers;
  std::size_t maxTokenSize;

  constexpr bool isValid() const {
    return vectorDimension % numOfAttentionHeads == 0;
  }
};

template <std::size_t VectorSize> class AttentionHead {
public:
  AttentionHead() = default;

  AttentionHead(AttentionHead &&) = delete;
  AttentionHead(const AttentionHead &) = delete;
  AttentionHead &operator=(AttentionHead &&) = delete;
  AttentionHead &operator=(const AttentionHead &) = delete;

  ~AttentionHead() = default;

  std::vector<double> forward(const std::vector<double> &vector,
                              std::vector<double> &resVector) {
    return std::vector<double>();
  }

private:
};

template <std::size_t VectorSize, std::size_t NumOfAttentionHeads>
class EncodingLayer {
public:
  EncodingLayer() : KQVWeight(), KQVBias(), attentionHeads() {}

  EncodingLayer(EncodingLayer &&) = delete;
  EncodingLayer(const EncodingLayer &) = delete;
  EncodingLayer &operator=(EncodingLayer &&) = delete;
  EncodingLayer &operator=(const EncodingLayer &) = delete;

  ~EncodingLayer() = default;

  std::vector<double> forward(std::vector<double> &vectors) {
    std::size_t numOfVectors = vectors.size() / VectorSize;

    resKQV = std::vector<double>(VectorSize * 3 * vectors.size());

    matMulti(KQVWeight.data(), vectors.data(), resKQV.data(),
             vectors.size() / VectorSize, 3 * VectorSize, VectorSize);
    matAdd(resKQV.data(), KQVBias.data(), resKQV.data(), vectors.size(),
           3 * VectorSize, VectorSize);

    auto forwardVectors = std::vector<double>(vectors.size());

    // partition the vectors for each attention Head
    for (int i{}; i < NumOfAttentionHeads; ++i) {
      attentionHeads[i].forward(resKQV, forwardVectors);
    }

    return forwardVectors;
  }

  void propogateBackwards(
      const std::vector<std::array<double, VectorSize>> &errorDeltas) {}

private:
  std::vector<double> resKQV;
  std::array<double, 3 * VectorSize * VectorSize> KQVWeight;
  std::array<double, 3 * VectorSize> KQVBias;
  std::array<AttentionHead<VectorSize>, NumOfAttentionHeads> attentionHeads;
};

export template <TransformerConfig transformerConfig, typename DataType>
  requires(transformerConfig.isValid())
class Transformer {
  using DataConversionFunc =
      std::function<std::vector<double>(const DataType &)>;

public:
  Transformer(DataConversionFunc convert) : dataDataConversionFunc{convert} {}

  void train(const std::vector<DataType> &X,
             const std::vector<std::vector<double>> &Y,
             std::size_t BATCH_SIZE = 1) {

    std::size_t dataPointIdx = 0;

    for (const auto &row : X) {
      auto convertedX = dataDataConversionFunc(row);
      auto predictVector = forward(convertedX);
    }
  }

  void predict(DataType &X) { return forward(dataDataConversionFunc(X)); }

  void backPropogation() { return; }

private:
  DataConversionFunc dataDataConversionFunc;
  std::array<EncodingLayer<transformerConfig.vectorDimension,
                           transformerConfig.numOfAttentionHeads>,
             transformerConfig.numOfEncodingLayers>
      encodingLayers;

  std::vector<double> forward(const std::vector<double> &dataPoint) {
    auto inputVector = dataPoint;

    for (auto &layer : encodingLayers) {
      inputVector = layer.forward(inputVector);
    }

    return inputVector;
  }
};
