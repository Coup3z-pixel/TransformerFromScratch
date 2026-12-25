#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <functional>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>
#include <ranges>
#include <string_view>
#include <vector>

#define MNIST_LABEL_AMOUNTS 10

import mnist;
import nn.Network;
import nn.ActivationFunction;
import nn.layers.adjustable.HiddenLayer;
import nn.layers.adjustable.Adjustable;
import imdbLoader;
import bpe;
import trie;
import transformer;
import reverse;

std::vector<std::vector<double>>
one_state_encode_labels(const std::vector<uint8_t> &raw_labels) {
  auto one_state_encoded_labels =
      std::vector<std::vector<double>>(raw_labels.size());

  for (auto &&[index, label] : std::views::enumerate(raw_labels)) {
    one_state_encoded_labels[index] = std::vector<double>(MNIST_LABEL_AMOUNTS);
    one_state_encoded_labels[index][label] = 1.0;
  }

  return one_state_encoded_labels;
}

constexpr int VectorSize = 16;
constexpr int NumOfAttentionHeads = 2;
constexpr int NumOfEncodingLayers = 2;

int main() {

  constexpr TransformerConfig transformerConfig = {
      VectorSize, NumOfAttentionHeads, NumOfEncodingLayers};

  auto tokens = std::vector<std::string>({"1", "2", "3", "4"});
  auto trieDb = Retrieval<VectorSize>(tokens);

  const auto &[trainX, trainY, testX, testY] = generateDataset();

  auto convert = [&trieDb](const DataType &dataPoint) {
    auto vector = std::vector<double>();
    vector.reserve(dataPoint.size() * VectorSize);

    for (std::string_view token : dataPoint) {
      auto node = trieDb.find(std::string(token));

      if (node == nullptr) {
      } else {
        auto embedding = node->getEmbedding();
        vector.insert(vector.end(), embedding.begin(), embedding.end());
      }
    }

    return vector;
  };

  auto model = Transformer<transformerConfig, DataType>(convert);
  model.train(trainX, trainY);

  /*
auto [trainX, trainY, testX, testY] = loadDataset();
auto test = std::vector<std::string_view>(
    {"low low low low low"
     "lower lower widest widest widest"
     "newest newest newest newest newest newest"
     "running runner runs ran"
     "unbelievable unbelievably believable belief"
     "testing tester tested tests"
     "aaabdaaabac"});
auto tokens = learnBPE(trainX);
for (const auto &item : tokens) {
  std::cout << item << '\n';
}
*/

  /**
Network neural_network = Network(784, {
    HiddenLayer(512, ActivationFunction::relu),
    HiddenLayer(256, ActivationFunction::relu),
    HiddenLayer(128, ActivationFunction::relu),
    HiddenLayer(64, ActivationFunction::relu),
    HiddenLayer(MNIST_LABEL_AMOUNTS, ActivationFunction::relu),
    }, LossFunctions::CatergoricalCross);

auto [X_train, raw_Y_train] = load_mnist("data/train-images.idx3-ubyte",
"data/train-labels.idx1-ubyte"); auto [X_test, raw_Y_test] =
load_mnist("data/t10k-images.idx3-ubyte", "data/t10k-labels.idx1-ubyte");

auto Y_train = one_state_encode_labels(raw_Y_train);
auto Y_test = one_state_encode_labels(raw_Y_test);

neural_network.train(
    X_train,
    Y_train,
    X_test,
    Y_test,
    20,
    0.001
  );

return 0;
*/
}
