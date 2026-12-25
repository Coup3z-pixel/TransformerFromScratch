module;

#include <array>
#include <string_view>
#include <tuple>
#include <vector>
export module reverse;

constexpr int DataVectorSize = 4;
using DataVector = std::array<std::string_view, DataVectorSize>;
using TrueVector = std::vector<double>;
export using DataType = DataVector;

TrueVector reverse(const DataVector &normalArray) {
  auto reversedArray = TrueVector();
  reversedArray.reserve(normalArray.size());

  for (int i{}; i < DataVectorSize; i++) {
    reversedArray.push_back(
        static_cast<double>(normalArray[DataVectorSize - i - 1][0]));
  }

  return reversedArray;
}

export const std::tuple<std::vector<DataVector>, std::vector<TrueVector>,
                        std::vector<DataVector>, std::vector<TrueVector>>
generateDataset() {

  std::vector<DataVector> trainX = {
      {"1", "2", "3", "4"}, {"1", "2", "4", "3"}, {"1", "3", "2", "4"},
      {"1", "3", "4", "2"}, {"1", "4", "2", "3"}, {"1", "4", "3", "2"},
      {"2", "1", "3", "4"}, {"2", "1", "4", "3"}, {"2", "3", "1", "4"},
      {"2", "3", "4", "1"}, {"2", "4", "1", "3"}, {"2", "4", "3", "1"},
      {"3", "1", "2", "4"}, {"3", "1", "4", "2"}, {"3", "2", "1", "4"},
      {"3", "2", "4", "1"}, {"3", "4", "1", "2"}, {"3", "4", "2", "1"},
      {"4", "1", "2", "3"}, {"4", "1", "3", "2"}, {"4", "2", "1", "3"},
      {"4", "2", "3", "1"}, {"4", "3", "1", "2"}, {"4", "3", "2", "1"}};
  auto trainY = std::vector<TrueVector>();
  auto testX = std::vector<DataVector>();
  auto testY = std::vector<TrueVector>();

  for (const auto &dataVector : trainX) {
    trainY.push_back(reverse(dataVector));
  }

  return std::make_tuple(trainX, trainY, testX, testY);
}
