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

  for (int i{}; i < DataVectorSize; i++) {
    reversedArray[DataVectorSize - i - 1] =
        static_cast<double>(normalArray[i][0]);
  }

  return reversedArray;
}

export const std::tuple<std::vector<DataVector>, std::vector<TrueVector>,
                        std::vector<DataVector>, std::vector<TrueVector>>
generateDataset() {

  auto trainX = std::vector<DataVector>();
  auto trainY = std::vector<TrueVector>();
  auto testX = std::vector<DataVector>();
  auto testY = std::vector<TrueVector>();

  for (const auto &dataVector : trainX) {
    trainY.push_back(reverse(dataVector));
  }

  return std::make_tuple(trainX, trainY, testX, testY);
}
