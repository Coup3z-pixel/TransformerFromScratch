module;

#include <cstddef>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <tuple>
#include <unistd.h>
#include <vector>

export module imdbLoader;

/**
 * TODO can be optimized with io_uring
 * but is fine for now, mayb for bigger datasets
 */

namespace fs = std::filesystem;

constexpr std::string BASE_PATH = "data/aclImdb/";
constexpr std::string TEST_DIR = "test/";
constexpr std::string TRAIN_DIR = "train/";
constexpr std::string NEGATIVE_DIR = "neg/";
constexpr std::string POSITIVE_DIR = "pos/";
constexpr int BUFF_SIZE = 4096;

constexpr std::size_t BATCH_COUNT = 256;

fs::directory_iterator loadListOfFiles(std::string path) {
  return fs::directory_iterator(path);
}

std::tuple<int, std::string_view>
loadFile(const std::filesystem::directory_entry &entry) {
  const char *filePath = entry.path().c_str();
  int fd = open(filePath, O_RDONLY);
  if (fd == -1) {
    std::cerr << "open failed: " << std::strerror(errno) << '\n';
  }

  std::array<char, BUFF_SIZE> buffer{};
  ssize_t bytes_read = read(fd, buffer.data(), buffer.size() - 1);
  if (bytes_read == -1) {
    std::cerr << "read failed: " << std::strerror(errno) << '\n';
    close(fd);
  }

  // read() does not null-terminate strings; use bytes_read to bound the view
  std::string_view result(buffer.data(), static_cast<std::size_t>(bytes_read));
  char ratingStr = filePath[entry.path().string().length() - 5];
  std::size_t rating = ratingStr - '0';

  // 5. Always close the file descriptor
  close(fd);
  return std::make_tuple(rating, result);
}

export std::tuple<std::vector<std::string_view>, std::vector<int>,
                  std::vector<std::string_view>, std::vector<int>>
loadDataset() {
  auto trainX = std::vector<std::string_view>();
  auto trainY = std::vector<int>();
  auto testX = std::vector<std::string_view>();
  auto testY = std::vector<int>();

  // TRAIN_DIR
  // NEGATIVE_DIR
  for (const auto &entry :
       loadListOfFiles(BASE_PATH + TRAIN_DIR + NEGATIVE_DIR)) {
    auto row = loadFile(entry);
    trainX.push_back(std::get<1>(row));
    trainY.push_back(std::get<0>(row));
  }

  // POSITIVE_DIR
  for (const auto &entry :
       loadListOfFiles(BASE_PATH + TRAIN_DIR + POSITIVE_DIR)) {
    auto row = loadFile(entry);
    trainX.push_back(std::get<1>(row));
    trainY.push_back(std::get<0>(row));
  }

  // TEST_DIR
  // NEGATIVE_DIR
  for (const auto &entry :
       loadListOfFiles(BASE_PATH + TEST_DIR + NEGATIVE_DIR)) {
    auto row = loadFile(entry);
    testX.push_back(std::get<1>(row));
    testY.push_back(std::get<0>(row));
  }

  // POSITIVE_DIR
  for (const auto &entry :
       loadListOfFiles(BASE_PATH + TEST_DIR + POSITIVE_DIR)) {
    auto row = loadFile(entry);
    testX.push_back(std::get<1>(row));
    testY.push_back(std::get<0>(row));
  }

  return std::make_tuple(trainX, trainY, testX, testY);
}
