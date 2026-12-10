module;

#include <cstddef>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <string>
#include <tuple>
#include <unistd.h>
#include <vector>

export module imdbLoader;

namespace fs = std::filesystem;

constexpr std::string BASE_PATH = "data/aclImdb/";
constexpr std::string TEST_DIR = "test/";
constexpr std::string TRAIN_DIR = "train/";
constexpr std::string NEGATIVE_DIR = "neg/";
constexpr std::string POSITIVE_DIR = "pos/";

constexpr std::size_t BATCH_COUNT = 256;

fs::directory_iterator loadListOfFiles(std::string path) {
  return fs::directory_iterator(path);
}

std::tuple<int, std::string> loadFile(std::filesystem::directory_entry entry) {
  int fd = open(entry.path().c_str(), O_RDONLY);
  if (fd == -1) {
    std::cerr << "open failed: " << std::strerror(errno) << '\n';
  }

  std::array<char, 4096> buffer{};
  ssize_t bytes_read = read(fd, buffer.data(), buffer.size() - 1);
  if (bytes_read == -1) {
    std::cerr << "read failed: " << std::strerror(errno) << '\n';
    close(fd);
  }

  // read() does not null-terminate strings; use bytes_read to bound the view
  std::string_view result(buffer.data(), static_cast<std::size_t>(bytes_read));
  std::cout << "Read " << bytes_read << " bytes: " << result << "\n";

  // 5. Always close the file descriptor
  close(fd);
  return std::make_tuple(-1, "");
}

export std::tuple<std::vector<std::tuple<int, std::string>>,
                  std::vector<std::tuple<int, std::string>>>
loadDataset() {
  auto trainDataset = std::vector<std::tuple<int, std::string>>();
  auto testDataset = std::vector<std::tuple<int, std::string>>();

  // TRAIN_DIR
  // NEGATIVE_DIR
  for (const auto &entry :
       loadListOfFiles(BASE_PATH + TRAIN_DIR + NEGATIVE_DIR)) {
    auto row = loadFile(entry);
    trainDataset.push_back(row);
  }

  // POSITIVE_DIR
  for (const auto &entry :
       loadListOfFiles(BASE_PATH + TRAIN_DIR + POSITIVE_DIR)) {
    auto row = loadFile(entry);
    trainDataset.push_back(row);
  }

  // TEST_DIR
  // NEGATIVE_DIR
  for (const auto &entry :
       loadListOfFiles(BASE_PATH + TEST_DIR + NEGATIVE_DIR)) {
    auto row = loadFile(entry);
    testDataset.push_back(row);
  }

  // POSITIVE_DIR
  for (const auto &entry :
       loadListOfFiles(BASE_PATH + TEST_DIR + POSITIVE_DIR)) {
    auto row = loadFile(entry);
    testDataset.push_back(row);
  }

  return std::make_tuple(trainDataset, testDataset);
}
