module;

#include <filesystem>
#include <string>
#include <vector>

export module bekta;

constexpr std::string BASE_DIR = "/var/lib/bekta";
constexpr int BUFF_SIZE = 4096;

export template <std::size_t VectorSize>
class BektaDB {
 public:
  BektaDB() : BASE_DIR(BASE_DIR) {}

  /*
   * @param vectors flatted set of vectors
   */
  BektaDB(const std::vector<double> vectors) {}

  BektaDB(BektaDB&&) = delete;
  BektaDB(const BektaDB&) = delete;
  BektaDB& operator=(BektaDB&&) = delete;
  BektaDB& operator=(const BektaDB&) = delete;

  // TODO: save the new load file
  ~BektaDB() = default;

  /**
   * @returns vector as a flattened k * VectorSize
   */
  std::vector<double> closestKNeighbours(const std::vector<double>& refVec,
                                         int k) {
    return std::vector<double>();
  }

 private:
  std::filesystem::path BASE_DIR;
  std::vector<std::vector<double>> searchVectors;

  void load() {
    auto loadFile = BASE_DIR + "load";
    int fd = open(loadFile.path().c_str(), O_RDONLY);

    std::array<char, BUFF_SIZE> buffer{};
    ssize_t bytes_read = read(fd, buffer.data(), buffer.size() - 1);
    if (bytes_read == -1) {
      std::cerr << "read failed: " << std::strerror(errno) << '\n';
      close(fd);
    }

    std::string_view fileContent(buffer.data(),
                                 static_cast<std::size_t>(bytes_read));
    close(fd);

    searchVectors = parseSearchVectors(fileContent);
  }

  std::vector<std::vector<double>> parseSearchVectors(
      const std::string_view& fileContent) {}
};
