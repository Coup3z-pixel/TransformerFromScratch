module;

#include <cassert>
#include <cstddef>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

export module charMap;

export template <typename V>
class CharMap {
 public:
  CharMap(int bucketSize)
      : capacity(bucketSize), cells(bucketSize), cellCount() {
    if (bucketSize == 0) {
      throw std::invalid_argument("Cannot set capacity to zero");
    }
  }

  CharMap(CharMap&&) = default;
  CharMap(const CharMap&) = delete;
  CharMap& operator=(CharMap&&) = default;
  CharMap& operator=(const CharMap&) = delete;

  ~CharMap() = default;

  void insert(char key, V& ptrValue) {
    resizeIfShould();
    std::size_t insertPos = findEmptyOrMatchingPos(key);
    if (cells[insertPos].second == nullptr) {
      cellCount++;
    }
    cells[insertPos].first = key;
    cells[insertPos].second = std::make_unique<V>(std::move(ptrValue));
  }

  V* find(char key) const {
    std::size_t cellPos = findEmptyOrMatchingPos(key);
    return cells[cellPos].second.get();
  }

 private:
  using Pair = std::pair<char, std::unique_ptr<V>>;

  std::size_t hashKey(char key) const {
    return static_cast<std::size_t>(key) % capacity;
  }

  std::size_t findEmptyOrMatchingPos(char key) const {
    std::size_t cellPos = hashKey(key);

    while (cells[cellPos].second != nullptr && cells[cellPos].first != key) {
      cellPos = (cellPos + 1) % capacity;
    }

    return cellPos;
  }

  bool shouldResize() const {
    return static_cast<double>(cellCount + 1) / capacity > LOAD_FACTOR;
  }

  void resizeIfShould() {
    if (!shouldResize()) {
      return;
    }

    capacity *= 2;
    auto newCells = std::vector<Pair>(capacity);

    for (auto& pair : cells) {
      if (pair.second == nullptr) {
        continue;
      }

      std::size_t cellPos = hashKey(pair.first);

      while (newCells[cellPos].second != nullptr &&
             newCells[cellPos].first != pair.first) {
        cellPos = (cellPos + 1) % capacity;
      }

      newCells[cellPos].first = pair.first;
      newCells[cellPos].second = std::move(pair.second);
    }

    cells = std::move(newCells);
  }

  std::size_t capacity;
  std::size_t cellCount;
  std::vector<Pair> cells;
  constexpr static double LOAD_FACTOR = 0.6;
};
