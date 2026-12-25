#include <memory>
#include <vector>
export template <typename V> class CharMap {
public:
  CharMap(int bucketSize) : capacity(bucketSize) {}
  CharMap(CharMap &&) = delete;
  CharMap(const CharMap &) = delete;
  CharMap &operator=(CharMap &&) = delete;
  CharMap &operator=(const CharMap &) = delete;
  ~CharMap() = default;

  void insert(char key, std::unique_ptr<V> temp) {}

  std::unique_ptr<V> find(char key) {}

private:
  int capacity;
};
