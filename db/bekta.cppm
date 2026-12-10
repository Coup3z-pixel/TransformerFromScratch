// ! this is for possibly future decoding based transformers

namespace Bekta {
class VectorDB {
public:
  VectorDB() {}

  VectorDB(VectorDB &&) = delete;
  VectorDB(const VectorDB &) = delete;
  VectorDB &operator=(VectorDB &&) = delete;
  VectorDB &operator=(const VectorDB &) = delete;

  ~VectorDB() = default;

private:
};

} // namespace Bekta
