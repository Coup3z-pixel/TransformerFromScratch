module;

#include <array>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

export module trie;

export template <std::size_t VectorSize> class Retrieval {
private:
  class RetrievalNode {
  public:
    RetrievalNode(std::string token, int idx = 1) {
      std::cout << token[idx] << "\n";

      if (token.length() == idx) {
        embedding = std::array<double, VectorSize>();
        return;
      }

      children.insert(
          {token[idx], std::make_unique<RetrievalNode>(token, idx + 1)});
    }

    void adjust(std::array<double, VectorSize> &delta) {
      for (auto entry : delta) {
        embedding += entry;
      }
    }

    RetrievalNode *find(std::string token, int idx = 1) {
      std::cout << token[idx] << "\n";
      auto it = children.find(token[idx]);

      if (token.length() == idx) {
        return this;
      }

      if (it == children.end()) {
        return nullptr;
      }

      return it->second->find(token, idx + 1);
    }

    std::array<double, VectorSize> getEmbedding() { return *embedding; }

  private:
    std::unordered_map<char, std::unique_ptr<RetrievalNode>> children;
    std::optional<std::array<double, VectorSize>> embedding;
  };

  void add(std::string token) {
    rootChildren.insert({token[0], std::make_unique<RetrievalNode>(token)});
  }

  std::unordered_map<char, std::unique_ptr<RetrievalNode>> rootChildren;

public:
  Retrieval(std::vector<std::string> &foundTokens) : rootChildren() {

    for (auto &token : foundTokens) {
      std::cout << token << "\n";
      std::cout << token[0] << "\n";
      add(token);
    }
  }

  Retrieval(Retrieval &&) = delete;
  Retrieval(const Retrieval &) = delete;
  Retrieval &operator=(Retrieval &&) = delete;
  Retrieval &operator=(const Retrieval &) = delete;

  ~Retrieval() = default;

  RetrievalNode *find(std::string token) {
    auto it = rootChildren.find(token[0]);

    if (it == rootChildren.end()) {
      return nullptr;
    }

    return it->second->find(token);
  }

  void adjust(std::string token, std::array<double, VectorSize> &delta) {
    auto node = find(token);

    if (node == std::nullopt) {
      return;
    }

    node->adjust(delta);
  }
};
