module;

#include <array>
#include <cassert>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

import charMap;

export module trie;

constexpr int FIRST_CHAR = 0;

export template <std::size_t VectorSize>
class Retrieval {
 private:
  class RetrievalNode {
   public:
    RetrievalNode(const std::string& token, int idx) {
      if (token.length() == idx) {
        embedding = std::array<double, VectorSize>();
      } else {
        children.insert(
            {token[idx], std::make_unique<RetrievalNode>(token, idx + 1)});
      }
    }

    void adjust(std::array<double, VectorSize>& delta) {
      assert(embedding != std::nullopt, "Embedding can't be nullopt");
      for (auto entry : delta) {
        embedding += entry;
      }
    }

    RetrievalNode* find(const std::string& token, int idx = 1) {
      if (token.length() == idx) {
        if (embedding != std::nullopt) {
          return this;
        }
        return nullptr;
      }

      auto it = children.find(token[idx]);

      if (it == children.end()) {
        return nullptr;
      }

      return it->second->find(token, idx + 1);
    }

    void add(const std::string& token, int idx = 1) {
      if (token.length() == idx) {
        embedding = std::array<double, VectorSize>();
        return;
      }

      auto it = children.find(token[idx]);

      if (it != children.end()) {
        it->second->add(token, idx + 1);
      } else {
        insertCurrChar(token, idx);
      }
      return;
    }

    void insertCurrChar(const std::string& token, int currIdx) {
      children.insert({token[currIdx],
                       std::make_unique<RetrievalNode>(token, currIdx + 1)});
    }

    std::array<double, VectorSize> getEmbedding() { return *embedding; }

   private:
    std::unordered_map<char, std::unique_ptr<RetrievalNode>> children;
    std::optional<std::array<double, VectorSize>> embedding;
  };

  void add(const std::string& token) {
    auto it = rootChildren.find(token[FIRST_CHAR]);

    if (it != rootChildren.end()) {
      it->second->add(token);
    } else {
      insertFirstChar(token);
    }
    return;
  }

  void insertFirstChar(const std::string& token) {
    rootChildren.insert(
        {token[FIRST_CHAR], std::make_unique<RetrievalNode>(token, 1)});
  }

  bool emptyString(const std::string& token) { return token.length() == 0; }

  std::unordered_map<char, std::unique_ptr<RetrievalNode>> rootChildren;

 public:
  Retrieval(std::vector<std::string>& foundTokens)
      : rootChildren(), newChildren(7) {
    for (auto& token : foundTokens) {
      if (emptyString(token)) {
        continue;
      }

      add(token);
    }
  }

  Retrieval(Retrieval&&) = delete;
  Retrieval(const Retrieval&) = delete;
  Retrieval& operator=(Retrieval&&) = delete;
  Retrieval& operator=(const Retrieval&) = delete;

  ~Retrieval() = default;

  RetrievalNode* find(std::string token) {
    auto it = rootChildren.find(token[FIRST_CHAR]);

    if (it == rootChildren.end()) {
      return nullptr;
    }

    return it->second->find(token);
  }

  bool adjust(std::string token, std::array<double, VectorSize>& delta) {
    auto node = find(token);

    if (node == nullptr) {
      return false;
    }

    node->adjust(delta);
    return true;
  }
};
