module;

#include <array>
#include <cassert>
#include <cstddef>
#include <memory>
#include <optional>
#include <queue>
#include <string>
#include <vector>

import charMap;

export module trie;

constexpr int FIRST_CHAR = 0;
constexpr int INIT_BUCKETS = 4;

export template <std::size_t VectorSize>
class Retrieval {
 private:
  class RetrievalNode {
   public:
    RetrievalNode(const std::string& token, int idx)
        : charMapChildren(INIT_BUCKETS) {
      if (token.length() == idx) {
        embeddingId = -1;
      } else {
        insertCurrChar(token, idx);
      }
    }

    RetrievalNode* find(const std::string& token, int idx = 1) {
      if (token.length() == idx) {
        if (embeddingId != std::nullopt) {
          return this;
        }
        return nullptr;
      }

      auto nodePtr = charMapChildren.find(token[idx]);

      if (nodePtr == nullptr) {
        return nullptr;
      }

      return nodePtr->find(token, idx + 1);
    }

    void add(const std::string& token, int idx = 1) {
      if (token.length() == idx) {
        embeddingId = 0;
        return;
      }

      auto nodePtr = charMapChildren.find(token[idx]);

      if (nodePtr != nullptr) {
        nodePtr->add(token, idx + 1);
      } else {
        insertCurrChar(token, idx);
      }

      return;
    }

    void insertCurrChar(const std::string& token, int currIdx) {
      auto newNode = RetrievalNode(token, currIdx + 1);
      charMapChildren.insert(token[currIdx], newNode);
    }

    std::size_t getembeddingId() { return *embeddingId; }

   private:
    CharMap<RetrievalNode> charMapChildren;
    std::optional<std::size_t> embeddingId;
  };

  void add(const std::string& token) {
    auto nodePtr = charMapChildren.find(token[FIRST_CHAR]);

    if (nodePtr != nullptr) {
      nodePtr->add(token);
    } else {
      insertFirstChar(token);
    }

    return;
  }

  void insertFirstChar(const std::string& token) {
    auto newNode = RetrievalNode(token, 1);
    charMapChildren.insert(token[FIRST_CHAR], newNode);
  }

  bool emptyString(const std::string& token) { return token.length() == 0; }

  CharMap<RetrievalNode> charMapChildren;

  void flattenTrie() { ; }

 public:
  Retrieval(std::vector<std::string>& foundTokens)
      : charMapChildren(INIT_BUCKETS) {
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
    auto nodePtr = charMapChildren.find(token[FIRST_CHAR]);

    if (nodePtr == nullptr) {
      return nullptr;
    }

    return nodePtr->find(token);
  }
};
