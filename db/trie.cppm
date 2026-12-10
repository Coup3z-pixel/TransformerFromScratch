module;

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

export module trie;

export template <std::size_t VectorSize> class Trie {
public:
  Trie(std::vector<std::string> foundTokens) : root() {
    for (auto &token : foundTokens) {
      add(token);
    }
  }

  Trie(Trie &&) = delete;
  Trie(const Trie &) = delete;
  Trie &operator=(Trie &&) = delete;
  Trie &operator=(const Trie &) = delete;

  ~Trie() = default;

private:
  void add(std::string token) { root.add(token); }

  void adjust(std::string token, std::array<double, VectorSize> delta) {
    root.find(token).adjust(delta);
  }

  std::array<double, VectorSize> get(const std::string &token) {
    root.find(token).getVector();
  }

  class TrieNode {
  public:
    TrieNode() {
      children = std::unordered_map<char, std::unique_ptr<TrieNode>>();
      vector = std::array<double, VectorSize>();
    }

    void add(const std::string &token, int idx = 0) {
      if (idx >= token.length()) {
        return;
      }

      auto newChildNode = TrieNode();
      children.insert({token[idx], newChildNode});
      newChildNode.add(token, idx + 1);
    }

    std::optional<TrieNode> find(const std::string &token, int idx = 0) {
      if (idx >= token.length() || !children.contains(token[idx])) {
        return std::nullopt;
      }

      auto childNode = children.find(token[idx]);
      return childNode.find(token, idx + 1);
    }

    void adjust(const std::array<double, VectorSize> &delta) {
      for (auto element : vector) {
        vector += delta;
      }
    }

    std::array<double, VectorSize> getVector() { return vector; }

  private:
    std::array<double, VectorSize> vector;
    std::unordered_map<char, std::unique_ptr<TrieNode>> children;
  };

  TrieNode root;
};
