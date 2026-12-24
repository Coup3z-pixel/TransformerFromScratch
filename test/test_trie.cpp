// Tests for the `trie` module (db/retrieval.cppm).
//
// These tests describe the *intended* behaviour of Retrieval<N>. Some of them
// fail against the current implementation on purpose; each such test names
// the bug it documents:
//
//   BUG-1  Tokens sharing a prefix are not merged into existing branches, so
//          later tokens are silently dropped ("cat" then "car" loses "car").
//   BUG-2  adjust() does not compile once instantiated. Those tests are only
//          built with -DTRIE_TEST_ADJUST=ON.
//   BUG-3  An empty token reads out of bounds and recurses forever. That test
//          is DISABLED_ so it doesn't take the whole binary down; run it with
//          --gtest_also_run_disabled_tests.
//   BUG-4  find() on a strict prefix of a stored token returns an internal
//          node with no embedding instead of nullptr.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <string>
#include <vector>

import trie;

namespace {

constexpr std::size_t N = 4;
using Trie = Retrieval<N>;

} // namespace

// ---------- Construction / basic lookup ----------

TEST(TrieLookup, SingleCharTokensAreFound) {
  std::vector<std::string> tokens{"1", "2", "3", "4"};
  Trie trie(tokens);

  for (const auto &t : tokens) {
    EXPECT_NE(trie.find(t), nullptr) << "token: " << t;
  }
}

TEST(TrieLookup, SingleMultiCharTokenIsFound) {
  std::vector<std::string> tokens{"hello"};
  Trie trie(tokens);

  EXPECT_NE(trie.find("hello"), nullptr);
}

TEST(TrieLookup, EmptyVocabularyFindsNothing) {
  std::vector<std::string> tokens;
  Trie trie(tokens);

  EXPECT_EQ(trie.find("a"), nullptr);
  EXPECT_EQ(trie.find("anything"), nullptr);
}

TEST(TrieLookup, TokensWithDistinctFirstCharsAreAllFound) {
  std::vector<std::string> tokens{"apple", "banana", "cherry", "x"};
  Trie trie(tokens);

  for (const auto &t : tokens) {
    EXPECT_NE(trie.find(t), nullptr) << "token: " << t;
  }
}

// ---------- Misses ----------

TEST(TrieMiss, UnknownFirstCharReturnsNull) {
  std::vector<std::string> tokens{"cat"};
  Trie trie(tokens);

  EXPECT_EQ(trie.find("dog"), nullptr);
  EXPECT_EQ(trie.find("z"), nullptr);
}

TEST(TrieMiss, LongerThanStoredTokenReturnsNull) {
  std::vector<std::string> tokens{"cat"};
  Trie trie(tokens);

  EXPECT_EQ(trie.find("cats"), nullptr);
  EXPECT_EQ(trie.find("category"), nullptr);
}

TEST(TrieMiss, DivergingSuffixReturnsNull) {
  std::vector<std::string> tokens{"cat"};
  Trie trie(tokens);

  EXPECT_EQ(trie.find("cut"), nullptr);
  EXPECT_EQ(trie.find("cab"), nullptr);
}

// BUG-4: "ca" is only a prefix of "cat", not a token.
TEST(TrieMiss, StrictPrefixOfTokenReturnsNull) {
  std::vector<std::string> tokens{"cat"};
  Trie trie(tokens);

  EXPECT_EQ(trie.find("ca"), nullptr);
  EXPECT_EQ(trie.find("c"), nullptr);
}

// ---------- Shared prefixes ----------

// BUG-1: second token with the same first char is dropped at the root.
TEST(TrieSharedPrefix, SameFirstCharBothFound) {
  std::vector<std::string> tokens{"cat", "car"};
  Trie trie(tokens);

  EXPECT_NE(trie.find("cat"), nullptr);
  EXPECT_NE(trie.find("car"), nullptr);
}

// BUG-1: divergence below the root is also dropped.
TEST(TrieSharedPrefix, DeeperDivergenceBothFound) {
  std::vector<std::string> tokens{"cat", "cab", "cot"};
  Trie trie(tokens);

  EXPECT_NE(trie.find("cat"), nullptr);
  EXPECT_NE(trie.find("cab"), nullptr);
  EXPECT_NE(trie.find("cot"), nullptr);
}

// BUG-1: a chain of tokens that are prefixes of each other.
TEST(TrieSharedPrefix, PrefixChainAllFound) {
  std::vector<std::string> tokens{"a", "ab", "abc"};
  Trie trie(tokens);

  EXPECT_NE(trie.find("a"), nullptr);
  EXPECT_NE(trie.find("ab"), nullptr);
  EXPECT_NE(trie.find("abc"), nullptr);
}

// BUG-1: same chain inserted longest-first. NOTE: this currently passes only
// because BUG-4 masks it — "a" and "ab" are dropped, but find() still returns
// the internal nodes of the "abc" chain. Once BUG-4 is fixed it will catch BUG-1.
TEST(TrieSharedPrefix, PrefixChainReverseOrderAllFound) {
  std::vector<std::string> tokens{"abc", "ab", "a"};
  Trie trie(tokens);

  EXPECT_NE(trie.find("a"), nullptr);
  EXPECT_NE(trie.find("ab"), nullptr);
  EXPECT_NE(trie.find("abc"), nullptr);
}

TEST(TrieSharedPrefix, DuplicateTokenStillFound) {
  std::vector<std::string> tokens{"dog", "dog"};
  Trie trie(tokens);

  EXPECT_NE(trie.find("dog"), nullptr);
}

// ---------- Embeddings ----------

TEST(TrieEmbedding, FreshEmbeddingIsZeroVectorOfSizeN) {
  std::vector<std::string> tokens{"1", "hello"};
  Trie trie(tokens);

  for (const auto &t : tokens) {
    auto *node = trie.find(t);
    ASSERT_NE(node, nullptr) << "token: " << t;

    std::array<double, N> embedding = node->getEmbedding();
    EXPECT_EQ(embedding.size(), N);
    for (double v : embedding) {
      EXPECT_DOUBLE_EQ(v, 0.0) << "token: " << t;
    }
  }
}

TEST(TrieEmbedding, DistinctTokensHaveDistinctNodes) {
  std::vector<std::string> tokens{"1", "2", "hello"};
  Trie trie(tokens);

  auto *a = trie.find("1");
  auto *b = trie.find("2");
  auto *c = trie.find("hello");
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  ASSERT_NE(c, nullptr);

  EXPECT_NE(a, b);
  EXPECT_NE(a, c);
  EXPECT_NE(b, c);
}

TEST(TrieEmbedding, RepeatedLookupReturnsSameNode) {
  std::vector<std::string> tokens{"hello"};
  Trie trie(tokens);

  EXPECT_EQ(trie.find("hello"), trie.find("hello"));
}

// ---------- Edge cases ----------

// BUG-3: crashes (out-of-bounds read + unbounded recursion) in the constructor.
TEST(TrieEdge, DISABLED_EmptyTokenDoesNotCrash) {
  std::vector<std::string> tokens{""};
  Trie trie(tokens);

  EXPECT_EQ(trie.find("a"), nullptr);
}

TEST(TrieEdge, PunctuationAndNonAsciiTokens) {
  std::vector<std::string> tokens{"!?", "\xC3\xA9" /* é in UTF-8 */, "#"};
  Trie trie(tokens);

  for (const auto &t : tokens) {
    EXPECT_NE(trie.find(t), nullptr) << "token: " << t;
  }
}

// ---------- adjust() ----------
// BUG-2: adjust() does not compile when instantiated, so these are opt-in.
#ifdef TRIE_TEST_ADJUST

TEST(TrieAdjust, AddsDeltaElementWise) {
  std::vector<std::string> tokens{"hello"};
  Trie trie(tokens);

  std::array<double, N> delta{1.0, -2.0, 0.5, 3.0};
  trie.adjust("hello", delta);

  auto embedding = trie.find("hello")->getEmbedding();
  for (std::size_t i = 0; i < N; ++i) {
    EXPECT_DOUBLE_EQ(embedding[i], delta[i]);
  }
}

TEST(TrieAdjust, RepeatedAdjustsAccumulate) {
  std::vector<std::string> tokens{"hello"};
  Trie trie(tokens);

  std::array<double, N> delta{1.0, 2.0, 3.0, 4.0};
  trie.adjust("hello", delta);
  trie.adjust("hello", delta);

  auto embedding = trie.find("hello")->getEmbedding();
  for (std::size_t i = 0; i < N; ++i) {
    EXPECT_DOUBLE_EQ(embedding[i], 2 * delta[i]);
  }
}

TEST(TrieAdjust, UnknownTokenIsNoOp) {
  std::vector<std::string> tokens{"hello"};
  Trie trie(tokens);

  std::array<double, N> delta{1.0, 1.0, 1.0, 1.0};
  trie.adjust("nope", delta);

  for (double v : trie.find("hello")->getEmbedding()) {
    EXPECT_DOUBLE_EQ(v, 0.0);
  }
}

TEST(TrieAdjust, OtherTokensUnaffected) {
  std::vector<std::string> tokens{"1", "2"};
  Trie trie(tokens);

  std::array<double, N> delta{5.0, 5.0, 5.0, 5.0};
  trie.adjust("1", delta);

  for (double v : trie.find("2")->getEmbedding()) {
    EXPECT_DOUBLE_EQ(v, 0.0);
  }
}

#endif // TRIE_TEST_ADJUST
