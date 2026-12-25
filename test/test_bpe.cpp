// Tests for the `bpe` module (loader/imdb/tokenizer/bpe.cppm).
//
// This file is a *module implementation unit* of `bpe` (note `module bpe;`
// below), so it can reach the module's non-exported helpers:
// generateWordFreqMap, findCommonPair and mergePair.
//
// The tests describe the *intended* behaviour. Some fail against the current
// implementation on purpose; each names the bug it documents:
//
//   BUG-A  generateWordFreqMap keeps the trailing ' ' as part of a word, so a
//          word in the middle of an entry ("low ") and at its end ("low") are
//          counted as different words, and runs of spaces produce " " words.
//   BUG-B  findCommonPair uses unordered_map::insert to store pair counts,
//          which never overwrites, so counts stop growing after the 2nd
//          occurrence and the wrong pair can be chosen.
//   BUG-C  learnBPE performs the merges but always returns an empty set.
//
// Ties between pair frequencies are avoided throughout: findCommonPair picks
// the first maximum in unordered_map iteration order, which is unspecified.

module;

#include <gtest/gtest.h>

#include <list>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

module bpe;

namespace {

using Word = std::list<std::string>;
using Vocab = std::unordered_map<Word, int>;
using Pair = std::pair<std::string, std::string>;

int freqOf(const Vocab &vocab, const Word &word) {
  auto it = vocab.find(word);
  return it == vocab.end() ? 0 : it->second;
}

} // namespace

// ---------- generateWordFreqMap ----------

TEST(BpeWordFreq, SingleWordSplitIntoChars) {
  std::vector<std::string_view> data{"low"};
  Vocab vocab = generateWordFreqMap(data);

  ASSERT_EQ(vocab.size(), 1u);
  EXPECT_EQ(freqOf(vocab, {"l", "o", "w"}), 1);
}

TEST(BpeWordFreq, EverySymbolIsOneChar) {
  std::vector<std::string_view> data{"hello", "world"};
  Vocab vocab = generateWordFreqMap(data);

  for (const auto &[word, freq] : vocab) {
    for (const auto &sym : word) {
      EXPECT_EQ(sym.size(), 1u) << "symbol: '" << sym << "'";
    }
  }
}

TEST(BpeWordFreq, RepeatedEntriesAreCounted) {
  std::vector<std::string_view> data{"low", "low", "low"};
  Vocab vocab = generateWordFreqMap(data);

  ASSERT_EQ(vocab.size(), 1u);
  EXPECT_EQ(freqOf(vocab, {"l", "o", "w"}), 3);
}

TEST(BpeWordFreq, EmptyDatasetGivesEmptyVocab) {
  std::vector<std::string_view> data;
  EXPECT_TRUE(generateWordFreqMap(data).empty());
}

TEST(BpeWordFreq, EmptyEntryGivesEmptyVocab) {
  std::vector<std::string_view> data{""};
  EXPECT_TRUE(generateWordFreqMap(data).empty());
}

// BUG-A: "low " (mid-entry) and "low" (end of entry) become different keys.
TEST(BpeWordFreq, SameWordMidAndEndOfEntryCountedTogether) {
  std::vector<std::string_view> data{"low low"};
  Vocab vocab = generateWordFreqMap(data);

  EXPECT_EQ(vocab.size(), 1u);
  EXPECT_EQ(freqOf(vocab, {"l", "o", "w"}), 2);
}

// BUG-A: whitespace should separate words, never be part of one.
TEST(BpeWordFreq, SpacesAreNotPartOfWords) {
  std::vector<std::string_view> data{"a  b"};
  Vocab vocab = generateWordFreqMap(data);

  for (const auto &[word, freq] : vocab) {
    for (const auto &sym : word) {
      EXPECT_NE(sym, " ") << "word contains a space symbol";
    }
  }
  EXPECT_EQ(freqOf(vocab, {"a"}), 1);
  EXPECT_EQ(freqOf(vocab, {"b"}), 1);
}

// ---------- findCommonPair ----------

TEST(BpeCommonPair, WeightsPairsByWordFrequency) {
  Vocab vocab{{{"a", "b"}, 5}, {{"c", "d"}, 1}};
  EXPECT_EQ(findCommonPair(vocab), Pair("a", "b"));
}

TEST(BpeCommonPair, CountsRepeatsInsideOneWord) {
  // (x,y) occurs twice in the word, (y,x) once.
  Vocab vocab{{{"x", "y", "x", "y"}, 1}};
  EXPECT_EQ(findCommonPair(vocab), Pair("x", "y"));
}

// BUG-B: (a,b) occurs in 4 words (total 4) but its count is capped at 2,
// so (x,y) with frequency 3 wins.
TEST(BpeCommonPair, CountsPairAcrossManyWords) {
  Vocab vocab{
      {{"a", "b", "1"}, 1}, {{"a", "b", "2"}, 1}, {{"a", "b", "3"}, 1},
      {{"a", "b", "4"}, 1}, {{"x", "y"}, 3},
  };
  EXPECT_EQ(findCommonPair(vocab), Pair("a", "b"));
}

TEST(BpeCommonPair, NoPairsAvailableReturnsEmptyPair) {
  Vocab vocab{{{"abc"}, 2}, {{"d"}, 1}};
  EXPECT_EQ(findCommonPair(vocab), Pair("", ""));
}

TEST(BpeCommonPair, EmptyVocabReturnsEmptyPair) {
  Vocab vocab;
  EXPECT_EQ(findCommonPair(vocab), Pair("", ""));
}

// ---------- mergePair ----------

TEST(BpeMerge, MergesAdjacentPair) {
  Vocab vocab{{{"l", "o", "w"}, 1}};
  Vocab merged = mergePair(vocab, {"l", "o"});

  ASSERT_EQ(merged.size(), 1u);
  EXPECT_EQ(freqOf(merged, {"lo", "w"}), 1);
}

TEST(BpeMerge, MergesAllOccurrencesInWord) {
  Vocab vocab{{{"a", "b", "a", "b"}, 1}};
  Vocab merged = mergePair(vocab, {"a", "b"});

  EXPECT_EQ(freqOf(merged, {"ab", "ab"}), 1);
}

TEST(BpeMerge, OverlappingRunsMergeLeftToRight) {
  Vocab vocab{{{"a", "a", "a"}, 1}};
  Vocab merged = mergePair(vocab, {"a", "a"});

  EXPECT_EQ(freqOf(merged, {"aa", "a"}), 1);
}

TEST(BpeMerge, PairOrderMatters) {
  Vocab vocab{{{"a", "b"}, 1}};
  Vocab merged = mergePair(vocab, {"b", "a"});

  EXPECT_EQ(freqOf(merged, {"a", "b"}), 1);
}

TEST(BpeMerge, UnrelatedWordsUnchanged) {
  Vocab vocab{{{"l", "o", "w"}, 2}, {{"n", "e", "w"}, 3}};
  Vocab merged = mergePair(vocab, {"l", "o"});

  EXPECT_EQ(freqOf(merged, {"lo", "w"}), 2);
  EXPECT_EQ(freqOf(merged, {"n", "e", "w"}), 3);
}

TEST(BpeMerge, WordsThatBecomeEqualHaveFrequenciesSummed) {
  Vocab vocab{{{"a", "b"}, 2}, {{"ab"}, 3}};
  Vocab merged = mergePair(vocab, {"a", "b"});

  ASSERT_EQ(merged.size(), 1u);
  EXPECT_EQ(freqOf(merged, {"ab"}), 5);
}

TEST(BpeMerge, InputVocabIsNotModified) {
  Vocab vocab{{{"l", "o", "w"}, 1}};
  Vocab before = vocab;
  (void)mergePair(vocab, {"l", "o"});

  EXPECT_EQ(vocab, before);
}

// ---------- learnBPE ----------

// BUG-C: the learned vocabulary is never returned.
// Merges: (l,o) has freq 4 vs (o,w) 1 -> "lo"; then only (lo,w) -> "low".
TEST(BpeLearn, ReturnsLearnedMerges) {
  std::vector<std::string_view> data{"lo", "lo", "lo", "low"};
  auto learned = learnBPE(data, 2);

  std::unordered_set<std::string> tokens;
  for (auto sv : learned) {
    tokens.emplace(sv);
  }
  EXPECT_TRUE(tokens.contains("lo"));
  EXPECT_TRUE(tokens.contains("low"));
}

TEST(BpeLearn, ZeroMergesDoesNotCrash) {
  std::vector<std::string_view> data{"low", "lower"};
  (void)learnBPE(data, 0);
}

TEST(BpeLearn, MoreMergesThanPossibleDoesNotCrash) {
  std::vector<std::string_view> data{"ab", "ab"};
  (void)learnBPE(data, 50);
}

TEST(BpeLearn, EmptyDatasetDoesNotCrash) {
  std::vector<std::string_view> data;
  (void)learnBPE(data, 5);
}
