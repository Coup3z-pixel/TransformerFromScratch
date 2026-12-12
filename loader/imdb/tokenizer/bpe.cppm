module;

#include <functional>
#include <iostream>
#include <iterator>
#include <list>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

export module bpe;

template <> struct std::hash<std::list<std::string>> {
  std::size_t operator()(const std::list<std::string> &vs) const noexcept {
    std::size_t seed = vs.size();
    std::hash<std::string> hasher;

    for (const auto &str : vs) {
      // Mix each string's hash into the seed
      seed ^= hasher(str) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    }
    return seed;
  }
};

template <> struct std::hash<std::pair<std::string, std::string>> {
  std::size_t
  operator()(const std::pair<std::string, std::string> &ss) const noexcept {
    std::size_t seed = 2;
    std::hash<std::string> hasher;

    // Mix each string's hash into the seed
    seed ^= hasher(ss.first) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    seed ^= hasher(ss.second) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    return seed;
  }
};

std::pair<std::string, std::string> findCommonPair(
    const std::unordered_map<std::list<std::string>, int> &vocabMap) {

  auto pairFreqMap =
      std::unordered_map<std::pair<std::string, std::string>, int>();
  auto currCommonPair = std::pair<std::string, std::string>();
  int currCommonPairFreq = -1;

  for (const auto &[word, wordFreq] : vocabMap) {
    for (auto it = word.begin(); it != std::prev(word.end()); ++it) {
      auto pair = std::make_pair(*it, *(std::next(it)));

      auto mapIterator = pairFreqMap.find(pair);
      int freq = 0;

      if (mapIterator != pairFreqMap.end()) {
        freq = mapIterator->second;
      }

      freq += wordFreq;

      if (freq > currCommonPairFreq) {
        currCommonPairFreq = freq;
        currCommonPair = pair;
      }

      pairFreqMap.insert({pair, freq});
    }
  }

  std::cout << currCommonPairFreq << "\n";
  std::cout << currCommonPair.first << currCommonPair.second << "\n";

  return currCommonPair;
}

std::unordered_map<std::list<std::string>, int>
mergePair(std::unordered_map<std::list<std::string>, int> &vocabMap,
          const std::pair<std::string, std::string> &mostCommonPair) {
  const auto &[firstToken, secondToken] = mostCommonPair;

  std::unordered_map<std::list<std::string>, int> nextVocab;
  nextVocab.reserve(vocabMap.size());

  for (const auto &[word, freq] : vocabMap) {
    std::list<std::string> merged = word;

    auto substrIt = merged.begin();
    while (substrIt != merged.end()) {
      auto nextIt = std::next(substrIt);
      if (nextIt == merged.end()) {
        break;
      }

      if (*substrIt == firstToken && *nextIt == secondToken) {
        *substrIt += *nextIt;
        merged.erase(nextIt);
      }

      ++substrIt;
    }

    nextVocab[std::move(merged)] += freq;
  }

  return nextVocab;
}

std::unordered_map<std::list<std::string>, int>
generateWordFreqMap(const std::vector<std::string_view> &dataset) {
  auto vocabMap = std::unordered_map<std::list<std::string>, int>();
  std::hash<std::list<std::string>> hasher;

  for (const auto &entry : dataset) {
    std::cout << entry << "\n";
    std::cout << entry.length() << "\n";
    auto word = std::list<std::string>();

    // iterating over each character and splitting via ' '
    for (int c{}; c < entry.length(); c++) {
      word.push_back(std::string(1, entry[c]));

      if (entry[c] == ' ' || c == entry.length() - 1) {

        auto mapIterator = vocabMap.find(word);
        int freq = 0;

        if (mapIterator != vocabMap.end()) {
          freq = mapIterator->second;
        }

        freq++;

        vocabMap[word] = freq;
        word.clear();
      }
    }
  }

  return vocabMap;
}

export std::unordered_set<std::string>
learnBPE(const std::vector<std::string_view> &dataset,
         std::size_t numOfMerges = 40) {

  std::unordered_map<std::list<std::string>, int> vocabMap =
      generateWordFreqMap(dataset);

  for (int i{}; i < numOfMerges; i++) {
    for (const auto &[word, freq] : vocabMap) {
      std::cout << freq << ": ";
      for (auto &token : word) {
        std::cout << token << " ";
      }
      std::cout << "\n";
    }

    auto mostCommonPair = findCommonPair(vocabMap);

    std::cout << mostCommonPair.first << mostCommonPair.second << "\n";
    vocabMap = mergePair(vocabMap, mostCommonPair);
  }

  return std::unordered_set<std::string>();
}
