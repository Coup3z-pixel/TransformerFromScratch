// Latency benchmarks for the Retrieval trie (db/retrieval.cppm).
//
// Build in Release for meaningful numbers:
//   cmake -S . -B build-bench -G Ninja -DCMAKE_BUILD_TYPE=Release
//   cmake --build build-bench --target bench_retrieval
//   ./build-bench/bench_retrieval
//
// TODO: add BM_Adjust once RetrievalNode::adjust() compiles (it currently does
// `embedding += entry` on an optional<array>, see BUG-2 in test_trie.cpp).

#include <benchmark/benchmark.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

import trie;

namespace {

constexpr std::size_t kDefaultVectorSize = 64;
constexpr std::uint32_t kSeed = 0xC0FFEE;

std::vector<std::string> makeVocab(std::size_t count, std::size_t minLen,
                                   std::size_t maxLen,
                                   std::uint32_t seed = kSeed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<std::size_t> lenDist(minLen, maxLen);
  std::uniform_int_distribution<int> charDist('a', 'z');

  std::vector<std::string> vocab;
  vocab.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    std::string token(lenDist(rng), '\0');
    for (auto &c : token) {
      c = static_cast<char>(charDist(rng));
    }
    vocab.push_back(std::move(token));
  }
  return vocab;
}

// Queries guaranteed (or overwhelmingly likely) to miss, mixing three kinds:
// unknown first char, token + extra suffix, and strict prefix of a token.
std::vector<std::string> makeMisses(const std::vector<std::string> &vocab) {
  std::vector<std::string> misses;
  misses.reserve(vocab.size());
  for (std::size_t i = 0; i < vocab.size(); ++i) {
    const auto &t = vocab[i];
    switch (i % 3) {
    case 0: { // uppercase first char never appears in the vocab
      std::string q = t;
      q[0] = static_cast<char>('A' + (i % 26));
      misses.push_back(std::move(q));
      break;
    }
    case 1: // longer than any stored path through this token
      misses.push_back(t + "#");
      break;
    default: // strict prefix (may occasionally hit if it is also a token)
      misses.push_back(t.size() > 1 ? t.substr(0, t.size() - 1) : t + "#");
      break;
    }
  }
  return misses;
}

std::vector<std::string> shuffled(std::vector<std::string> v) {
  std::mt19937 rng(kSeed + 1);
  std::shuffle(v.begin(), v.end(), rng);
  return v;
}

} // namespace

// ---------- Construction ----------

static void BM_Construct(benchmark::State &state) {
  auto vocab = makeVocab(static_cast<std::size_t>(state.range(0)), 2, 12);
  for (auto _ : state) {
    Retrieval<kDefaultVectorSize> trie(vocab);
    benchmark::DoNotOptimize(&trie);
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * state.range(0));
}
BENCHMARK(BM_Construct)
    ->RangeMultiplier(10)
    ->Range(1'000, 100'000)
    ->Unit(benchmark::kMillisecond);

template <std::size_t VectorSize>
static void BM_Construct_EmbeddingSize(benchmark::State &state) {
  auto vocab = makeVocab(10'000, 2, 12);
  for (auto _ : state) {
    Retrieval<VectorSize> trie(vocab);
    benchmark::DoNotOptimize(&trie);
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * vocab.size());
}
BENCHMARK(BM_Construct_EmbeddingSize<16>)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_Construct_EmbeddingSize<64>)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_Construct_EmbeddingSize<512>)->Unit(benchmark::kMillisecond);

// ---------- Lookup ----------

static void BM_FindHit(benchmark::State &state) {
  auto vocab = makeVocab(static_cast<std::size_t>(state.range(0)), 2, 12);
  Retrieval<kDefaultVectorSize> trie(vocab);
  auto queries = shuffled(vocab);

  std::size_t i = 0;
  for (auto _ : state) {
    auto *node = trie.find(queries[i]);
    benchmark::DoNotOptimize(node);
    if (++i == queries.size()) {
      i = 0;
    }
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_FindHit)->RangeMultiplier(10)->Range(1'000, 100'000);

static void BM_FindMiss(benchmark::State &state) {
  auto vocab = makeVocab(static_cast<std::size_t>(state.range(0)), 2, 12);
  Retrieval<kDefaultVectorSize> trie(vocab);
  auto queries = shuffled(makeMisses(vocab));

  std::size_t i = 0;
  for (auto _ : state) {
    auto *node = trie.find(queries[i]);
    benchmark::DoNotOptimize(node);
    if (++i == queries.size()) {
      i = 0;
    }
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_FindMiss)->RangeMultiplier(10)->Range(1'000, 100'000);

static void BM_FindByTokenLength(benchmark::State &state) {
  const auto len = static_cast<std::size_t>(state.range(0));
  auto vocab = makeVocab(10'000, len, len);
  Retrieval<kDefaultVectorSize> trie(vocab);
  auto queries = shuffled(vocab);

  std::size_t i = 0;
  for (auto _ : state) {
    auto *node = trie.find(queries[i]);
    benchmark::DoNotOptimize(node);
    if (++i == queries.size()) {
      i = 0;
    }
  }
  state.SetItemsProcessed(state.iterations());
  state.counters["chars"] = static_cast<double>(len);
}
BENCHMARK(BM_FindByTokenLength)->Arg(1)->Arg(4)->Arg(16)->Arg(64);
