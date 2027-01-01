#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

#include "attention.hpp"

namespace {

using llm::KVCache;
using llm::attention_decode;
using llm::attention_flash;
using llm::attention_naive;
using llm::softmax_naive;

struct RandomData {
  std::vector<float> q;
  std::vector<float> k;
  std::vector<float> v;
};

RandomData make_random(size_t len, size_t heads, size_t dim, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  RandomData d;
  d.q.resize(heads * dim);
  d.k.resize(len * heads * dim);
  d.v.resize(len * heads * dim);
  for (auto& x : d.q) x = dist(rng);
  for (auto& x : d.k) x = dist(rng);
  for (auto& x : d.v) x = dist(rng);
  return d;
}

void expect_all_near(const std::vector<float>& a, const std::vector<float>& b, float tol) {
  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    EXPECT_NEAR(a[i], b[i], tol) << "index " << i;
  }
}

TEST(Softmax, SumsToOneAndIsStable) {
  std::vector<float> logits = {1.0f, 2.0f, 3.0f, 1000.0f};
  std::vector<float> out(logits.size());
  softmax_naive(logits.data(), logits.size(), out.data());
  float sum = 0.0f;
  for (float p : out) {
    EXPECT_GE(p, 0.0f);
    EXPECT_TRUE(std::isfinite(p));
    sum += p;
  }
  EXPECT_NEAR(sum, 1.0f, 1e-6f);
  EXPECT_NEAR(out[3], 1.0f, 1e-6f);  // dominant logit gets probability ~1
}

TEST(FlashAttention, MatchesNaiveForVariousBlockSizes) {
  for (size_t len : {1u, 5u, 17u}) {
    RandomData d = make_random(len, 2, 4, 100 + static_cast<unsigned>(len));
    std::vector<float> naive(2 * 4);
    attention_naive(d.q.data(), d.k.data(), d.v.data(), len, 2, 4, naive.data());
    for (size_t block : {1u, 3u, 8u}) {
      std::vector<float> flash(2 * 4);
      attention_flash(d.q.data(), d.k.data(), d.v.data(), len, 2, 4, block, flash.data());
      expect_all_near(naive, flash, 1e-5f);
    }
  }
}

TEST(KVCache, DecodeMatchesNaiveWithChunkedAppend) {
  const size_t len = 7, heads = 2, dim = 4;
  RandomData d = make_random(len, heads, dim, 7);

  std::vector<float> naive(heads * dim);
  attention_naive(d.q.data(), d.k.data(), d.v.data(), len, heads, dim, naive.data());

  KVCache cache(heads, dim, 10);
  cache.append(d.k.data(), d.v.data(), 3);
  cache.append(d.k.data() + 3 * heads * dim, d.v.data() + 3 * heads * dim, 4);
  ASSERT_EQ(cache.length(), len);

  std::vector<float> decoded(heads * dim);
  attention_decode(d.q.data(), cache, decoded.data());
  expect_all_near(naive, decoded, 1e-5f);
}

TEST(KVCache, OverflowThrows) {
  KVCache cache(1, 4, 4);
  std::vector<float> buf(5 * 4, 0.0f);
  EXPECT_THROW(cache.append(buf.data(), buf.data(), 5), std::out_of_range);
  EXPECT_EQ(cache.length(), 0u);
}

TEST(KVCache, DecodeOnEmptyCacheReturnsZeros) {
  KVCache cache(2, 4, 4);
  std::vector<float> q(8, 1.0f);
  std::vector<float> out(8, -1.0f);
  attention_decode(q.data(), cache, out.data());
  for (float x : out) EXPECT_FLOAT_EQ(x, 0.0f);
}

}  // namespace
