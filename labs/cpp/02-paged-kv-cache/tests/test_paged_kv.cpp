#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "paged_kv.h"

using llm::BlockPool;
using llm::PagedKVCache;
using llm::paged_attention_decode;
using llm::reference_attention;

namespace {

// deterministic token payload: k[i] = t*100 + i, v[i] = -(t*100 + i)
void push_token(PagedKVCache& cache, int seq, int t) {
  const int S = cache.num_kv_heads() * cache.head_dim();
  std::vector<float> k(static_cast<std::size_t>(S)), v(static_cast<std::size_t>(S));
  for (int i = 0; i < S; ++i) {
    k[static_cast<std::size_t>(i)] = static_cast<float>(t * 100 + i);
    v[static_cast<std::size_t>(i)] = -static_cast<float>(t * 100 + i);
  }
  ASSERT_TRUE(cache.append(seq, k.data(), v.data()));
}

// deterministic small pseudo-random payload in [-1, 1)
std::vector<float> rand_vec(std::uint32_t& state, int n) {
  std::vector<float> out(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    state = state * 1664525u + 1013904223u;
    out[static_cast<std::size_t>(i)] = static_cast<float>((state >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
  }
  return out;
}

void fill_random(PagedKVCache& cache, int seq, int len, std::uint32_t& state) {
  const int S = cache.num_kv_heads() * cache.head_dim();
  for (int t = 0; t < len; ++t) {
    auto k = rand_vec(state, S);
    auto v = rand_vec(state, S);
    ASSERT_TRUE(cache.append(seq, k.data(), v.data()));
  }
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  EXPECT_EQ(a.size(), b.size());
  float m = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

}  // namespace

TEST(BlockPool, AllocateShareRelease) {
  BlockPool pool(3, 4);
  EXPECT_EQ(pool.num_free(), 3);
  int a = pool.allocate();
  int b = pool.allocate();
  EXPECT_EQ(a, 0);
  EXPECT_EQ(b, 1);
  EXPECT_EQ(pool.refcount(a), 1);
  EXPECT_EQ(pool.num_free(), 1);

  pool.share(a);
  EXPECT_EQ(pool.refcount(a), 2);
  EXPECT_FALSE(pool.release(a));  // still referenced once
  EXPECT_EQ(pool.refcount(a), 1);
  EXPECT_TRUE(pool.release(a));   // now free
  EXPECT_EQ(pool.refcount(a), 0);
  EXPECT_EQ(pool.num_free(), 2);

  int c = pool.allocate();  // LIFO: reuses most recently freed block
  EXPECT_EQ(c, a);
  EXPECT_EQ(pool.num_free(), 1);
  pool.release(b);
  pool.release(c);
  EXPECT_EQ(pool.num_free(), 3);
  EXPECT_THROW(pool.release(b), std::logic_error);  // double free is caught
}

TEST(BlockPool, ExhaustionReturnsMinusOne) {
  BlockPool pool(2, 8);
  EXPECT_GE(pool.allocate(), 0);
  EXPECT_GE(pool.allocate(), 0);
  EXPECT_EQ(pool.allocate(), -1);
  EXPECT_EQ(pool.num_free(), 0);
}

TEST(PagedKVCache, AppendAllocatesBlocksAndGathers) {
  PagedKVCache cache(8, 4, 2, 3);  // block_size=4, 2 kv heads, head_dim=3
  ASSERT_TRUE(cache.create_sequence(1));
  EXPECT_FALSE(cache.create_sequence(1));  // duplicate id
  for (int t = 0; t < 10; ++t) push_token(cache, 1, t);

  EXPECT_EQ(cache.length(1), 10);
  ASSERT_EQ(cache.block_table(1).size(), 3u);  // ceil(10/4)
  EXPECT_EQ(cache.pool().num_free(), 8 - 3);

  auto gk = cache.gather_k(1);
  auto gv = cache.gather_v(1);
  const int S = 6;
  ASSERT_EQ(gk.size(), 10u * S);
  for (int t = 0; t < 10; ++t) {
    for (int i = 0; i < S; ++i) {
      EXPECT_FLOAT_EQ(gk[static_cast<std::size_t>(t * S + i)], static_cast<float>(t * 100 + i));
      EXPECT_FLOAT_EQ(gv[static_cast<std::size_t>(t * S + i)], -static_cast<float>(t * 100 + i));
    }
  }
}

TEST(PagedKVCache, ForkSharesBlocksAndAppendTriggersCopyOnWrite) {
  PagedKVCache cache(8, 4, 1, 2);
  ASSERT_TRUE(cache.create_sequence(1));
  for (int t = 0; t < 5; ++t) push_token(cache, 1, t);  // blocks [b0(full), b1(1 used)]
  const auto t1_before = cache.block_table(1);
  ASSERT_EQ(t1_before.size(), 2u);
  const int b0 = t1_before[0], b1 = t1_before[1];
  const int free_before = cache.pool().num_free();

  ASSERT_TRUE(cache.fork(1, 2));
  EXPECT_FALSE(cache.fork(1, 2));       // child already exists
  EXPECT_FALSE(cache.fork(99, 3));      // unknown parent
  EXPECT_EQ(cache.block_table(2), t1_before);
  EXPECT_EQ(cache.pool().refcount(b0), 2);
  EXPECT_EQ(cache.pool().refcount(b1), 2);
  EXPECT_EQ(cache.pool().num_free(), free_before);  // sharing costs no new blocks
  EXPECT_EQ(cache.length(2), 5);

  // First append on seq 2 hits the shared tail block b1 -> copy-on-write
  push_token(cache, 2, 5);
  const auto t2 = cache.block_table(2);
  ASSERT_EQ(t2.size(), 2u);
  EXPECT_EQ(t2[0], b0);              // full blocks stay shared
  EXPECT_NE(t2[1], b1);              // tail block was copied
  EXPECT_EQ(cache.pool().refcount(b0), 2);
  EXPECT_EQ(cache.pool().refcount(b1), 1);  // seq 1 is now the only owner
  EXPECT_EQ(cache.pool().num_free(), free_before - 1);

  push_token(cache, 2, 6);
  push_token(cache, 2, 7);  // fills the copied block exactly (slots 1..3)
  EXPECT_EQ(cache.length(2), 8);
  EXPECT_EQ(cache.block_table(2).size(), 2u);
  push_token(cache, 2, 8);  // crosses a block boundary -> fresh block from pool
  EXPECT_EQ(cache.block_table(2).size(), 3u);
  EXPECT_EQ(cache.pool().num_free(), free_before - 2);

  // seq 1 is untouched by all of seq 2's appends
  auto gk1 = cache.gather_k(1);
  ASSERT_EQ(gk1.size(), 5u * 2u);
  for (int t = 0; t < 5; ++t)
    for (int i = 0; i < 2; ++i)
      EXPECT_FLOAT_EQ(gk1[static_cast<std::size_t>(t * 2 + i)], static_cast<float>(t * 100 + i));

  // seq 2 has the right tokens everywhere (prefix from fork + new appends)
  auto gk2 = cache.gather_k(2);
  ASSERT_EQ(gk2.size(), 9u * 2u);
  for (int t = 0; t < 9; ++t)
    for (int i = 0; i < 2; ++i)
      EXPECT_FLOAT_EQ(gk2[static_cast<std::size_t>(t * 2 + i)], static_cast<float>(t * 100 + i));

  // append to seq 1: its tail b1 now has refcount 1 -> in-place write, no copy
  push_token(cache, 1, 9);
  EXPECT_EQ(cache.length(1), 6);
  EXPECT_EQ(cache.block_table(1)[1], b1);
  EXPECT_EQ(cache.pool().num_free(), free_before - 2);
}

TEST(PagedKVCache, CopyOnWriteOomLeavesStateConsistent) {
  PagedKVCache cache(2, 2, 1, 2);
  ASSERT_TRUE(cache.create_sequence(1));
  push_token(cache, 1, 0);
  push_token(cache, 1, 1);
  push_token(cache, 1, 2);  // uses the only 2 blocks: [b0(full), b1(1 used)]
  ASSERT_EQ(cache.pool().num_free(), 0);
  ASSERT_TRUE(cache.fork(1, 2));

  const int S = 2;
  std::vector<float> k(S, 1.0f), v(S, 1.0f);
  EXPECT_FALSE(cache.append(2, k.data(), v.data()));  // COW needs a free block -> OOM
  EXPECT_EQ(cache.length(2), 3);                      // unchanged
  EXPECT_EQ(cache.pool().refcount(cache.block_table(1)[1]), 2);
  EXPECT_EQ(cache.pool().num_free(), 0);

  cache.release_sequence(1);
  EXPECT_EQ(cache.pool().num_free(), 0);  // seq 2 still holds both blocks
  cache.release_sequence(2);
  EXPECT_EQ(cache.pool().num_free(), 2);  // everything returned, no leak
}

TEST(PagedKVCache, ReleaseSequenceReturnsAllBlocks) {
  PagedKVCache cache(10, 4, 2, 4);
  ASSERT_TRUE(cache.create_sequence(1));
  for (int t = 0; t < 10; ++t) push_token(cache, 1, t);
  ASSERT_EQ(cache.pool().num_free(), 7);
  cache.release_sequence(1);
  EXPECT_EQ(cache.pool().num_free(), 10);
  cache.release_sequence(1);  // idempotent
  EXPECT_EQ(cache.pool().num_free(), 10);
}

TEST(PagedAttention, MatchesContiguousReferenceForVariousLengths) {
  const int Hkv = 2, Hq = 4, D = 8;
  const int lens[] = {1, 3, 4, 5, 10, 13};
  for (int len : lens) {
    PagedKVCache cache(16, 4, Hkv, D);
    ASSERT_TRUE(cache.create_sequence(7));
    std::uint32_t state = 42u + static_cast<std::uint32_t>(len);
    fill_random(cache, 7, len, state);
    auto q = rand_vec(state, Hq * D);

    auto got = paged_attention_decode(cache, 7, q);
    auto k = cache.gather_k(7);
    auto v = cache.gather_v(7);
    auto ref = reference_attention(q, Hq, k, v, len, Hkv, D);
    ASSERT_EQ(got.size(), ref.size());
    EXPECT_LT(max_abs_diff(got, ref), 1e-5f) << "len=" << len;
  }
}

TEST(PagedAttention, SingleTokenReturnsItsValueVector) {
  const int Hkv = 1, Hq = 2, D = 4;
  PagedKVCache cache(4, 4, Hkv, D);
  ASSERT_TRUE(cache.create_sequence(1));
  std::vector<float> k = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> v = {0.5f, -1.0f, 2.0f, 0.25f};
  ASSERT_TRUE(cache.append(1, k.data(), v.data()));
  std::vector<float> q(static_cast<std::size_t>(Hq * D), 0.3f);
  auto out = paged_attention_decode(cache, 1, q);
  for (int h = 0; h < Hq; ++h)
    for (int d = 0; d < D; ++d)
      EXPECT_NEAR(out[static_cast<std::size_t>(h * D + d)], v[static_cast<std::size_t>(d)], 1e-6f);
}

TEST(PagedAttention, ForkedSequencesAttendOverTheirOwnTokens) {
  const int Hkv = 1, Hq = 2, D = 4;
  PagedKVCache cache(8, 3, Hkv, D);
  ASSERT_TRUE(cache.create_sequence(1));
  std::uint32_t state = 7u;
  fill_random(cache, 1, 4, state);  // blocks [b0(full,3), b1(1 used)]
  ASSERT_TRUE(cache.fork(1, 2));
  fill_random(cache, 2, 3, state);  // COW + new block; seq 2 len = 7, seq 1 len = 4

  auto q = rand_vec(state, Hq * D);
  for (int seq : {1, 2}) {
    auto got = paged_attention_decode(cache, seq, q);
    auto ref = reference_attention(q, Hq, cache.gather_k(seq), cache.gather_v(seq),
                                   cache.length(seq), Hkv, D);
    EXPECT_LT(max_abs_diff(got, ref), 1e-5f) << "seq=" << seq;
  }
}

TEST(ReferenceAttention, ZeroQueryGivesUniformAverageOfValues) {
  const int Hq = 1, Hkv = 1, D = 2, len = 4;
  std::vector<float> q(2, 0.0f);
  std::vector<float> k(len * D, 0.0f);
  std::vector<float> v = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  auto out = reference_attention(q, Hq, k, v, len, Hkv, D);
  EXPECT_NEAR(out[0], 4.0f, 1e-6f);  // mean of {1,3,5,7}
  EXPECT_NEAR(out[1], 5.0f, 1e-6f);  // mean of {2,4,6,8}
}
