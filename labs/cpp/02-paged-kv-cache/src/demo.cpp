#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "paged_kv.h"

using llm::PagedKVCache;

static std::vector<float> rand_vec(std::uint32_t& s, int n) {
  std::vector<float> out(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    out[static_cast<std::size_t>(i)] = static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
  }
  return out;
}

static void push(PagedKVCache& c, int seq, int n, std::uint32_t& s) {
  int S = c.num_kv_heads() * c.head_dim();
  for (int i = 0; i < n; ++i) {
    auto k = rand_vec(s, S);
    auto v = rand_vec(s, S);
    c.append(seq, k.data(), v.data());
  }
}

static void print_table(const PagedKVCache& c, int seq) {
  std::printf("    seq %d: len=%d blocks=[", seq, c.length(seq));
  for (std::size_t i = 0; i < c.block_table(seq).size(); ++i) {
    int b = c.block_table(seq)[i];
    std::printf("%s%d(rc=%d)", i ? " " : "", b, c.pool().refcount(b));
  }
  std::printf("]\n");
}

static void print_refcounts(const PagedKVCache& c) {
  std::printf("    pool: free=%d/%d refcounts={", c.pool().num_free(), c.pool().num_blocks());
  bool first = true;
  for (int b = 0; b < c.pool().num_blocks(); ++b) {
    if (c.pool().refcount(b) == 0) continue;
    std::printf("%s%d:%d", first ? "" : ", ", b, c.pool().refcount(b));
    first = false;
  }
  std::printf("}\n");
}

int main() {
  const int Hkv = 2, Hq = 4, D = 8, BS = 4;
  PagedKVCache cache(16, BS, Hkv, D);
  std::uint32_t state = 1234u;

  std::printf("[paged-kv] block_size=%d num_blocks=%d kv_heads=%d q_heads=%d head_dim=%d\n", BS,
              cache.pool().num_blocks(), Hkv, Hq, D);

  cache.create_sequence(1);
  push(cache, 1, 10, state);  // 10 tokens -> 3 blocks (last one has 2/4 slots used)
  std::printf("  step 1: prefill seq 1 with 10 tokens\n");
  print_table(cache, 1);
  print_refcounts(cache);

  cache.fork(1, 2);  // parallel-sampling style fork: seq 2 shares every block
  std::printf("  step 2: fork seq 1 -> seq 2 (no new blocks, refcounts become 2)\n");
  print_table(cache, 2);
  print_refcounts(cache);

  push(cache, 2, 3, state);  // first append copies the shared tail block (COW)
  std::printf("  step 3: append 3 tokens to seq 2 (copy-on-write on the shared tail block)\n");
  print_table(cache, 1);
  print_table(cache, 2);
  print_refcounts(cache);

  std::printf("  decode: paged online-softmax attention vs contiguous reference\n");
  for (int seq : {1, 2}) {
    auto q = rand_vec(state, Hq * D);
    auto got = llm::paged_attention_decode(cache, seq, q);
    auto ref = llm::reference_attention(q, Hq, cache.gather_k(seq), cache.gather_v(seq),
                                        cache.length(seq), Hkv, D);
    float md = 0.0f;
    for (std::size_t i = 0; i < got.size(); ++i) md = std::max(md, std::fabs(got[i] - ref[i]));
    std::printf("    seq %d len=%2d: max_abs_err=%.3e\n", seq, cache.length(seq), md);
  }

  int used_slots = 0;
  for (int b = 0; b < cache.pool().num_blocks(); ++b)
    if (cache.pool().refcount(b) > 0) used_slots += BS;
  int live_tokens = cache.length(1) + cache.length(2);
  std::printf("  note: live tokens=%d, physical slots allocated=%d (block rounding + COW copy)\n",
              live_tokens, used_slots);
  return 0;
}
