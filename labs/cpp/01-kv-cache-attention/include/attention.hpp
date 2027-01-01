#pragma once

#include <cstddef>
#include <vector>

namespace llm {

// Numerically stable softmax over `n` logits.
void softmax_naive(const float* logits, size_t n, float* out);

// Naive multi-head attention for ONE query token over `len` keys/values.
// q, out: [num_heads, head_dim]; k, v: [len, num_heads, head_dim].
void attention_naive(const float* q, const float* k, const float* v,
                     size_t len, size_t num_heads, size_t head_dim,
                     float* out);

// Fixed-capacity KV cache for all layers (one layer shown here).
// Layout per position: [num_heads, head_dim].
class KVCache {
 public:
  KVCache(size_t num_heads, size_t head_dim, size_t capacity);

  // Append `seq_len` positions. k/v layout: [seq_len, num_heads, head_dim].
  void append(const float* k, const float* v, size_t seq_len);

  size_t length() const { return len_; }
  size_t capacity() const { return cap_; }
  size_t num_heads() const { return heads_; }
  size_t head_dim() const { return head_dim_; }

  const float* key_at(size_t pos) const {
    return k_.data() + pos * heads_ * head_dim_;
  }
  const float* value_at(size_t pos) const {
    return v_.data() + pos * heads_ * head_dim_;
  }

 private:
  size_t heads_;
  size_t head_dim_;
  size_t cap_;
  size_t len_;
  std::vector<float> k_;
  std::vector<float> v_;
};

// Decode step: one query token attends over the whole cache.
// q, out: [num_heads, head_dim].
void attention_decode(const float* q, const KVCache& cache, float* out);

// FlashAttention-style tiled attention for one query token (no mask).
// K/V: [len, num_heads, head_dim].  Keys are processed in blocks of
// `block_size` using online softmax (running max m, running sum l), so the
// score vector never needs to be materialised -- O(len) work, O(block_size)
// scratch memory per head. In production (GPU) the same trick avoids the
// O(n^2) attention matrix, this CPU version shows the math.
void attention_flash(const float* q, const float* k, const float* v,
                     size_t len, size_t num_heads, size_t head_dim,
                     size_t block_size, float* out);

}  // namespace llm
