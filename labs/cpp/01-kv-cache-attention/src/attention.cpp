#include "attention.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace llm {

void softmax_naive(const float* logits, size_t n, float* out) {
  if (n == 0) return;
  float mx = logits[0];
  for (size_t i = 1; i < n; ++i) mx = std::max(mx, logits[i]);
  float sum = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    out[i] = std::exp(logits[i] - mx);
    sum += out[i];
  }
  for (size_t i = 0; i < n; ++i) out[i] /= sum;
}

void attention_naive(const float* q, const float* k, const float* v,
                     size_t len, size_t num_heads, size_t head_dim,
                     float* out) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const size_t stride = num_heads * head_dim;
  std::vector<float> scores(len, 0.0f);
  std::vector<float> probs(len, 0.0f);

  for (size_t h = 0; h < num_heads; ++h) {
    const float* qh = q + h * head_dim;
    for (size_t pos = 0; pos < len; ++pos) {
      const float* kp = k + pos * stride + h * head_dim;
      float s = 0.0f;
      for (size_t d = 0; d < head_dim; ++d) s += qh[d] * kp[d];
      scores[pos] = s * scale;
    }
    softmax_naive(scores.data(), len, probs.data());
    float* oh = out + h * head_dim;
    for (size_t d = 0; d < head_dim; ++d) oh[d] = 0.0f;
    for (size_t pos = 0; pos < len; ++pos) {
      const float* vp = v + pos * stride + h * head_dim;
      const float p = probs[pos];
      for (size_t d = 0; d < head_dim; ++d) oh[d] += p * vp[d];
    }
  }
}

KVCache::KVCache(size_t num_heads, size_t head_dim, size_t capacity)
    : heads_(num_heads),
      head_dim_(head_dim),
      cap_(capacity),
      len_(0),
      k_(capacity * num_heads * head_dim, 0.0f),
      v_(capacity * num_heads * head_dim, 0.0f) {}

void KVCache::append(const float* k, const float* v, size_t seq_len) {
  if (len_ + seq_len > cap_) {
    throw std::out_of_range("KVCache capacity exceeded");
  }
  const size_t offset = len_ * heads_ * head_dim_;
  const size_t count = seq_len * heads_ * head_dim_;
  std::copy(k, k + count, k_.begin() + static_cast<std::ptrdiff_t>(offset));
  std::copy(v, v + count, v_.begin() + static_cast<std::ptrdiff_t>(offset));
  len_ += seq_len;
}

void attention_decode(const float* q, const KVCache& cache, float* out) {
  const size_t num_heads = cache.num_heads();
  const size_t head_dim = cache.head_dim();
  const size_t len = cache.length();
  if (len == 0) {
    std::fill(out, out + num_heads * head_dim, 0.0f);
    return;
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  std::vector<float> scores(len, 0.0f);
  std::vector<float> probs(len, 0.0f);

  for (size_t h = 0; h < num_heads; ++h) {
    const float* qh = q + h * head_dim;
    for (size_t pos = 0; pos < len; ++pos) {
      const float* kp = cache.key_at(pos) + h * head_dim;
      float s = 0.0f;
      for (size_t d = 0; d < head_dim; ++d) s += qh[d] * kp[d];
      scores[pos] = s * scale;
    }
    softmax_naive(scores.data(), len, probs.data());
    float* oh = out + h * head_dim;
    for (size_t d = 0; d < head_dim; ++d) oh[d] = 0.0f;
    for (size_t pos = 0; pos < len; ++pos) {
      const float* vp = cache.value_at(pos) + h * head_dim;
      const float p = probs[pos];
      for (size_t d = 0; d < head_dim; ++d) oh[d] += p * vp[d];
    }
  }
}

void attention_flash(const float* q, const float* k, const float* v,
                     size_t len, size_t num_heads, size_t head_dim,
                     size_t block_size, float* out) {
  if (block_size == 0) block_size = 1;
  if (len == 0) {
    std::fill(out, out + num_heads * head_dim, 0.0f);
    return;
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const size_t stride = num_heads * head_dim;
  const float neg_inf = -std::numeric_limits<float>::infinity();

  std::vector<float> acc(head_dim, 0.0f);
  std::vector<float> scores(block_size, 0.0f);

  for (size_t h = 0; h < num_heads; ++h) {
    const float* qh = q + h * head_dim;
    float* oh = out + h * head_dim;
    std::fill(acc.begin(), acc.end(), 0.0f);
    float m = neg_inf;  // running max of scores
    float l = 0.0f;     // running sum of exp(score - m)

    for (size_t start = 0; start < len; start += block_size) {
      const size_t n = std::min(block_size, len - start);
      float block_max = neg_inf;
      for (size_t j = 0; j < n; ++j) {
        const float* kj = k + (start + j) * stride + h * head_dim;
        float s = 0.0f;
        for (size_t d = 0; d < head_dim; ++d) s += qh[d] * kj[d];
        s *= scale;
        scores[j] = s;
        block_max = std::max(block_max, s);
      }
      const float new_m = std::max(m, block_max);
      const float alpha = (m == neg_inf) ? 0.0f : std::exp(m - new_m);
      for (size_t d = 0; d < head_dim; ++d) acc[d] *= alpha;

      float p_sum = 0.0f;
      for (size_t j = 0; j < n; ++j) {
        const float p = std::exp(scores[j] - new_m);
        p_sum += p;
        const float* vj = v + (start + j) * stride + h * head_dim;
        for (size_t d = 0; d < head_dim; ++d) acc[d] += p * vj[d];
      }
      l = l * alpha + p_sum;
      m = new_m;
    }
    const float inv_l = 1.0f / l;
    for (size_t d = 0; d < head_dim; ++d) oh[d] = acc[d] * inv_l;
  }
}

}  // namespace llm
