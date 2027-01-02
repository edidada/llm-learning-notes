#include "paged_kv.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace llm {

// ----------------------------- BlockPool -----------------------------

BlockPool::BlockPool(int num_blocks, int block_size)
    : num_blocks_(num_blocks), block_size_(block_size), refcount_(num_blocks, 0) {
  if (num_blocks <= 0 || block_size <= 0) throw std::invalid_argument("pool sizes must be > 0");
  free_list_.reserve(static_cast<std::size_t>(num_blocks));
  for (int b = num_blocks - 1; b >= 0; --b) free_list_.push_back(b);  // pops 0 first
}

int BlockPool::allocate() {
  if (free_list_.empty()) return -1;
  int b = free_list_.back();
  free_list_.pop_back();
  refcount_[static_cast<std::size_t>(b)] = 1;
  return b;
}

void BlockPool::share(int block) { refcount_.at(static_cast<std::size_t>(block)) += 1; }

bool BlockPool::release(int block) {
  int& rc = refcount_.at(static_cast<std::size_t>(block));
  if (rc <= 0) throw std::logic_error("release of a block with refcount 0");
  rc -= 1;
  if (rc == 0) {
    free_list_.push_back(block);
    return true;
  }
  return false;
}

// ----------------------------- PagedKVCache -----------------------------

PagedKVCache::PagedKVCache(int num_blocks, int block_size, int num_kv_heads, int head_dim)
    : pool_(num_blocks, block_size),
      num_kv_heads_(num_kv_heads),
      head_dim_(head_dim),
      token_stride_(num_kv_heads * head_dim),
      k_data_(static_cast<std::size_t>(num_blocks) * block_size * token_stride_, 0.0f),
      v_data_(static_cast<std::size_t>(num_blocks) * block_size * token_stride_, 0.0f) {}

float* PagedKVCache::k_mut(int block, int slot) {
  return k_data_.data() + (static_cast<std::size_t>(block) * block_size() + slot) * token_stride_;
}
float* PagedKVCache::v_mut(int block, int slot) {
  return v_data_.data() + (static_cast<std::size_t>(block) * block_size() + slot) * token_stride_;
}
const float* PagedKVCache::k_ptr(int block, int slot) const {
  return k_data_.data() + (static_cast<std::size_t>(block) * block_size() + slot) * token_stride_;
}
const float* PagedKVCache::v_ptr(int block, int slot) const {
  return v_data_.data() + (static_cast<std::size_t>(block) * block_size() + slot) * token_stride_;
}

bool PagedKVCache::copy_block(int src, int dst) {
  const std::size_t n = static_cast<std::size_t>(block_size()) * token_stride_;
  std::copy_n(k_data_.data() + static_cast<std::size_t>(src) * n, n,
              k_data_.data() + static_cast<std::size_t>(dst) * n);
  std::copy_n(v_data_.data() + static_cast<std::size_t>(src) * n, n,
              v_data_.data() + static_cast<std::size_t>(dst) * n);
  return true;
}

bool PagedKVCache::create_sequence(int seq) {
  if (seqs_.count(seq) != 0) return false;
  seqs_.emplace(seq, Sequence{});
  return true;
}

bool PagedKVCache::append(int seq, const float* k, const float* v) {
  auto it = seqs_.find(seq);
  if (it == seqs_.end()) return false;
  Sequence& s = it->second;
  const int bs = block_size();
  const int offset = s.len % bs;

  if (offset == 0) {
    // block boundary: take a fresh block
    int b = pool_.allocate();
    if (b < 0) return false;  // OOM: preemption / swap is the vLLM answer; we just fail
    s.blocks.push_back(b);
  } else {
    int tail = s.blocks.back();
    if (pool_.refcount(tail) > 1) {
      // copy-on-write: the tail block is shared with another sequence
      int nb = pool_.allocate();
      if (nb < 0) return false;
      copy_block(tail, nb);
      pool_.release(tail);
      s.blocks.back() = nb;
    }
  }

  int b = s.blocks.back();
  int slot = s.len % bs;
  std::copy_n(k, token_stride_, k_mut(b, slot));
  std::copy_n(v, token_stride_, v_mut(b, slot));
  s.len += 1;
  return true;
}

bool PagedKVCache::fork(int parent, int child) {
  auto it = seqs_.find(parent);
  if (it == seqs_.end() || seqs_.count(child) != 0) return false;
  Sequence c;
  c.len = it->second.len;
  c.blocks = it->second.blocks;
  for (int b : c.blocks) pool_.share(b);
  seqs_.emplace(child, std::move(c));
  return true;
}

void PagedKVCache::release_sequence(int seq) {
  auto it = seqs_.find(seq);
  if (it == seqs_.end()) return;
  for (int b : it->second.blocks) pool_.release(b);
  seqs_.erase(it);
}

std::vector<float> PagedKVCache::gather_k(int seq) const {
  const Sequence& s = seqs_.at(seq);
  std::vector<float> out(static_cast<std::size_t>(s.len) * token_stride_);
  const int bs = block_size();
  for (int pos = 0; pos < s.len; ++pos) {
    const float* src = k_ptr(s.blocks[static_cast<std::size_t>(pos / bs)], pos % bs);
    std::copy_n(src, token_stride_, out.data() + static_cast<std::size_t>(pos) * token_stride_);
  }
  return out;
}

std::vector<float> PagedKVCache::gather_v(int seq) const {
  const Sequence& s = seqs_.at(seq);
  std::vector<float> out(static_cast<std::size_t>(s.len) * token_stride_);
  const int bs = block_size();
  for (int pos = 0; pos < s.len; ++pos) {
    const float* src = v_ptr(s.blocks[static_cast<std::size_t>(pos / bs)], pos % bs);
    std::copy_n(src, token_stride_, out.data() + static_cast<std::size_t>(pos) * token_stride_);
  }
  return out;
}

// ----------------------------- Attention -----------------------------

std::vector<float> paged_attention_decode(const PagedKVCache& cache, int seq,
                                          const std::vector<float>& q) {
  const int D = cache.head_dim();
  const int Hkv = cache.num_kv_heads();
  const int Hq = static_cast<int>(q.size()) / D;
  if (Hq <= 0 || Hq % Hkv != 0) throw std::invalid_argument("num_q_heads must be a multiple of num_kv_heads");
  const int group = Hq / Hkv;
  const int len = cache.length(seq);
  std::vector<float> out(static_cast<std::size_t>(Hq) * D, 0.0f);
  if (len == 0) return out;

  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  const int bs = cache.block_size();
  const auto& table = cache.block_table(seq);

  std::vector<float> m(static_cast<std::size_t>(Hq), -INFINITY);
  std::vector<float> l(static_cast<std::size_t>(Hq), 0.0f);
  std::vector<float> acc(static_cast<std::size_t>(Hq) * D, 0.0f);

  for (int pos = 0; pos < len; ++pos) {
    const int blk = table[static_cast<std::size_t>(pos / bs)];
    const int slot = pos % bs;
    const float* k = cache.k_ptr(blk, slot);
    const float* v = cache.v_ptr(blk, slot);
    for (int h = 0; h < Hq; ++h) {
      const float* qh = q.data() + static_cast<std::size_t>(h) * D;
      const float* kh = k + static_cast<std::size_t>(h / group) * D;
      float score = 0.0f;
      for (int d = 0; d < D; ++d) score += qh[d] * kh[d];
      score *= scale;

      const float m_old = m[static_cast<std::size_t>(h)];
      const float m_new = std::max(m_old, score);
      const float alpha = std::exp(m_old - m_new);  // first step: exp(-inf) == 0
      const float p = std::exp(score - m_new);
      l[static_cast<std::size_t>(h)] = l[static_cast<std::size_t>(h)] * alpha + p;
      float* ah = acc.data() + static_cast<std::size_t>(h) * D;
      const float* vh = v + static_cast<std::size_t>(h / group) * D;
      for (int d = 0; d < D; ++d) ah[d] = ah[d] * alpha + p * vh[d];
      m[static_cast<std::size_t>(h)] = m_new;
    }
  }
  for (int h = 0; h < Hq; ++h) {
    const float inv = 1.0f / l[static_cast<std::size_t>(h)];
    for (int d = 0; d < D; ++d) out[static_cast<std::size_t>(h) * D + d] = acc[static_cast<std::size_t>(h) * D + d] * inv;
  }
  return out;
}

std::vector<float> reference_attention(const std::vector<float>& q, int Hq,
                                       const std::vector<float>& k,
                                       const std::vector<float>& v, int len,
                                       int Hkv, int D) {
  const int group = Hq / Hkv;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  std::vector<float> out(static_cast<std::size_t>(Hq) * D, 0.0f);
  std::vector<float> scores(static_cast<std::size_t>(len));
  for (int h = 0; h < Hq; ++h) {
    const int hk = h / group;
    float mx = -INFINITY;
    for (int pos = 0; pos < len; ++pos) {
      float s = 0.0f;
      for (int d = 0; d < D; ++d) {
        s += q[static_cast<std::size_t>(h) * D + d] *
             k[(static_cast<std::size_t>(pos) * Hkv + hk) * D + d];
      }
      scores[static_cast<std::size_t>(pos)] = s * scale;
      mx = std::max(mx, s * scale);
    }
    float denom = 0.0f;
    for (int pos = 0; pos < len; ++pos) {
      scores[static_cast<std::size_t>(pos)] = std::exp(scores[static_cast<std::size_t>(pos)] - mx);
      denom += scores[static_cast<std::size_t>(pos)];
    }
    for (int pos = 0; pos < len; ++pos) {
      const float p = scores[static_cast<std::size_t>(pos)] / denom;
      for (int d = 0; d < D; ++d) {
        out[static_cast<std::size_t>(h) * D + d] +=
            p * v[(static_cast<std::size_t>(pos) * Hkv + hk) * D + d];
      }
    }
  }
  return out;
}

}  // namespace llm
