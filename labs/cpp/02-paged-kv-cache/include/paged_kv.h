// Paged KV cache with copy-on-write fork + paged decode attention (C++20, no deps).
//
// Mirrors vLLM v1's block manager in miniature:
//   - physical blocks fixed-size (block_size tokens), referenced by logical block tables
//   - refcount > 1 means shared (prefix sharing / beam search / parallel sampling)
//   - appending to a shared tail block triggers copy-on-write
//   - decode attention walks the block table with online softmax (flash-decoding math)
#ifndef LLM_PAGED_KV_H
#define LLM_PAGED_KV_H

#include <cstddef>
#include <unordered_map>
#include <vector>

namespace llm {

class BlockPool {
 public:
  BlockPool(int num_blocks, int block_size);

  // Returns a free block id, or -1 when the pool is exhausted.
  int allocate();
  void share(int block);
  // Drops one reference; returns true if the block became free.
  bool release(int block);

  int refcount(int block) const { return refcount_.at(static_cast<std::size_t>(block)); }
  int num_free() const { return static_cast<int>(free_list_.size()); }
  int num_blocks() const { return num_blocks_; }
  int block_size() const { return block_size_; }
  bool is_valid(int block) const { return block >= 0 && block < num_blocks_; }

 private:
  int num_blocks_;
  int block_size_;
  std::vector<int> refcount_;
  std::vector<int> free_list_;
};

class PagedKVCache {
 public:
  PagedKVCache(int num_blocks, int block_size, int num_kv_heads, int head_dim);

  // Create an empty sequence. Returns false if the id already exists.
  bool create_sequence(int seq);
  // Append one token (k, v of size num_kv_heads * head_dim) to `seq`.
  // Allocates a new block at a block boundary, and copies the tail block on write
  // when it is shared (refcount > 1). Returns false on OOM / unknown sequence.
  bool append(int seq, const float* k, const float* v);
  // Share all blocks of `parent` with the new sequence `child` (refcount++).
  bool fork(int parent, int child);
  // Drop all block references of `seq` and forget it.
  void release_sequence(int seq);

  int length(int seq) const { return seqs_.at(seq).len; }
  const std::vector<int>& block_table(int seq) const { return seqs_.at(seq).blocks; }
  const BlockPool& pool() const { return pool_; }

  int num_kv_heads() const { return num_kv_heads_; }
  int head_dim() const { return head_dim_; }
  int block_size() const { return pool_.block_size(); }

  // Raw pointers to token slot `slot` (0 <= slot < block_size) of `block`.
  const float* k_ptr(int block, int slot) const;
  const float* v_ptr(int block, int slot) const;

  // Copy a sequence's K/V out into contiguous [len, num_kv_heads, head_dim] layout.
  std::vector<float> gather_k(int seq) const;
  std::vector<float> gather_v(int seq) const;

 private:
  struct Sequence {
    std::vector<int> blocks;
    int len = 0;
  };

  float* k_mut(int block, int slot);
  float* v_mut(int block, int slot);
  bool copy_block(int src, int dst);

  BlockPool pool_;
  int num_kv_heads_;
  int head_dim_;
  int token_stride_;  // num_kv_heads * head_dim
  std::vector<float> k_data_;
  std::vector<float> v_data_;
  std::unordered_map<int, Sequence> seqs_;
};

// Decode attention for one query token against a paged KV cache.
// q: [num_q_heads, head_dim], num_q_heads must be a multiple of num_kv_heads (GQA).
// Walks the block table position by position with an online softmax; never
// materialises the [num_q_heads, len] score matrix.
std::vector<float> paged_attention_decode(const PagedKVCache& cache, int seq,
                                          const std::vector<float>& q);

// Contiguous reference (full softmax materialisation) used by tests and the demo.
// q: [Hq, D]; k/v: [len, Hkv, D].
std::vector<float> reference_attention(const std::vector<float>& q, int Hq,
                                       const std::vector<float>& k,
                                       const std::vector<float>& v, int len,
                                       int Hkv, int D);

}  // namespace llm

#endif  // LLM_PAGED_KV_H
