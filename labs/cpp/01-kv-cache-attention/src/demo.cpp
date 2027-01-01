#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "attention.hpp"

int main() {
  const size_t len = 8, heads = 2, dim = 4;
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 1.0f);

  std::vector<float> q(heads * dim), k(len * heads * dim), v(len * heads * dim);
  for (auto& x : q) x = dist(rng);
  for (auto& x : k) x = dist(rng);
  for (auto& x : v) x = dist(rng);

  std::vector<float> out_naive(heads * dim), out_flash(heads * dim), out_decode(heads * dim);
  llm::attention_naive(q.data(), k.data(), v.data(), len, heads, dim, out_naive.data());
  llm::attention_flash(q.data(), k.data(), v.data(), len, heads, dim, 3, out_flash.data());

  llm::KVCache cache(heads, dim, len);
  cache.append(k.data(), v.data(), len);
  llm::attention_decode(q.data(), cache, out_decode.data());

  float diff_flash = 0.0f, diff_decode = 0.0f;
  for (size_t i = 0; i < q.size(); ++i) {
    diff_flash = std::fmax(diff_flash, std::fabs(out_naive[i] - out_flash[i]));
    diff_decode = std::fmax(diff_decode, std::fabs(out_naive[i] - out_decode[i]));
  }
  std::printf("[cpp-attention] naive vs flash max abs diff: %.3e\n", (double)diff_flash);
  std::printf("[cpp-attention] naive vs kv-cache decode max abs diff: %.3e\n", (double)diff_decode);
  std::printf("[cpp-attention] out[0..3] = %.4f %.4f %.4f %.4f\n", (double)out_decode[0], (double)out_decode[1],
              (double)out_decode[2], (double)out_decode[3]);
  return 0;
}
