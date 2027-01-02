package io.github.edidada.llm.hnsw;

/**
 * 1-bit sign quantization (binary embeddings) used as a cheap prefilter in front of exact rerank.
 *
 * <p>For a vector v: code bit i = 1 iff v[i] &gt; 0. Comparing two codes costs one XOR + popcount
 * per 64 dimensions ({@link Long#bitCount}). For unit vectors, hamming distance approximates angular
 * distance: E[cos] ~= 1 - 2 * hamming / dim, so Hamming top-N is a good candidate generator
 * (this is the idea behind Qdrant binary quantization, 2024-2025 "binary + oversampling + rescore").
 */
public final class BinaryQuantizer {
  private BinaryQuantizer() {}

  /** Pack sign bits: v[i] &gt; 0 sets bit (i &amp; 63) of word (i &gt;&gt;&gt; 6). */
  public static long[] quantize(float[] v) {
    long[] out = new long[(v.length + 63) >>> 6];
    for (int i = 0; i < v.length; i++) {
      if (v[i] > 0f) out[i >>> 6] |= 1L << (i & 63);
    }
    return out;
  }

  /** Hamming distance = number of differing sign bits. */
  public static int hamming(long[] a, long[] b) {
    if (a.length != b.length) {
      throw new IllegalArgumentException("code length mismatch: " + a.length + " vs " + b.length);
    }
    int d = 0;
    for (int i = 0; i < a.length; i++) {
      d += Long.bitCount(a[i] ^ b[i]);
    }
    return d;
  }
}
