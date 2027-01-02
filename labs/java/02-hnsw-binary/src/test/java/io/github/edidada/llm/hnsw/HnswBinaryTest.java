package io.github.edidada.llm.hnsw;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;
import org.junit.jupiter.api.Test;

class HnswBinaryTest {

  static float[] normalize(float[] v) {
    double n = 0;
    for (float x : v) n += (double) x * x;
    n = Math.sqrt(n);
    float[] out = new float[v.length];
    for (int i = 0; i < v.length; i++) out[i] = (float) (v[i] / n);
    return out;
  }

  /** `n` unit vectors around `clusters` random unit centers with Gaussian noise `noise`. */
  static float[][] clustered(int n, int clusters, int dim, double noise, long seed) {
    Random rng = new Random(seed);
    float[][] centers = new float[clusters][dim];
    for (int c = 0; c < clusters; c++) {
      float[] v = new float[dim];
      for (int j = 0; j < dim; j++) v[j] = (float) rng.nextGaussian();
      centers[c] = normalize(v);
    }
    float[][] out = new float[n][dim];
    for (int i = 0; i < n; i++) {
      float[] center = centers[i % clusters];
      float[] v = new float[dim];
      for (int j = 0; j < dim; j++) v[j] = center[j] + (float) (noise * rng.nextGaussian());
      out[i] = normalize(v);
    }
    return out;
  }

  /** Brute-force exact top-k by cosine similarity over data[0..count). */
  static int[] exactTopK(float[][] data, int count, float[] q, int k) {
    Integer[] idx = new Integer[count];
    for (int i = 0; i < count; i++) idx[i] = i;
    Arrays.sort(idx, Comparator.comparingDouble((Integer i) -> -HnswIndex.cosine(q, data[i])));
    int[] out = new int[k];
    for (int i = 0; i < k; i++) out[i] = idx[i];
    return out;
  }

  @Test
  void hnswRecallAt10OnClusteredVectors() {
    int dim = 16, clusters = 20, n = 1000, queries = 100;
    float[][] all = clustered(n + queries, clusters, dim, 0.15, 7L);
    HnswIndex index = new HnswIndex(dim, 16, 100, 42L);
    for (int i = 0; i < n; i++) index.add(all[i]);
    assertEquals(n, index.size());

    int upperLayers = 0;
    for (int i = 0; i < n; i++) if (index.levelOf(i) >= 1) upperLayers++;
    assertTrue(upperLayers > 0, "level distribution should place some nodes on upper layers");

    double recallSum = 0;
    for (int qi = 0; qi < queries; qi++) {
      float[] q = all[n + qi];
      int[] exact = exactTopK(all, n, q, 10);
      List<Neighbor> got = index.search(q, 10, 64);
      assertEquals(10, got.size());
      Set<Integer> gotIds = new HashSet<>();
      for (Neighbor nb : got) gotIds.add(nb.id());
      int hit = 0;
      for (int id : exact) if (gotIds.contains(id)) hit++;
      recallSum += hit / 10.0;
    }
    double recall = recallSum / queries;
    assertTrue(recall >= 0.9, "recall@10 = " + recall);
  }

  @Test
  void storedVectorQueryReturnsItself() {
    int dim = 16, n = 400;
    float[][] data = clustered(n, 20, dim, 0.15, 3L);
    HnswIndex index = new HnswIndex(dim, 16, 100, 9L);
    for (float[] v : data) index.add(v);
    for (int i = 0; i < 60; i++) {
      List<Neighbor> res = index.search(data[i], 1, 48);
      assertEquals(1, res.size());
      assertEquals(i, res.get(0).id(), "query on stored vector " + i + " must return itself");
      assertEquals(0f, res.get(0).distance(), 1e-5f);
    }
  }

  @Test
  void hammingQuantizerProperties() {
    int dim = 70;
    float[] a = new float[dim];
    a[0] = 1f;       // word0 bit0
    a[5] = -2f;      // negative -> clear
    a[10] = 0.5f;    // word0 bit10
    a[63] = -1f;     // word0 bit63 clear
    a[64] = 1f;      // word1 bit0
    long[] ca = BinaryQuantizer.quantize(a);
    assertEquals(2, ca.length);
    assertEquals(1L, ca[0] & 1L);
    assertEquals(1L << 10, ca[0] & (1L << 10));
    assertEquals(0L, (ca[0] >>> 63) & 1L);
    assertEquals(1L, ca[1] & 1L);
    assertEquals(0L, ca[1] >>> 6); // only dim-64 = 6 bits in word 1 are used

    float[] neg = new float[dim];
    for (int i = 0; i < dim; i++) neg[i] = -a[i];
    long[] cneg = BinaryQuantizer.quantize(neg);
    // negating a flips the sign bit only at non-zero entries: a has 5 non-zeros (3 positive, 2 negative)
    assertEquals(5, BinaryQuantizer.hamming(ca, cneg));

    // fully dense vector: every one of the dim sign bits flips when negated
    float[] dense = new float[dim];
    float[] denseNeg = new float[dim];
    for (int i = 0; i < dim; i++) {
      dense[i] = (i & 1) == 0 ? 1.0f : -1.0f;
      denseNeg[i] = -dense[i];
    }
    assertEquals(dim, BinaryQuantizer.hamming(
        BinaryQuantizer.quantize(dense), BinaryQuantizer.quantize(denseNeg)));

    assertEquals(0, BinaryQuantizer.hamming(ca, ca));
    assertEquals(BinaryQuantizer.hamming(ca, cneg), BinaryQuantizer.hamming(cneg, ca));

    float[] zero = new float[dim];
    long[] cz = BinaryQuantizer.quantize(zero);
    assertEquals(3, BinaryQuantizer.hamming(cz, ca)); // 3 positive entries in a

    Random rng = new Random(5);
    float[] x = new float[dim], y = new float[dim], z = new float[dim];
    for (int i = 0; i < dim; i++) {
      x[i] = rng.nextFloat() - 0.5f;
      y[i] = rng.nextFloat() - 0.5f;
      z[i] = rng.nextFloat() - 0.5f;
    }
    long[] cx = BinaryQuantizer.quantize(x);
    long[] cy = BinaryQuantizer.quantize(y);
    long[] cz2 = BinaryQuantizer.quantize(z);
    int dxy = BinaryQuantizer.hamming(cx, cy);
    assertTrue(dxy >= 0 && dxy <= dim);
    assertTrue(BinaryQuantizer.hamming(cx, cz2) <= dxy + BinaryQuantizer.hamming(cy, cz2)); // triangle

    assertThrows(IllegalArgumentException.class, () -> BinaryQuantizer.hamming(ca, new long[3]));
  }

  @Test
  void binaryPrefilterWithCosineRerankKeepsRecall() {
    int dim = 64, clusters = 15, n = 1000, queries = 50, k = 10, oversample = 10;
    float[][] all = clustered(n + queries, clusters, dim, 0.15, 11L);
    float[][] data = Arrays.copyOf(all, n);
    long[][] codes = new long[n][];
    for (int i = 0; i < n; i++) codes[i] = BinaryQuantizer.quantize(data[i]);

    double recallSum = 0;
    double avgCandidateFraction = 0;
    for (int qi = 0; qi < queries; qi++) {
      float[] q = all[n + qi];
      long[] qb = BinaryQuantizer.quantize(q);

      // stage 1: Hamming ranking over all 1-bit codes
      int[] ham = new int[n];
      Integer[] order = new Integer[n];
      for (int i = 0; i < n; i++) {
        ham[i] = BinaryQuantizer.hamming(qb, codes[i]);
        order[i] = i;
      }
      Arrays.sort(order, (i, j) -> {
        int c = Integer.compare(ham[i], ham[j]);
        return c != 0 ? c : Integer.compare(i, j);
      });

      // stage 2: exact cosine rerank of the top k*oversample candidates
      int pool = Math.min(n, k * oversample);
      Integer[] cand = Arrays.copyOf(order, pool);
      Arrays.sort(cand, Comparator.comparingDouble((Integer i) -> -HnswIndex.cosine(q, data[i])));
      Set<Integer> got = new HashSet<>();
      for (int i = 0; i < k; i++) got.add(cand[i]);

      int[] exact = exactTopK(data, n, q, k);
      int hit = 0;
      for (int id : exact) if (got.contains(id)) hit++;
      recallSum += hit / (double) k;
      avgCandidateFraction += pool / (double) n;
    }
    double recall = recallSum / queries;
    assertTrue(recall >= 0.9, "binary prefilter recall@10 = " + recall);
    assertEquals(k * oversample / (double) n, avgCandidateFraction / queries, 1e-12);
  }

  @Test
  void emptySingleAndValidation() {
    HnswIndex index = new HnswIndex(8, 4, 16, 1L);
    assertTrue(index.search(new float[8], 3).isEmpty());
    assertTrue(index.search(new float[8], 0).isEmpty());

    float[] v = {1, 0, 0, 0, 0, 0, 0, 0};
    assertEquals(0, index.add(v));
    List<Neighbor> r = index.search(v, 1, 10);
    assertEquals(1, r.size());
    assertEquals(0, r.get(0).id());
    assertEquals(0.0, r.get(0).distance(), 1e-6);

    float[] far = {0, 0, 0, 0, 0, 0, 0, 1};
    assertEquals(1, index.add(far));
    assertEquals(0, index.search(v, 1, 10).get(0).id());
    assertEquals(1, index.search(far, 1, 10).get(0).id());

    assertThrows(IllegalArgumentException.class, () -> index.add(new float[7]));
    assertThrows(IllegalArgumentException.class, () -> index.search(new float[3], 1));
    assertThrows(IllegalArgumentException.class, () -> new HnswIndex(4, 1, 16, 1L));
    assertThrows(IllegalArgumentException.class, () -> new HnswIndex(4, 4, 2, 1L));
  }
}
