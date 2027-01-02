package io.github.edidada.llm.hnsw;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.PriorityQueue;
import java.util.Random;
import java.util.Set;

/**
 * HNSW (Malkov &amp; Yashunin 2016/2018) from scratch: a multi-layer proximity graph with
 * greedy descent on upper layers and ef-bounded best-first search on layer 0.
 *
 * <p>Parameters follow the common 2024-2025 defaults: M = 16 (layer-0 degree cap 2M = 32),
 * efConstruction = 100..200, efSearch = 50..128. Neighbor selection uses the *simple* closest-N
 * rule (no diversity heuristic) to keep the code readable; the README explains the difference.
 * Distance is cosine distance: 1 - cosine similarity.
 */
public final class HnswIndex {
  private static final int MAX_LEVEL_CAP = 16;

  private final int dim;
  private final int m;
  private final int m0;
  private final int efConstruction;
  private final double mL;
  private final Random rng;

  private final List<float[]> vectors = new ArrayList<>();
  private final List<Integer> nodeLevel = new ArrayList<>();
  /** links.get(node).get(layer) = neighbor ids of that node on that layer. */
  private final List<List<int[]>> links = new ArrayList<>();

  private int entryPoint = -1;
  private int maxLevel = -1;

  public HnswIndex(int dim, int m, int efConstruction, long seed) {
    if (dim <= 0) throw new IllegalArgumentException("dim must be > 0");
    if (m < 2) throw new IllegalArgumentException("m must be >= 2");
    if (efConstruction < m) throw new IllegalArgumentException("efConstruction must be >= m");
    this.dim = dim;
    this.m = m;
    this.m0 = 2 * m;
    this.efConstruction = efConstruction;
    this.mL = 1.0 / Math.log(m);
    this.rng = new Random(seed);
  }

  public int size() {
    return vectors.size();
  }

  public int dim() {
    return dim;
  }

  public float[] vector(int id) {
    return vectors.get(id).clone();
  }

  public int levelOf(int id) {
    return nodeLevel.get(id);
  }

  // ------------------------------ math ------------------------------

  public static float cosine(float[] a, float[] b) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < a.length; i++) {
      dot += (double) a[i] * b[i];
      na += (double) a[i] * a[i];
      nb += (double) b[i] * b[i];
    }
    double denom = Math.sqrt(na * nb);
    return denom == 0.0 ? 0f : (float) (dot / denom);
  }

  public static float cosineDistance(float[] a, float[] b) {
    return 1f - cosine(a, b);
  }

  private float distance(float[] q, int id) {
    return cosineDistance(q, vectors.get(id));
  }

  // ------------------------------ build ------------------------------

  private int randomLevel() {
    double u = Math.max(rng.nextDouble(), 1e-12);
    // P(level >= l) = m^-l : level = floor(-ln(U) / ln(m))
    int level = (int) Math.floor(-Math.log(u) * mL);
    return Math.min(level, MAX_LEVEL_CAP);
  }

  public int add(float[] vector) {
    if (vector.length != dim) {
      throw new IllegalArgumentException("dimension mismatch: expected " + dim + ", got " + vector.length);
    }
    float[] v = vector.clone();
    int id = vectors.size();
    int level = randomLevel();
    vectors.add(v);
    nodeLevel.add(level);
    List<int[]> nodeLinks = new ArrayList<>();
    for (int l = 0; l <= level; l++) nodeLinks.add(new int[0]);
    links.add(nodeLinks);

    if (entryPoint == -1) {
      entryPoint = id;
      maxLevel = level;
      return id;
    }

    int ep = entryPoint;
    // Phase 1: greedy descent on layers above the new node's level.
    for (int lc = maxLevel; lc > level; lc--) {
      ep = greedyClosest(v, ep, lc);
    }
    // Phase 2: at each layer <= min(level, maxLevel): ef-search, link both ways, descend.
    int top = Math.min(level, maxLevel);
    for (int lc = top; lc >= 0; lc--) {
      List<Neighbor> candidates = searchLayer(v, new int[] {ep}, efConstruction, lc);
      int cap = (lc == 0) ? m0 : m;
      int take = Math.min(m, candidates.size());
      for (int i = 0; i < take; i++) {
        int nid = candidates.get(i).id();
        addLink(id, nid, lc, cap);
        addLink(nid, id, lc, cap);
      }
      if (!candidates.isEmpty()) ep = candidates.get(0).id();
    }
    if (level > maxLevel) {
      entryPoint = id;
      maxLevel = level;
    }
    return id;
  }

  private void addLink(int from, int to, int layer, int cap) {
    if (from == to) return;
    int[] cur = links.get(from).get(layer);
    for (int x : cur) if (x == to) return; // already linked
    int[] cand = Arrays.copyOf(cur, cur.length + 1);
    cand[cur.length] = to;
    if (cand.length > cap) cand = prune(from, cand, cap);
    links.get(from).set(layer, cand);
  }

  /** Keep the {@code cap} neighbors closest to {@code owner}. */
  private int[] prune(int owner, int[] ids, int cap) {
    float[] ownerVec = vectors.get(owner);
    Integer[] order = new Integer[ids.length];
    for (int i = 0; i < ids.length; i++) order[i] = ids[i];
    Arrays.sort(order, Comparator.comparingDouble(nid -> distance(ownerVec, nid)));
    int[] out = new int[cap];
    for (int i = 0; i < cap; i++) out[i] = order[i];
    return out;
  }

  private int greedyClosest(float[] q, int ep, int layer) {
    int cur = ep;
    float curDist = distance(q, cur);
    boolean changed = true;
    while (changed) {
      changed = false;
      for (int nb : links.get(cur).get(layer)) {
        float d = distance(q, nb);
        if (d < curDist) {
          curDist = d;
          cur = nb;
          changed = true;
        }
      }
    }
    return cur;
  }

  private List<Neighbor> searchLayer(float[] q, int[] entries, int ef, int layer) {
    Set<Integer> visited = new HashSet<>();
    PriorityQueue<Neighbor> candidates = new PriorityQueue<>(); // min-heap: closest first
    PriorityQueue<Neighbor> results = new PriorityQueue<>(Comparator.reverseOrder()); // max-heap: farthest on top
    for (int e : entries) {
      if (visited.add(e)) {
        float d = distance(q, e);
        Neighbor nb = new Neighbor(e, d);
        candidates.add(nb);
        results.add(nb);
      }
    }
    while (results.size() > ef) results.poll();

    while (!candidates.isEmpty()) {
      Neighbor c = candidates.poll();
      if (results.size() >= ef && c.distance() > results.peek().distance()) break;
      for (int nb : links.get(c.id()).get(layer)) {
        if (!visited.add(nb)) continue;
        float d = distance(q, nb);
        if (results.size() < ef || d < results.peek().distance()) {
          Neighbor cand = new Neighbor(nb, d);
          candidates.add(cand);
          results.add(cand);
          if (results.size() > ef) results.poll();
        }
      }
    }
    List<Neighbor> out = new ArrayList<>(results);
    Collections.sort(out);
    return out;
  }

  // ------------------------------ query ------------------------------

  public List<Neighbor> search(float[] query, int k) {
    return search(query, k, Math.max(efConstruction, k));
  }

  /** k nearest neighbors with an efSearch-sized beam on layer 0 (efSearch should be >= k). */
  public List<Neighbor> search(float[] query, int k, int efSearch) {
    if (query.length != dim) {
      throw new IllegalArgumentException("dimension mismatch: expected " + dim + ", got " + query.length);
    }
    if (entryPoint == -1 || k <= 0) return List.of();
    int ep = entryPoint;
    for (int lc = maxLevel; lc >= 1; lc--) {
      ep = greedyClosest(query, ep, lc);
    }
    List<Neighbor> w = searchLayer(query, new int[] {ep}, Math.max(efSearch, k), 0);
    if (w.size() <= k) return w;
    return new ArrayList<>(w.subList(0, k));
  }
}
