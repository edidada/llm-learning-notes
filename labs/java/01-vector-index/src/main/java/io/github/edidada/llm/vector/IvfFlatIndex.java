package io.github.edidada.llm.vector;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Random;

/**
 * IVF-Flat index: k-means coarse quantizer + inverted lists.
 *
 * <p>Search scans only the {@code nprobe} clusters closest to the query.
 * With {@code nprobe == nlist} the result is identical to {@link FlatIndex}.
 */
public final class IvfFlatIndex {

    public record Entry(String id, float[] vector) {}

    private final int dim;
    private final float[][] centroids;
    private final List<List<Entry>> lists;

    private IvfFlatIndex(int dim, float[][] centroids) {
        this.dim = dim;
        this.centroids = centroids;
        this.lists = new ArrayList<>(centroids.length);
        for (int i = 0; i < centroids.length; i++) {
            this.lists.add(new ArrayList<>());
        }
    }

    public static IvfFlatIndex build(List<Entry> data, int dim, int nlist, int iterations, long seed) {
        if (data.isEmpty()) {
            throw new IllegalArgumentException("data must not be empty");
        }
        int k = Math.max(1, Math.min(nlist, data.size()));

        float[][] centroids = initCentroids(data, k, seed);

        for (int it = 0; it < iterations; it++) {
            double[][] sums = new double[k][dim];
            int[] counts = new int[k];
            for (Entry e : data) {
                int bi = nearest(e.vector(), centroids);
                for (int d = 0; d < dim; d++) {
                    sums[bi][d] += e.vector()[d];
                }
                counts[bi]++;
            }
            for (int c = 0; c < k; c++) {
                if (counts[c] > 0) {
                    for (int d = 0; d < dim; d++) {
                        centroids[c][d] = (float) (sums[c][d] / counts[c]);
                    }
                }
            }
        }

        IvfFlatIndex index = new IvfFlatIndex(dim, centroids);
        for (Entry e : data) {
            index.add(e.id(), e.vector());
        }
        return index;
    }

    private static float[][] initCentroids(List<Entry> data, int k, long seed) {
        Random rnd = new Random(seed);
        float[][] centroids = new float[k][];
        centroids[0] = data.get(rnd.nextInt(data.size())).vector().clone();

        for (int c = 1; c < k; c++) {
            int bestIdx = 0;
            double bestDist = -1.0;
            for (int i = 0; i < data.size(); i++) {
                double minDist = Double.MAX_VALUE;
                for (int j = 0; j < c; j++) {
                    double sim = VectorMath.cosine(data.get(i).vector(), centroids[j]);
                    minDist = Math.min(minDist, 1.0 - sim);
                }
                if (minDist > bestDist) {
                    bestDist = minDist;
                    bestIdx = i;
                }
            }
            centroids[c] = data.get(bestIdx).vector().clone();
        }
        return centroids;
    }

    private static int nearest(float[] v, float[][] centroids) {
        int best = 0;
        double bestSim = Double.NEGATIVE_INFINITY;
        for (int c = 0; c < centroids.length; c++) {
            double sim = VectorMath.cosine(v, centroids[c]);
            if (sim > bestSim) {
                bestSim = sim;
                best = c;
            }
        }
        return best;
    }

    public int nlist() {
        return centroids.length;
    }

    public int dim() {
        return dim;
    }

    public void add(String id, float[] vector) {
        if (vector.length != dim) {
            throw new IllegalArgumentException("dimension mismatch: " + vector.length + " vs " + dim);
        }
        int ci = nearest(vector, centroids);
        lists.get(ci).add(new Entry(id, vector.clone()));
    }

    public int size() {
        int total = 0;
        for (List<Entry> list : lists) {
            total += list.size();
        }
        return total;
    }

    public List<Neighbor> search(float[] query, int k, int nprobe) {
        int probe = Math.max(1, Math.min(nprobe, centroids.length));

        Integer[] order = new Integer[centroids.length];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        Comparator<Integer> bySimilarity = (a, b) -> {
            int cmp = Double.compare(VectorMath.cosine(query, centroids[b]), VectorMath.cosine(query, centroids[a]));
            return cmp != 0 ? cmp : Integer.compare(a, b);
        };
        Arrays.sort(order, bySimilarity);

        List<Neighbor> scored = new ArrayList<>();
        for (int p = 0; p < probe; p++) {
            for (Entry e : lists.get(order[p])) {
                scored.add(new Neighbor(e.id(), VectorMath.cosine(query, e.vector())));
            }
        }
        scored.sort(Comparator.comparingDouble(Neighbor::score).reversed().thenComparing(Neighbor::id));
        return List.copyOf(scored.subList(0, Math.min(k, scored.size())));
    }
}
