package io.github.edidada.llm.vector;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Hybrid retriever: dense vector search (FlatIndex) + sparse BM25, fused with
 * weighted normalized scores.
 */
public final class HybridRetriever {

    private final FlatIndex vectorIndex = new FlatIndex();
    private final Bm25Index keywordIndex = new Bm25Index();
    private final double alpha;

    public HybridRetriever() {
        this(0.5);
    }

    public HybridRetriever(double alpha) {
        this.alpha = alpha;
    }

    public void add(String id, float[] vector, String text) {
        vectorIndex.add(id, vector);
        keywordIndex.add(id, text);
    }

    public int size() {
        return vectorIndex.size();
    }

    public List<Neighbor> search(float[] queryVector, String queryText, int topK) {
        int pool = Math.max(topK * 2, topK);
        List<Neighbor> vec = vectorIndex.search(queryVector, pool);
        List<Neighbor> kw = keywordIndex.search(queryText, pool);

        double maxKw = 0.0;
        for (Neighbor nb : kw) {
            maxKw = Math.max(maxKw, nb.score());
        }
        if (maxKw <= 0.0) {
            maxKw = 1.0;
        }

        Map<String, Double> hybrid = new LinkedHashMap<>();
        for (Neighbor nb : vec) {
            hybrid.merge(nb.id(), alpha * ((nb.score() + 1.0) / 2.0), Double::sum);
        }
        for (Neighbor nb : kw) {
            hybrid.merge(nb.id(), (1.0 - alpha) * (nb.score() / maxKw), Double::sum);
        }

        List<Neighbor> out = new ArrayList<>();
        for (Map.Entry<String, Double> en : hybrid.entrySet()) {
            out.add(new Neighbor(en.getKey(), en.getValue()));
        }
        out.sort((a, b) -> {
            int cmp = Double.compare(b.score(), a.score());
            return cmp != 0 ? cmp : a.id().compareTo(b.id());
        });
        return List.copyOf(out.subList(0, Math.min(topK, out.size())));
    }
}
