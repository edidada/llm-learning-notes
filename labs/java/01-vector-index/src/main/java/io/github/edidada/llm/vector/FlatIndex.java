package io.github.edidada.llm.vector;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/** Exact brute-force nearest neighbour search by cosine similarity. */
public final class FlatIndex {

    private final List<String> ids = new ArrayList<>();
    private final List<float[]> vectors = new ArrayList<>();

    public void add(String id, float[] vector) {
        ids.add(id);
        vectors.add(vector.clone());
    }

    public int size() {
        return ids.size();
    }

    public List<Neighbor> search(float[] query, int k) {
        List<Neighbor> scored = new ArrayList<>(ids.size());
        for (int i = 0; i < ids.size(); i++) {
            scored.add(new Neighbor(ids.get(i), VectorMath.cosine(query, vectors.get(i))));
        }
        scored.sort(Comparator.comparingDouble(Neighbor::score).reversed().thenComparing(Neighbor::id));
        return List.copyOf(scored.subList(0, Math.min(k, scored.size())));
    }
}
