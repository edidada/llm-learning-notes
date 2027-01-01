package io.github.edidada.llm.vector;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Reciprocal Rank Fusion (RRF): combine several ranked lists without needing
 * comparable score scales.
 *
 * <p>score(doc) = sum over lists of 1 / (k + rank + 1), k = 60 by default.
 */
public final class Rrf {

    private Rrf() {}

    public static List<String> fuse(List<List<String>> rankedLists, int k) {
        Map<String, Double> scores = new LinkedHashMap<>();
        for (List<String> list : rankedLists) {
            for (int rank = 0; rank < list.size(); rank++) {
                String id = list.get(rank);
                scores.merge(id, 1.0 / (k + rank + 1), Double::sum);
            }
        }
        List<String> fused = new ArrayList<>(scores.keySet());
        fused.sort((a, b) -> {
            int cmp = Double.compare(scores.get(b), scores.get(a));
            return cmp != 0 ? cmp : a.compareTo(b);
        });
        return List.copyOf(fused);
    }
}
