package io.github.edidada.llm.vector;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Okapi BM25 keyword retriever — the sparse half of hybrid search. */
public final class Bm25Index {

    private static final Pattern TOKEN = Pattern.compile("[a-z0-9]+|[\\u4e00-\\u9fff]");

    private final List<String> ids = new ArrayList<>();
    private final List<Map<String, Integer>> tfs = new ArrayList<>();
    private final List<Integer> lengths = new ArrayList<>();
    private final Map<String, Integer> df = new HashMap<>();
    private final double k1;
    private final double b;

    public Bm25Index() {
        this(1.5, 0.75);
    }

    public Bm25Index(double k1, double b) {
        this.k1 = k1;
        this.b = b;
    }

    public static List<String> tokenize(String text) {
        List<String> out = new ArrayList<>();
        Matcher m = TOKEN.matcher(text.toLowerCase(Locale.ROOT));
        while (m.find()) {
            out.add(m.group());
        }
        return out;
    }

    public void add(String id, String text) {
        List<String> toks = tokenize(text);
        Map<String, Integer> tf = new HashMap<>();
        for (String t : toks) {
            tf.merge(t, 1, Integer::sum);
        }
        for (String t : tf.keySet()) {
            df.merge(t, 1, Integer::sum);
        }
        ids.add(id);
        tfs.add(tf);
        lengths.add(toks.size());
    }

    public int size() {
        return ids.size();
    }

    public List<Neighbor> search(String query, int topK) {
        int n = ids.size();
        if (n == 0) {
            return List.of();
        }
        double avgdl = 0.0;
        for (int len : lengths) {
            avgdl += len;
        }
        avgdl /= n;

        List<String> terms = tokenize(query);
        List<Neighbor> results = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            double score = 0.0;
            for (String term : new HashSet<>(terms)) {
                Integer tf = tfs.get(i).get(term);
                if (tf == null) {
                    continue;
                }
                int d = df.getOrDefault(term, 0);
                double idf = Math.log(1.0 + (n - d + 0.5) / (d + 0.5));
                double denom = tf + k1 * (1.0 - b + b * lengths.get(i) / avgdl);
                score += idf * tf * (k1 + 1.0) / denom;
            }
            if (score > 0.0) {
                results.add(new Neighbor(ids.get(i), score));
            }
        }
        results.sort(Comparator.comparingDouble(Neighbor::score).reversed().thenComparing(Neighbor::id));
        return List.copyOf(results.subList(0, Math.min(topK, results.size())));
    }
}
