package io.github.edidada.llm.hnsw;

/** One search result: node id and cosine distance (1 - cosine similarity, lower is closer). */
public record Neighbor(int id, float distance) implements Comparable<Neighbor> {
  @Override
  public int compareTo(Neighbor other) {
    int c = Float.compare(distance, other.distance);
    return c != 0 ? c : Integer.compare(id, other.id);
  }
}
