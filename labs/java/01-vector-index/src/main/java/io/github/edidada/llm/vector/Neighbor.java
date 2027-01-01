package io.github.edidada.llm.vector;

/** One search hit: document id + similarity score. */
public record Neighbor(String id, double score) {}
