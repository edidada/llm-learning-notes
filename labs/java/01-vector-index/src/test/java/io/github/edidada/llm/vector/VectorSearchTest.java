package io.github.edidada.llm.vector;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import org.junit.jupiter.api.Test;

class VectorSearchTest {

    @Test
    void cosineBasics() {
        assertEquals(1.0, VectorMath.cosine(new float[] {1f, 0f}, new float[] {1f, 0f}), 1e-6);
        assertEquals(0.0, VectorMath.cosine(new float[] {1f, 0f}, new float[] {0f, 1f}), 1e-6);
        assertEquals(-1.0, VectorMath.cosine(new float[] {1f, 0f}, new float[] {-1f, 0f}), 1e-6);
        assertEquals(0.0, VectorMath.cosine(new float[] {0f, 0f}, new float[] {1f, 0f}), 1e-6);
        assertThrows(
                IllegalArgumentException.class,
                () -> VectorMath.cosine(new float[] {1f}, new float[] {1f, 2f}));
    }

    @Test
    void flatIndexReturnsTopK() {
        FlatIndex idx = new FlatIndex();
        idx.add("1", new float[] {1f, 0f});
        idx.add("2", new float[] {0f, 1f});
        idx.add("3", new float[] {0.9f, 0.1f});

        List<Neighbor> top = idx.search(new float[] {1f, 0f}, 2);
        assertEquals(2, top.size());
        assertEquals("1", top.get(0).id());
        assertEquals("3", top.get(1).id());
        assertTrue(top.get(0).score() >= top.get(1).score());
        assertEquals(3, idx.search(new float[] {1f, 0f}, 10).size());
    }

    @Test
    void ivfWithFullProbeEqualsFlat() {
        List<IvfFlatIndex.Entry> data =
                List.of(
                        new IvfFlatIndex.Entry("1", new float[] {1f, 0f}),
                        new IvfFlatIndex.Entry("2", new float[] {1f, 0.05f}),
                        new IvfFlatIndex.Entry("3", new float[] {1f, -0.05f}),
                        new IvfFlatIndex.Entry("4", new float[] {0f, 1f}),
                        new IvfFlatIndex.Entry("5", new float[] {0.05f, 1f}),
                        new IvfFlatIndex.Entry("6", new float[] {-0.05f, 1f}));

        FlatIndex flat = new FlatIndex();
        for (IvfFlatIndex.Entry e : data) {
            flat.add(e.id(), e.vector());
        }
        IvfFlatIndex ivf = IvfFlatIndex.build(data, 2, 2, 20, 42L);
        assertEquals(2, ivf.nlist());
        assertEquals(6, ivf.size());

        float[] query = {1f, 0.02f};
        assertEquals(flat.search(query, 3), ivf.search(query, 3, 2));
        assertEquals("1", ivf.search(query, 1, 1).get(0).id());
    }

    @Test
    void bm25PrefersKeywordMatch() {
        Bm25Index bm25 = new Bm25Index();
        bm25.add("kv", "KV Cache 是一种 推理 优化 技术：缓存 Key 和 Value");
        bm25.add("lora", "LoRA 是低秩适配的微调方法：冻结原模型权重，只训练低秩矩阵 A 和 B");
        bm25.add("rag", "RAG 是检索增强生成：先检索相关片段再回答");
        bm25.add("weather", "今天合肥天气晴朗，气温 20 度");

        List<Neighbor> hits = bm25.search("LoRA 低秩", 2);
        assertEquals("lora", hits.get(0).id());
        assertTrue(hits.get(0).score() > 0.0);
    }

    @Test
    void rrfFusion() {
        List<String> fused =
                Rrf.fuse(List.of(List.of("a", "b", "c"), List.of("b", "c", "a")), 60);
        assertEquals(List.of("b", "a", "c"), fused);
    }

    @Test
    void hybridRetrieverFusesDenseAndSparse() {
        HybridRetriever retriever = new HybridRetriever(0.5);
        retriever.add("kv", new float[] {1f, 0f}, "KV Cache 是一种 缓存 注意力 推理 优化 技术");
        retriever.add("weather", new float[] {0f, 1f}, "今天 天气 晴朗 气温 20 度");
        assertEquals(2, retriever.size());

        List<Neighbor> hits = retriever.search(new float[] {1f, 0f}, "KV Cache 缓存", 2);
        assertEquals(2, hits.size());
        assertEquals("kv", hits.get(0).id());
        assertTrue(hits.get(0).score() >= hits.get(1).score());
    }
}
