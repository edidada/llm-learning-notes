//! Minimal vector search: exact Flat index + IVF-Flat (inverted file) index.
//!
//! Maps to docs/03-rag-and-vector-database.md: this is the retrieval engine
//! behind a vector database (Qdrant / Milvus) in miniature, using cosine
//! similarity. No third-party crates.

use std::cmp::Ordering;

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

pub fn l2_norm(a: &[f32]) -> f32 {
    dot(a, a).sqrt()
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let denom = l2_norm(a) * l2_norm(b);
    if denom == 0.0 {
        0.0
    } else {
        dot(a, b) / denom
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Neighbor {
    pub id: u64,
    pub score: f32,
}

fn cmp_neighbor(a: &Neighbor, b: &Neighbor) -> Ordering {
    b.score
        .partial_cmp(&a.score)
        .unwrap_or(Ordering::Equal)
        .then(a.id.cmp(&b.id))
}

/// Exact brute-force search (the ground truth we compare ANN results against).
#[derive(Debug, Clone)]
pub struct FlatIndex {
    dim: usize,
    ids: Vec<u64>,
    vectors: Vec<Vec<f32>>,
}

impl FlatIndex {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            ids: Vec::new(),
            vectors: Vec::new(),
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn add(&mut self, id: u64, vector: &[f32]) {
        assert_eq!(vector.len(), self.dim, "vector dimension mismatch");
        self.ids.push(id);
        self.vectors.push(vector.to_vec());
    }

    pub fn search(&self, query: &[f32], k: usize) -> Vec<Neighbor> {
        assert_eq!(query.len(), self.dim, "query dimension mismatch");
        let mut scored: Vec<Neighbor> = self
            .ids
            .iter()
            .zip(self.vectors.iter())
            .map(|(&id, v)| Neighbor {
                id,
                score: cosine(query, v),
            })
            .collect();
        scored.sort_by(cmp_neighbor);
        scored.truncate(k);
        scored
    }
}

fn lcg_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

/// Inverted-file index with k-means coarse quantization (IVF-Flat).
///
/// Search scans only the `nprobe` nearest clusters instead of all vectors.
/// With `nprobe == nlist` the result is identical to the exact Flat index.
#[derive(Debug, Clone)]
pub struct IvfFlatIndex {
    dim: usize,
    nlist: usize,
    centroids: Vec<Vec<f32>>,
    lists: Vec<Vec<(u64, Vec<f32>)>>,
}

impl IvfFlatIndex {
    pub fn build(data: &[(u64, Vec<f32>)], dim: usize, nlist: usize, iters: usize, seed: u64) -> Self {
        assert!(!data.is_empty(), "IvfFlatIndex::build requires non-empty data");
        for (_, v) in data {
            assert_eq!(v.len(), dim, "vector dimension mismatch");
        }
        let k = nlist.min(data.len()).max(1);

        // Deterministic farthest-point initialization (k-means++ flavor).
        let mut state = seed;
        let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(k);
        let first = (lcg_next(&mut state) as usize) % data.len();
        centroids.push(data[first].1.clone());
        while centroids.len() < k {
            let mut best_idx = 0usize;
            let mut best_dist = -1.0f32;
            for (i, (_, v)) in data.iter().enumerate() {
                let mut dmin = f32::MAX;
                for c in &centroids {
                    let d = 1.0 - cosine(v, c);
                    if d < dmin {
                        dmin = d;
                    }
                }
                if dmin > best_dist {
                    best_dist = dmin;
                    best_idx = i;
                }
            }
            centroids.push(data[best_idx].1.clone());
        }

        // Lloyd iterations.
        for _ in 0..iters {
            let mut sums = vec![vec![0.0f32; dim]; k];
            let mut counts = vec![0usize; k];
            for (_, v) in data.iter() {
                let mut bi = 0usize;
                let mut best = f32::NEG_INFINITY;
                for (ci, c) in centroids.iter().enumerate() {
                    let s = cosine(v, c);
                    if s > best {
                        best = s;
                        bi = ci;
                    }
                }
                for d in 0..dim {
                    sums[bi][d] += v[d];
                }
                counts[bi] += 1;
            }
            for ci in 0..k {
                if counts[ci] > 0 {
                    for d in 0..dim {
                        centroids[ci][d] = sums[ci][d] / counts[ci] as f32;
                    }
                }
            }
        }

        let mut index = Self {
            dim,
            nlist: k,
            centroids,
            lists: vec![Vec::new(); k],
        };
        for (id, v) in data {
            index.add(*id, v.clone());
        }
        index
    }

    fn nearest_centroid(&self, v: &[f32]) -> usize {
        let mut bi = 0usize;
        let mut best = f32::NEG_INFINITY;
        for (ci, c) in self.centroids.iter().enumerate() {
            let s = cosine(v, c);
            if s > best {
                best = s;
                bi = ci;
            }
        }
        bi
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn nlist(&self) -> usize {
        self.nlist
    }

    pub fn add(&mut self, id: u64, vector: Vec<f32>) {
        assert_eq!(vector.len(), self.dim, "vector dimension mismatch");
        let ci = self.nearest_centroid(&vector);
        self.lists[ci].push((id, vector));
    }

    pub fn len(&self) -> usize {
        self.lists.iter().map(|l| l.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn search(&self, query: &[f32], k: usize, nprobe: usize) -> Vec<Neighbor> {
        assert_eq!(query.len(), self.dim, "query dimension mismatch");
        let mut order: Vec<usize> = (0..self.nlist).collect();
        order.sort_by(|&a, &b| {
            cosine(query, &self.centroids[b])
                .partial_cmp(&cosine(query, &self.centroids[a]))
                .unwrap_or(Ordering::Equal)
                .then(a.cmp(&b))
        });
        let probe = nprobe.clamp(1, self.nlist);
        let mut scored: Vec<Neighbor> = Vec::new();
        for &ci in &order[..probe] {
            for (id, v) in &self.lists[ci] {
                scored.push(Neighbor {
                    id: *id,
                    score: cosine(query, v),
                });
            }
        }
        scored.sort_by(cmp_neighbor);
        scored.truncate(k);
        scored
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_basics() {
        assert!((cosine(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
        assert!((cosine(&[1.0, 0.0], &[-1.0, 0.0]) + 1.0).abs() < 1e-6);
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
    }

    #[test]
    fn flat_index_returns_top_k_sorted() {
        let mut idx = FlatIndex::new(2);
        idx.add(1, &[1.0, 0.0]);
        idx.add(2, &[0.0, 1.0]);
        idx.add(3, &[0.9, 0.1]);

        let top = idx.search(&[1.0, 0.0], 2);
        assert_eq!(top.len(), 2);
        assert_eq!(top[0].id, 1);
        assert_eq!(top[1].id, 3);
        assert!(top[0].score >= top[1].score);

        // k larger than index size is fine
        assert_eq!(idx.search(&[1.0, 0.0], 10).len(), 3);
    }

    fn cluster_data() -> Vec<(u64, Vec<f32>)> {
        vec![
            (1, vec![1.0, 0.0]),
            (2, vec![1.0, 0.05]),
            (3, vec![1.0, -0.05]),
            (4, vec![0.0, 1.0]),
            (5, vec![0.05, 1.0]),
            (6, vec![-0.05, 1.0]),
        ]
    }

    #[test]
    fn ivf_with_full_probe_equals_flat() {
        let data = cluster_data();
        let mut flat = FlatIndex::new(2);
        for (id, v) in &data {
            flat.add(*id, v);
        }
        let ivf = IvfFlatIndex::build(&data, 2, 2, 20, 42);
        assert_eq!(ivf.nlist(), 2);
        assert_eq!(ivf.len(), data.len());

        let query = vec![1.0, 0.02];
        let exact = flat.search(&query, 3);
        let probed = ivf.search(&query, 3, 2);
        assert_eq!(probed, exact);

        // with nprobe=1 it still finds the same cluster's top-1
        let probed1 = ivf.search(&query, 1, 1);
        assert_eq!(probed1[0].id, 1);
    }

    #[test]
    fn ivf_build_is_deterministic() {
        let data = cluster_data();
        let a = IvfFlatIndex::build(&data, 2, 3, 10, 7);
        let b = IvfFlatIndex::build(&data, 2, 3, 10, 7);
        assert_eq!(a.search(&[0.0, 1.0], 2, 3), b.search(&[0.0, 1.0], 2, 3));
    }
}
