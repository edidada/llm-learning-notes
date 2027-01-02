//! RadixAttention-style prefix cache (SGLang, 2024; shipped as the default prefix
//! cache in vLLM v1 / SGLang 2025-2026 serving stacks).
//!
//! A compressed radix tree stores token sequences inserted by finished (or
//! running) requests. Each node owns an *edge label* (a run of token ids).
//! `match_prefix` walks the tree and returns how many leading tokens of a new
//! request are already cached, so the scheduler can skip prefilling them and
//! share the corresponding KV blocks. `insert` splits edges when a new request
//! shares only part of an existing edge. When the cache exceeds its token
//! capacity, least-recently-used *leaves* are evicted (internal nodes are kept
//! because their KV is still the shared prefix of something hotter inside them).
//!
//! This is a std-only teaching implementation: the tree lives in a `Vec` arena
//! and nodes are never deallocated (evicted nodes become empty tombstones).

const NIL: usize = usize::MAX;

struct Node {
    /// Edge label: tokens between the parent node and this node.
    key: Vec<u32>,
    parent: usize,
    children: Vec<usize>,
    /// Logical time of the last match/insert touching this node (LRU clock).
    last_access: u64,
}

pub struct RadixCache {
    nodes: Vec<Node>,
    capacity: usize,
    cached: usize,
    clock: u64,
}

impl RadixCache {
    /// Create a cache that holds at most `capacity` tokens.
    pub fn new(capacity: usize) -> Self {
        let root = Node {
            key: Vec::new(),
            parent: NIL,
            children: Vec::new(),
            last_access: 0,
        };
        RadixCache {
            nodes: vec![root],
            capacity,
            cached: 0,
            clock: 0,
        }
    }

    /// Number of tokens currently cached (always <= capacity).
    pub fn cached_tokens(&self) -> usize {
        self.cached
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    fn find_child(&self, node: usize, token: u32) -> Option<usize> {
        self.nodes[node]
            .children
            .iter()
            .copied()
            .find(|&c| self.nodes[c].key.first() == Some(&token))
    }

    fn new_node(&mut self, key: Vec<u32>, parent: usize, children: Vec<usize>, last_access: u64) -> usize {
        let id = self.nodes.len();
        self.nodes.push(Node {
            key,
            parent,
            children,
            last_access,
        });
        id
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Longest prefix of `tokens` already present in the cache. Refreshes the
    /// LRU timestamp of every node touched along the path.
    pub fn match_prefix(&mut self, tokens: &[u32]) -> usize {
        if tokens.is_empty() {
            return 0;
        }
        let now = self.tick();
        let mut cur = 0usize;
        let mut pos = 0usize;
        while pos < tokens.len() {
            let Some(c) = self.find_child(cur, tokens[pos]) else {
                break;
            };
            self.nodes[c].last_access = now;
            let key = &self.nodes[c].key;
            let limit = key.len().min(tokens.len() - pos);
            let mut k = 0usize;
            while k < limit && key[k] == tokens[pos + k] {
                k += 1;
            }
            pos += k;
            if k < key.len() {
                break; // mismatch inside the edge (or tokens ran out): stop here
            }
            cur = c;
        }
        pos
    }

    /// Insert `tokens` into the cache, splitting edges where needed.
    /// Returns the number of newly cached tokens (0 if already cached, empty,
    /// or longer than the whole cache capacity).
    pub fn insert(&mut self, tokens: &[u32]) -> usize {
        if tokens.is_empty() || tokens.len() > self.capacity {
            return 0;
        }
        let now = self.tick();
        let mut cur = 0usize;
        let mut pos = 0usize;

        loop {
            if pos == tokens.len() {
                self.nodes[cur].last_access = now;
                return 0; // already fully cached
            }
            let Some(c) = self.find_child(cur, tokens[pos]) else {
                // no child starts with this token: attach a new leaf
                let rest = tokens[pos..].to_vec();
                let n = rest.len();
                self.evict_to_fit(n);
                let leaf = self.new_node(rest, cur, Vec::new(), now);
                self.nodes[cur].children.push(leaf);
                self.cached += n;
                return n;
            };

            let k = {
                let key = &self.nodes[c].key;
                let limit = key.len().min(tokens.len() - pos);
                let mut k = 0usize;
                while k < limit && key[k] == tokens[pos + k] {
                    k += 1;
                }
                k
            };
            self.nodes[c].last_access = now;

            if k == self.nodes[c].key.len() {
                cur = c;
                pos += k;
                continue; // consumed the whole edge, descend
            }

            // Mismatch (or tokens ended) inside edge c: split c at offset k.
            //   before: parent -> c[K] -> (children)
            //   after:  parent -> c[K[..k]] -> suffix[K[k..]] -> (old children)
            let tail = self.nodes[c].key[k..].to_vec();
            let old_children = std::mem::take(&mut self.nodes[c].children);
            let old_access = self.nodes[c].last_access;
            self.nodes[c].key.truncate(k);
            let suffix = self.new_node(tail, c, old_children, old_access);
            let kids = self.nodes[suffix].children.clone();
            for ch in kids {
                self.nodes[ch].parent = suffix;
            }
            self.nodes[c].children.push(suffix);

            pos += k;
            if pos == tokens.len() {
                return 0; // input ends exactly at the split point
            }
            let rest = tokens[pos..].to_vec();
            let n = rest.len();
            self.evict_to_fit(n);
            let leaf = self.new_node(rest, c, Vec::new(), now);
            self.nodes[c].children.push(leaf);
            self.cached += n;
            return n;
        }
    }

    /// Evict LRU leaves until `extra` more tokens fit (or nothing is left).
    fn evict_to_fit(&mut self, extra: usize) {
        while self.cached + extra > self.capacity {
            let mut victim: Option<usize> = None;
            let mut oldest = u64::MAX;
            for (i, n) in self.nodes.iter().enumerate() {
                if i == 0 || n.key.is_empty() || !n.children.is_empty() {
                    continue; // root, tombstone, or internal node
                }
                if n.last_access < oldest {
                    oldest = n.last_access;
                    victim = Some(i);
                }
            }
            let Some(v) = victim else {
                break; // cache is empty; caller still may exceed capacity (insert guards)
            };
            let parent = self.nodes[v].parent;
            let freed = self.nodes[v].key.len();
            self.nodes[parent].children.retain(|&c| c != v);
            self.nodes[v].key.clear(); // tombstone
            self.cached -= freed;
        }
    }
}
