use prefix_cache::RadixCache;

#[test]
fn empty_cache_matches_nothing() {
    let mut c = RadixCache::new(16);
    assert_eq!(c.cached_tokens(), 0);
    assert_eq!(c.match_prefix(&[]), 0);
    assert_eq!(c.match_prefix(&[1, 2, 3]), 0);
    assert_eq!(c.insert(&[]), 0);
    assert_eq!(c.cached_tokens(), 0);
}

#[test]
fn insert_then_partial_and_full_matches() {
    let mut c = RadixCache::new(16);
    assert_eq!(c.insert(&[1, 2, 3, 4, 5]), 5);
    assert_eq!(c.cached_tokens(), 5);
    assert_eq!(c.match_prefix(&[1, 2, 3]), 3); // prefix shorter than edge
    assert_eq!(c.match_prefix(&[1, 2, 3, 4, 5, 6]), 5); // extends past the edge
    assert_eq!(c.match_prefix(&[1, 2, 9]), 2); // mismatch mid-edge
    assert_eq!(c.match_prefix(&[9]), 0); // wrong first token
    assert_eq!(c.match_prefix(&[1, 2, 3, 4, 5]), 5);
}

#[test]
fn shared_prefix_splits_edge_and_caches_seven_tokens() {
    let mut c = RadixCache::new(32);
    assert_eq!(c.insert(&[1, 2, 3, 4, 5]), 5);
    // [1,2,3] matches the head of edge [1,2,3,4,5] -> split into [1,2,3] + suffix [4,5]
    assert_eq!(c.insert(&[1, 2, 3, 6, 7]), 2);
    assert_eq!(c.cached_tokens(), 7);
    assert_eq!(c.match_prefix(&[1, 2, 3, 6, 7]), 5);
    assert_eq!(c.match_prefix(&[1, 2, 3, 4, 5]), 5);
    assert_eq!(c.match_prefix(&[1, 2, 3, 9]), 3); // split boundary reached, then miss

    // extending one branch only caches the suffix of that branch
    assert_eq!(c.insert(&[1, 2, 3, 6, 7, 8]), 1);
    assert_eq!(c.cached_tokens(), 8);
    assert_eq!(c.match_prefix(&[1, 2, 3, 6, 7, 8]), 6);
}

#[test]
fn insert_ending_inside_edge_splits_without_adding_tokens() {
    let mut c = RadixCache::new(16);
    assert_eq!(c.insert(&[1, 2, 3, 4, 5]), 5);
    // tokens end exactly inside the edge: split, but nothing new is cached
    assert_eq!(c.insert(&[1, 2, 3]), 0);
    assert_eq!(c.cached_tokens(), 5);
    assert_eq!(c.match_prefix(&[1, 2, 3]), 3);
    assert_eq!(c.match_prefix(&[1, 2, 3, 4, 5]), 5);
}

#[test]
fn insert_is_idempotent() {
    let mut c = RadixCache::new(16);
    assert_eq!(c.insert(&[1, 2, 3]), 3);
    assert_eq!(c.insert(&[1, 2, 3]), 0);
    assert_eq!(c.cached_tokens(), 3);
}

#[test]
fn lru_eviction_within_capacity() {
    let mut c = RadixCache::new(6);
    assert_eq!(c.insert(&[1, 2, 3]), 3);
    assert_eq!(c.insert(&[4, 5]), 2);
    assert_eq!(c.cached_tokens(), 5);

    // touch [1,2,3] so that [4,5] becomes the least recently used leaf
    assert_eq!(c.match_prefix(&[1, 2, 3]), 3);

    // inserting 2 more tokens (5 + 2 > 6) must evict the LRU leaf [4,5] (2 tokens)
    assert_eq!(c.insert(&[7, 8]), 2);
    assert_eq!(c.cached_tokens(), 5);
    assert!(c.cached_tokens() <= c.capacity());

    assert_eq!(c.match_prefix(&[1, 2, 3]), 3); // survived (recently touched)
    assert_eq!(c.match_prefix(&[4, 5]), 0); // evicted
    assert_eq!(c.match_prefix(&[7, 8]), 2); // freshly inserted
}

#[test]
fn eviction_never_exceeds_capacity_under_churn() {
    let cap = 16;
    let mut c = RadixCache::new(cap);
    for i in 0..200u32 {
        // each request shares a 4-token system prompt then has 5 unique tokens
        let mut seq = vec![100, 101, 102, 103];
        seq.extend((0..5).map(|j| i * 10 + j + 500));
        let n = c.insert(&seq);
        assert!(c.cached_tokens() <= cap, "cached={} cap={}", c.cached_tokens(), cap);
        assert!(n <= 5 + 4);
        // the sequence just inserted must be fully matchable right now
        assert_eq!(c.match_prefix(&seq), seq.len());
    }
}

#[test]
fn oversized_insert_is_ignored() {
    let mut c = RadixCache::new(4);
    assert_eq!(c.insert(&[1, 2, 3, 4, 5]), 0);
    assert_eq!(c.cached_tokens(), 0);
    assert_eq!(c.match_prefix(&[1, 2]), 0);
}

#[test]
fn match_prefix_does_not_change_cached_tokens() {
    let mut c = RadixCache::new(8);
    c.insert(&[5, 6, 7]);
    let before = c.cached_tokens();
    for _ in 0..10 {
        assert_eq!(c.match_prefix(&[5, 6, 7, 8]), 3);
    }
    assert_eq!(c.cached_tokens(), before);
}
