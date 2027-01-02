use prefix_cache::RadixCache;

fn main() {
    let mut cache = RadixCache::new(64);
    let system = vec![1u32, 2, 3, 4];
    let q1: Vec<u32> = [system.clone(), vec![10, 11, 12]].concat();
    let q2: Vec<u32> = [system.clone(), vec![20, 21]].concat();

    let n1 = cache.insert(&q1);
    println!(
        "[prefix-cache] insert q1 (system + 3 tokens): new={} cached={}",
        n1,
        cache.cached_tokens()
    );
    let hit = cache.match_prefix(&q2);
    println!(
        "[prefix-cache] match_prefix(q2) = {} tokens reused (shared 4-token system prompt)",
        hit
    );
    let n2 = cache.insert(&q2);
    println!(
        "[prefix-cache] insert q2: new={} cached={} (edge split: [1,2,3,4] -> q1 tail [10,11,12] | [20,21])",
        n2,
        cache.cached_tokens()
    );
    let full1 = cache.match_prefix(&q1);
    let full2 = cache.match_prefix(&q2);
    println!(
        "[prefix-cache] match q1={} q2={} tokens",
        full1, full2
    );

    // LRU leaf eviction under a tight capacity.
    let mut small = RadixCache::new(6);
    small.insert(&[1, 2, 3]);
    small.insert(&[4, 5]);
    let touched = small.match_prefix(&[1, 2, 3]); // refresh [1,2,3] -> [4,5] becomes LRU
    let inserted = small.insert(&[7, 8]); // evicts leaf [4,5]
    println!(
        "[prefix-cache] LRU demo (cap=6): touch={} inserted={} cached={}",
        touched,
        inserted,
        small.cached_tokens()
    );
    println!(
        "[prefix-cache] after eviction: match [1,2,3]={} match [4,5]={} match [7,8]={}",
        small.match_prefix(&[1, 2, 3]),
        small.match_prefix(&[4, 5]),
        small.match_prefix(&[7, 8])
    );
    assert!(small.cached_tokens() <= small.capacity());
}
