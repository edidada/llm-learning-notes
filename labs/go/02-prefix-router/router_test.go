package prefixrouter

import (
	"sync"
	"testing"
)

func seq(start, n uint32) []uint32 {
	out := make([]uint32, n)
	for i := range out {
		out[i] = start + uint32(i)
	}
	return out
}

func TestHashBlocksChainedPrefix(t *testing.T) {
	if got := HashBlocks(nil, 4); got != nil {
		t.Fatalf("nil tokens -> %v", got)
	}
	if got := HashBlocks(seq(0, 8), 0); got != nil {
		t.Fatalf("blockSize 0 -> %v", got)
	}

	a := seq(100, 10) // ceil(10/4) = 3 blocks (last block has 2 tokens)
	hb := HashBlocks(a, 4)
	if len(hb) != 3 {
		t.Fatalf("want 3 blocks, got %d", len(hb))
	}

	// same 8-token prefix, different tail -> first two block hashes identical, third differs
	b := append(append([]uint32{}, a[:8]...), 999, 998)
	hb2 := HashBlocks(b, 4)
	if len(hb2) != 3 {
		t.Fatalf("want 3 blocks, got %d", len(hb2))
	}
	if hb[0] != hb2[0] || hb[1] != hb2[1] {
		t.Fatalf("shared prefix must produce identical chained block hashes")
	}
	if hb[2] == hb2[2] {
		t.Fatalf("different tail must produce a different block hash")
	}

	// block length is mixed in: [1,2] (short tail) must not collide with a full [1,2,0,0]
	short := HashBlocks([]uint32{1, 2}, 4)
	full := HashBlocks([]uint32{1, 2, 0, 0}, 4)
	if short[0] == full[0] {
		t.Fatalf("short block collided with padded full block")
	}

	// determinism
	again := HashBlocks(a, 4)
	for i := range hb {
		if hb[i] != again[i] {
			t.Fatalf("HashBlocks not deterministic at %d", i)
		}
	}

	// different block size changes block boundaries -> different hashes
	if HashBlocks(a, 8)[0] == hb[0] {
		t.Fatalf("different block sizes should not agree on block 0")
	}
}

func TestPrefixHitsCountsOnlyLeadingRun(t *testing.T) {
	r := newReplica("r", 8)
	r.AddBlocks([]uint64{11, 12, 13})
	if got := r.PrefixHits([]uint64{11, 99, 13}); got != 1 {
		t.Fatalf("want 1 (stops at first miss), got %d", got)
	}
	if got := r.PrefixHits([]uint64{11, 12, 13, 14}); got != 3 {
		t.Fatalf("want 3, got %d", got)
	}
	if got := r.PrefixHits([]uint64{99}); got != 0 {
		t.Fatalf("want 0, got %d", got)
	}
}

func TestLRUEvictionWithinCapacity(t *testing.T) {
	r := newReplica("r", 3)
	r.AddBlocks([]uint64{1, 2, 3}) // LRU order front->back: 3, 2, 1
	if r.NumCached() != 3 {
		t.Fatalf("want 3 cached, got %d", r.NumCached())
	}

	// touching block 1 keeps it warm: order becomes 1, 3, 2
	if got := r.PrefixHits([]uint64{1}); got != 1 {
		t.Fatalf("want hit on 1, got %d", got)
	}
	// adding block 4 overflows capacity -> the LRU block (2) is evicted
	r.AddBlocks([]uint64{4})
	if r.NumCached() != 3 {
		t.Fatalf("cache must stay at capacity 3, got %d", r.NumCached())
	}
	if got := r.PrefixHits([]uint64{2}); got != 0 {
		t.Fatalf("block 2 should have been evicted, got %d hits", got)
	}
	for _, b := range []uint64{1, 3, 4} {
		if got := r.PrefixHits([]uint64{b}); got != 1 {
			t.Fatalf("block %d should still be cached", b)
		}
	}

	// a single AddBlocks call larger than the capacity keeps only the newest tail blocks
	r2 := newReplica("r2", 2)
	r2.AddBlocks([]uint64{10, 20, 30, 40})
	if r2.NumCached() != 2 {
		t.Fatalf("want 2 cached, got %d", r2.NumCached())
	}
	if got := r2.PrefixHits([]uint64{10, 20}); got != 0 {
		t.Fatalf("old blocks must be evicted, got %d", got)
	}
	if got := r2.PrefixHits([]uint64{40}); got != 1 {
		t.Fatalf("newest block must be cached, got %d", got)
	}
}

func TestRoutePrefersLongestPrefixEvenAgainstSmallerID(t *testing.T) {
	rt := NewRouter()
	z := rt.AddReplica("z-replica", 32)
	a := rt.AddReplica("a-replica", 32)

	req := HashBlocks(seq(1, 12), 4) // 3 blocks: b0 b1 b2
	z.AddBlocks(req[:2])             // z holds b0 b1
	a.AddBlocks(req[:1])             // a holds only b0

	got := rt.Route(req)
	if got != z {
		t.Fatalf("want z-replica (2 prefix hits > 1), got %s", got.ID)
	}
	rt.Done(got)
	if hits := z.PrefixHits(req); hits != 3 {
		t.Fatalf("route should admit the whole request into z's cache, got %d hits", hits)
	}
}

func TestRouteTieBreaksByLoadThenID(t *testing.T) {
	rt := NewRouter()
	a := rt.AddReplica("a", 8)
	b := rt.AddReplica("b", 8)

	// three requests with disjoint prefixes -> zero cache hits everywhere
	r1 := HashBlocks(seq(1000, 8), 4)
	r2 := HashBlocks(seq(2000, 8), 4)
	r3 := HashBlocks(seq(3000, 8), 4)

	first := rt.Route(r1) // loads equal (0,0), hits 0 -> smaller id wins
	if first != a {
		t.Fatalf("first request should go to a, got %s", first.ID)
	}
	second := rt.Route(r2) // a load 1, b load 0 -> b wins
	if second != b {
		t.Fatalf("second request should go to b (lower load), got %s", second.ID)
	}
	third := rt.Route(r3) // loads (1,1) -> smaller id wins
	if third != a {
		t.Fatalf("third request should go to a, got %s", third.ID)
	}
	if a.Load() != 2 || b.Load() != 1 {
		t.Fatalf("unexpected loads a=%d b=%d", a.Load(), b.Load())
	}
	rt.Done(first)
	rt.Done(second)
	rt.Done(third)
	if a.Load() != 0 || b.Load() != 0 {
		t.Fatalf("Done must release reservations: a=%d b=%d", a.Load(), b.Load())
	}
}

func TestRouteSingleReplicaEvictsTailBlocks(t *testing.T) {
	rt := NewRouter()
	r := rt.AddReplica("only", 2) // cache 2 blocks = 8 tokens at blockSize 4

	tok1 := seq(1, 8) // blocks [b0, b1]
	req1 := HashBlocks(tok1, 4)
	rt.Route(req1)

	tok2 := append(append([]uint32{}, tok1[:4]...), 500, 501, 502, 503) // [b0, c1]
	req2 := HashBlocks(tok2, 4)

	got := rt.Route(req2)
	if got != r {
		t.Fatalf("want the only replica")
	}
	if hits := r.PrefixHits(req2); hits != 2 {
		t.Fatalf("req2 should be fully cached, got %d", hits)
	}
	// b1 (second block of req1) was the LRU block and should be evicted
	if hits := r.PrefixHits(req1); hits != 1 {
		t.Fatalf("req1 should keep only the shared first block, got %d", hits)
	}
}

func TestConcurrentRouteDone(t *testing.T) {
	rt := NewRouter()
	reps := []*Replica{
		rt.AddReplica("r0", 16),
		rt.AddReplica("r1", 16),
		rt.AddReplica("r2", 16),
		rt.AddReplica("r3", 16),
	}
	// 4 hot prefixes, each 2 blocks (8 tokens, blockSize 4)
	prefixes := [][]uint64{
		HashBlocks(seq(10, 8), 4),
		HashBlocks(seq(20, 8), 4),
		HashBlocks(seq(30, 8), 4),
		HashBlocks(seq(40, 8), 4),
	}
	var wg sync.WaitGroup
	for g := 0; g < 16; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < 200; i++ {
				req := prefixes[(g+i)%len(prefixes)]
				r := rt.Route(req)
				if r == nil {
					t.Errorf("Route returned nil")
					return
				}
				rt.Done(r)
			}
		}(g)
	}
	wg.Wait()
	for _, r := range reps {
		if r.Load() != 0 {
			t.Fatalf("replica %s still has load %d", r.ID, r.Load())
		}
		if r.NumCached() > r.CapacityBlocks {
			t.Fatalf("replica %s cached %d > cap %d", r.ID, r.NumCached(), r.CapacityBlocks)
		}
	}
}
