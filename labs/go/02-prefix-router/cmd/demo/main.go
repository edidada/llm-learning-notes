// Demo: prefix-cache-aware routing across 3 replicas.
package main

import (
	"fmt"

	"github.com/edidada/llm-learning-notes/labs/go/prefix-router"
)

func tokens(start, n uint32) []uint32 {
	out := make([]uint32, n)
	for i := range out {
		out[i] = start + uint32(i)
	}
	return out
}

func main() {
	const blockSize = 4
	rt := prefixrouter.NewRouter()
	r0 := rt.AddReplica("r0", 8)
	r1 := rt.AddReplica("r1", 8)
	r2 := rt.AddReplica("r2", 8)

	system := tokens(1, 8) // shared 8-token system prompt = 2 blocks
	reqA := prefixrouter.HashBlocks(append(append([]uint32{}, system...), tokens(100, 4)...), blockSize)
	reqB := prefixrouter.HashBlocks(append(append([]uint32{}, system...), tokens(200, 8)...), blockSize)
	reqC := prefixrouter.HashBlocks(tokens(900, 8), blockSize) // disjoint prefix

	fmt.Printf("[router] 3 replicas, blockSize=%d, system prompt = 2 blocks\n", blockSize)

	p := rt.Route(reqA) // cold caches, equal load -> r0 by id tie-break
	fmt.Printf("  reqA (system + 1 block)  -> %s (cold, tie-break by id)\n", p.ID)
	rt.Done(p)
	// replicate reqA's route on r0 happened inside Route: r0 now caches [system blocks..., tailA]

	p = rt.Route(reqB) // r0 has 2 prefix hits (system prompt), r1/r2 have 0
	fmt.Printf("  reqB (system + 2 blocks) -> %s (2 prefix hits on r0, others 0)\n", p.ID)
	rt.Done(p)

	p = rt.Route(reqC) // no hits anywhere, all loads 0 -> r0 by id; with r0 busy, r1/r2 spread
	fmt.Printf("  reqC (disjoint prefix)   -> %s (no cache hits, tie-break by id)\n", p.ID)
	rt.Done(p)

	for _, r := range []*prefixrouter.Replica{r0, r1, r2} {
		fmt.Printf("  replica %s: cached_blocks=%d/%d load=%d\n", r.ID, r.NumCached(), r.CapacityBlocks, r.Load())
	}

	// load-aware spill: keep r0 busy, the next disjoint request must go elsewhere
	hold1 := rt.Route(prefixrouter.HashBlocks(tokens(5000, 4), blockSize))
	hold2 := rt.Route(prefixrouter.HashBlocks(tokens(6000, 4), blockSize))
	hold3 := rt.Route(prefixrouter.HashBlocks(tokens(7000, 4), blockSize))
	fmt.Printf("  three back-to-back disjoint requests -> %s, %s, %s (load spreads)\n", hold1.ID, hold2.ID, hold3.ID)
	rt.Done(hold1)
	rt.Done(hold2)
	rt.Done(hold3)

	// simulate prefix reuse stats from block hashes directly
	rep := rt.AddReplica("r-stat", 16)
	rep.AddBlocks(reqA[:2]) // only the 2 system-prompt blocks resident
	fmt.Printf("  prefix hit for reqB on r-stat = %d/%d blocks (system prompt reused)\n",
		rep.PrefixHits(reqB), len(reqB))
}
