// Package prefixrouter is a KV-cache-aware LLM request router.
//
// 2025-2026 production LLM serving gateways (vLLM production-stack router,
// SGLang router, llm-d, AIBrix, Gateway API Inference Extension) route by
// *prefix cache affinity*: if request B shares the system prompt / long context
// with a request that replica X just prefilled, sending B to X avoids redoing
// the prefill. The cost model is simple: prefill tokens saved == length of the
// longest resident prefix of block hashes.
//
// This package models:
//   - Replica: bounded per-block KV cache (LRU) + in-flight load counter
//   - HashBlocks: vLLM-style *chained* block hashing, so two requests share a
//     block id only if every preceding block is identical too
//   - Router.Route: pick replica by (prefix hits desc, load asc, id asc),
//     reserve it (load++), admit the request's blocks into its cache
package prefixrouter

import (
	"container/list"
	"sync"
)

const (
	fnvOffset = 14695981039346656037
	fnvPrime  = 1099511628211
)

// HashBlocks splits tokens into fixed-size blocks and returns one chained
// FNV-1a hash per block. Because each block hash mixes in the previous block
// hash, equal block ids imply an equal prefix from block 0. The number of
// tokens in a block is also mixed in so a short tail block cannot collide with
// a full block.
func HashBlocks(tokens []uint32, blockSize int) []uint64 {
	if blockSize <= 0 || len(tokens) == 0 {
		return nil
	}
	blocks := (len(tokens) + blockSize - 1) / blockSize
	out := make([]uint64, 0, blocks)
	prev := uint64(fnvOffset)
	for i := 0; i < len(tokens); i += blockSize {
		end := min(i+blockSize, len(tokens))
		h := prev
		for _, t := range tokens[i:end] {
			h ^= uint64(t)
			h *= fnvPrime
		}
		h ^= uint64(end - i)
		h *= fnvPrime
		out = append(out, h)
		prev = h
	}
	return out
}

// Replica is one inference worker with a bounded block cache.
type Replica struct {
	ID             string
	CapacityBlocks int

	mu    sync.Mutex
	cache map[uint64]*list.Element // block hash -> element (value uint64)
	lru   *list.List               // front = most recently used
	load  int                      // in-flight requests reserved by Router.Route
}

func newReplica(id string, capacityBlocks int) *Replica {
	if capacityBlocks < 1 {
		capacityBlocks = 1
	}
	return &Replica{
		ID:             id,
		CapacityBlocks: capacityBlocks,
		cache:          make(map[uint64]*list.Element, capacityBlocks),
		lru:            list.New(),
	}
}

// NumCached returns how many blocks are resident now.
func (r *Replica) NumCached() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.lru.Len()
}

// Load returns the number of in-flight requests currently reserved on r.
func (r *Replica) Load() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.load
}

// PrefixHits counts the longest leading run of blocks present in the cache and
// refreshes their LRU position (using them keeps them warm).
func (r *Replica) PrefixHits(blocks []uint64) int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.prefixHitsLocked(blocks, true)
}

func (r *Replica) prefixHitsLocked(blocks []uint64, touch bool) int {
	hits := 0
	for _, b := range blocks {
		el, ok := r.cache[b]
		if !ok {
			break
		}
		if touch {
			r.lru.MoveToFront(el)
		}
		hits++
	}
	return hits
}

// AddBlocks admits blocks into the cache (most recent at front) and evicts the
// least recently used blocks beyond CapacityBlocks.
func (r *Replica) AddBlocks(blocks []uint64) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, b := range blocks {
		if el, ok := r.cache[b]; ok {
			r.lru.MoveToFront(el)
			continue
		}
		el := r.lru.PushFront(b)
		r.cache[b] = el
		for r.lru.Len() > r.CapacityBlocks {
			back := r.lru.Back()
			if back == nil {
				break
			}
			r.lru.Remove(back)
			delete(r.cache, back.Value.(uint64))
		}
	}
}

// Reset clears the cache (used when a replica restarts).
func (r *Replica) Reset() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.cache = make(map[uint64]*list.Element, r.CapacityBlocks)
	r.lru.Init()
}

// Router routes requests across replicas by prefix-cache affinity.
type Router struct {
	mu       sync.RWMutex
	replicas []*Replica
}

func NewRouter() *Router { return &Router{} }

// AddReplica registers a replica with a block cache of capacityBlocks.
func (rt *Router) AddReplica(id string, capacityBlocks int) *Replica {
	rt.mu.Lock()
	defer rt.mu.Unlock()
	r := newReplica(id, capacityBlocks)
	rt.replicas = append(rt.replicas, r)
	return r
}

// Route picks the best replica for a request with the given chained block
// hashes: highest prefix hits, then lowest in-flight load, then smallest ID.
// The chosen replica is reserved (load++) and the request's blocks are admitted
// into its cache (the request will prefill them there).
func (rt *Router) Route(blocks []uint64) *Replica {
	rt.mu.RLock()
	defer rt.mu.RUnlock()
	var best *Replica
	bestHits := -1
	bestLoad := 0
	for _, r := range rt.replicas {
		r.mu.Lock()
		hits := r.prefixHitsLocked(blocks, false)
		load := r.load
		r.mu.Unlock()
		better := false
		switch {
		case best == nil:
			better = true
		case hits != bestHits:
			better = hits > bestHits
		case load != bestLoad:
			better = load < bestLoad
		default:
			better = r.ID < best.ID
		}
		if better {
			best, bestHits, bestLoad = r, hits, load
		}
	}
	if best == nil {
		return nil
	}
	best.mu.Lock()
	best.load++
	for _, b := range blocks {
		if el, ok := best.cache[b]; ok {
			best.lru.MoveToFront(el)
			continue
		}
		el := best.lru.PushFront(b)
		best.cache[b] = el
		for best.lru.Len() > best.CapacityBlocks {
			back := best.lru.Back()
			best.lru.Remove(back)
			delete(best.cache, back.Value.(uint64))
		}
	}
	best.mu.Unlock()
	return best
}

// Done releases the in-flight reservation taken by Route.
func (rt *Router) Done(r *Replica) {
	if r == nil {
		return
	}
	r.mu.Lock()
	if r.load > 0 {
		r.load--
	}
	r.mu.Unlock()
}

// Replicas returns a snapshot copy of the replica list (order = registration).
func (rt *Router) Replicas() []*Replica {
	rt.mu.RLock()
	defer rt.mu.RUnlock()
	out := make([]*Replica, len(rt.replicas))
	copy(out, rt.replicas)
	return out
}
