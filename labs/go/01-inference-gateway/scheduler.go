package main

import "strconv"

// Request is one in-flight generation request.
type Request struct {
	ID           string
	Prompt       []string
	MaxNewTokens int
	Generated    []string
}

// Scheduler simulates continuous batching: up to maxBatch requests decode one
// token per step; finished requests leave the batch and waiting ones enter.
type Scheduler struct {
	maxBatch int
	waiting  []*Request
	running  []*Request
}

func NewScheduler(maxBatch int) *Scheduler {
	if maxBatch < 1 {
		maxBatch = 1
	}
	return &Scheduler{maxBatch: maxBatch}
}

func (s *Scheduler) Submit(r *Request) {
	if r.MaxNewTokens <= 0 {
		r.MaxNewTokens = 1
	}
	s.waiting = append(s.waiting, r)
}

func (s *Scheduler) Running() int { return len(s.running) }
func (s *Scheduler) Waiting() int { return len(s.waiting) }

// Step performs one decode step for every running request (admission happens
// first), returning the requests that finished in this step.
func (s *Scheduler) Step() []*Request {
	for len(s.running) < s.maxBatch && len(s.waiting) > 0 {
		next := s.waiting[0]
		s.waiting = s.waiting[1:]
		s.running = append(s.running, next)
	}

	var finished []*Request
	var stillRunning []*Request
	for _, r := range s.running {
		stepIdx := len(r.Generated)
		r.Generated = append(r.Generated, "tok"+strconv.Itoa(stepIdx))
		if len(r.Generated) >= r.MaxNewTokens {
			finished = append(finished, r)
		} else {
			stillRunning = append(stillRunning, r)
		}
	}
	s.running = stillRunning
	return finished
}
