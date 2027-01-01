package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestSchedulerRespectsMaxBatchAndFinishesAll(t *testing.T) {
	s := NewScheduler(2)
	const total = 5
	for i := 0; i < total; i++ {
		s.Submit(&Request{ID: fmt.Sprintf("r%d", i), MaxNewTokens: 3})
	}

	finished := 0
	for step := 0; step < 100 && finished < total; step++ {
		if s.Running() > 2 {
			t.Fatalf("running batch exceeded maxBatch: %d", s.Running())
		}
		for _, r := range s.Step() {
			finished++
			if len(r.Generated) != 3 {
				t.Fatalf("request %s finished with %d tokens, want 3", r.ID, len(r.Generated))
			}
		}
	}
	if finished != total {
		t.Fatalf("finished=%d, want %d", finished, total)
	}
	if s.Running() != 0 || s.Waiting() != 0 {
		t.Fatalf("scheduler not drained: running=%d waiting=%d", s.Running(), s.Waiting())
	}
}

func TestSchedulerAdmitsWaitingWhenSlotFrees(t *testing.T) {
	s := NewScheduler(1)
	s.Submit(&Request{ID: "a", MaxNewTokens: 1})
	s.Submit(&Request{ID: "b", MaxNewTokens: 1})

	done := s.Step()
	if len(done) != 1 || done[0].ID != "a" {
		t.Fatalf("first step should finish a, got %+v", done)
	}
	if s.Waiting() != 1 {
		t.Fatalf("b should still be waiting, waiting=%d", s.Waiting())
	}
	done = s.Step()
	if len(done) != 1 || done[0].ID != "b" {
		t.Fatalf("second step should finish b, got %+v", done)
	}
}

func TestTokenBucketBurstAndRefill(t *testing.T) {
	b := NewTokenBucket(2, 1) // capacity 2, refill 1/s
	t0 := b.last

	if !b.Allow(t0) || !b.Allow(t0) {
		t.Fatal("first two requests should be allowed (burst)")
	}
	if b.Allow(t0) {
		t.Fatal("third immediate request should be denied")
	}
	if !b.Allow(t0.Add(1200 * time.Millisecond)) {
		t.Fatal("after 1.2s one token should have refilled")
	}
	if !b.Allow(t0.Add(5 * time.Second)) {
		t.Fatal("after a long wait the bucket should refill to capacity")
	}
	// long wait refills to capacity 2 => exactly two allowed at the same instant
	if !b.Allow(t0.Add(5 * time.Second)) {
		t.Fatal("second request at refilled capacity should be allowed")
	}
	if b.Allow(t0.Add(5 * time.Second)) {
		t.Fatal("bucket should cap at capacity 2")
	}
}

func TestTrimToWindow(t *testing.T) {
	tokens := []string{"sys", "q1", "q2", "q3", "q4", "q5"}

	got := TrimToWindow(tokens, 1, 3)
	want := []string{"sys", "q4", "q5"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("TrimToWindow = %v, want %v", got, want)
	}

	// shorter than window: unchanged copy
	short := TrimToWindow([]string{"a", "b"}, 0, 10)
	if len(short) != 2 || short[0] != "a" {
		t.Fatalf("short input should be returned as-is, got %v", short)
	}

	// system tokens alone exceed window: truncate system
	got2 := TrimToWindow(tokens, 5, 2)
	if len(got2) != 2 || got2[0] != "sys" {
		t.Fatalf("system tokens should be truncated to window, got %v", got2)
	}

	if TrimToWindow(tokens, 0, 0) != nil {
		t.Fatal("window<=0 should return nil")
	}
}

func postCompletion(t *testing.T, url, body string) *http.Response {
	t.Helper()
	resp, err := http.Post(url+"/v1/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("POST failed: %v", err)
	}
	return resp
}

func TestCompletionsNonStream(t *testing.T) {
	srv := NewServer(NewTokenBucket(100, 100))
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp := postCompletion(t, ts.URL, `{"prompt":"hello llm world","max_tokens":3}`)
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	var out completionResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if out.Tokens != 3 || len(out.Choices) != 1 {
		t.Fatalf("unexpected response: %+v", out)
	}
	if out.Choices[0].Text != "t3 t4 t5 " {
		t.Fatalf("unexpected text %q", out.Choices[0].Text)
	}
}

func TestCompletionsStreamSSE(t *testing.T) {
	srv := NewServer(NewTokenBucket(100, 100))
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp := postCompletion(t, ts.URL, `{"prompt":"a b","max_tokens":2,"stream":true}`)
	defer resp.Body.Close()
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("content-type = %q, want text/event-stream", ct)
	}
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read body: %v", err)
	}
	lines := 0
	for _, line := range strings.Split(strings.TrimSpace(string(data)), "\n") {
		if strings.HasPrefix(line, "data: ") {
			lines++
		}
	}
	// 2 token chunks + 1 [DONE]
	if lines != 3 {
		t.Fatalf("sse data lines = %d, want 3; body=%q", lines, string(data))
	}
	if !strings.Contains(string(data), "data: [DONE]") {
		t.Fatalf("missing [DONE] marker: %q", string(data))
	}
}

func TestCompletionsRateLimited(t *testing.T) {
	srv := NewServer(NewTokenBucket(1, 0.0001))
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp1 := postCompletion(t, ts.URL, `{"prompt":"a","max_tokens":1}`)
	resp1.Body.Close()
	if resp1.StatusCode != http.StatusOK {
		t.Fatalf("first status = %d, want 200", resp1.StatusCode)
	}
	resp2 := postCompletion(t, ts.URL, `{"prompt":"a","max_tokens":1}`)
	resp2.Body.Close()
	if resp2.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("second status = %d, want 429", resp2.StatusCode)
	}
}

func TestCompletionsInvalidJSON(t *testing.T) {
	srv := NewServer(NewTokenBucket(100, 100))
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp := postCompletion(t, ts.URL, `{not json`)
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400", resp.StatusCode)
	}
}
