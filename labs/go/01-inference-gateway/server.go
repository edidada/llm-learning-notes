package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"
)

const (
	maxPromptTokens = 64
	maxNewTokensCap = 128
)

type completionRequest struct {
	Prompt    string `json:"prompt"`
	MaxTokens int    `json:"max_tokens"`
	Stream    bool   `json:"stream"`
}

type completionChoice struct {
	Index int    `json:"index"`
	Text  string `json:"text"`
}

type completionResponse struct {
	ID      string             `json:"id"`
	Object  string             `json:"object"`
	Model   string             `json:"model"`
	Choices []completionChoice `json:"choices"`
	Tokens  int                `json:"completion_tokens"`
}

// Server is a tiny OpenAI-compatible-ish inference gateway with a rate
// limiter, context-window trimming and SSE streaming.
type Server struct {
	bucket *TokenBucket
	now    func() time.Time
	idSeq  int
}

func NewServer(bucket *TokenBucket) *Server {
	return &Server{bucket: bucket, now: time.Now}
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/completions", s.handleCompletions)
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("ok"))
	})
	return mux
}

func (s *Server) handleCompletions(w http.ResponseWriter, r *http.Request) {
	if s.bucket != nil && !s.bucket.Allow(s.now()) {
		http.Error(w, `{"error":"rate_limit_exceeded"}`, http.StatusTooManyRequests)
		return
	}

	var req completionRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, `{"error":"invalid_json"}`, http.StatusBadRequest)
		return
	}
	if req.MaxTokens <= 0 {
		req.MaxTokens = 8
	}
	if req.MaxTokens > maxNewTokensCap {
		req.MaxTokens = maxNewTokensCap
	}

	promptTokens := TrimToWindow(strings.Fields(req.Prompt), 0, maxPromptTokens)
	s.idSeq++
	id := fmt.Sprintf("cmpl-%d", s.idSeq)
	tokens := mockGenerate(strings.Join(promptTokens, " "), req.MaxTokens)

	if req.Stream {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		flusher, _ := w.(http.Flusher)
		for i, t := range tokens {
			payload, _ := json.Marshal(completionResponse{
				ID:     id,
				Object: "text_completion.chunk",
				Model:  "mock-llm-0.1",
				Choices: []completionChoice{
					{Index: 0, Text: t},
				},
				Tokens: i + 1,
			})
			fmt.Fprintf(w, "data: %s\n\n", payload)
			if flusher != nil {
				flusher.Flush()
			}
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
		if flusher != nil {
			flusher.Flush()
		}
		return
	}

	text := strings.Join(tokens, "")
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(completionResponse{
		ID:      id,
		Object:  "text_completion",
		Model:   "mock-llm-0.1",
		Choices: []completionChoice{{Index: 0, Text: text}},
		Tokens:  len(tokens),
	})
}

// mockGenerate is a deterministic stand-in for a real model: each token is
// "t<index> " so tests can assert on the exact output.
func mockGenerate(prompt string, maxTokens int) []string {
	base := len(strings.Fields(prompt))
	tokens := make([]string, maxTokens)
	for i := range tokens {
		tokens[i] = fmt.Sprintf("t%d ", base+i)
	}
	return tokens
}
