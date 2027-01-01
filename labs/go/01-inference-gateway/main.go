package main

import (
	"log"
	"net/http"
	"os"
)

func main() {
	addr := os.Getenv("ADDR")
	if addr == "" {
		addr = ":8080"
	}
	bucket := NewTokenBucket(5, 1) // 5-request burst, 1 req/s
	srv := NewServer(bucket)
	log.Printf("inference-gateway listening on %s", addr)
	log.Fatal(http.ListenAndServe(addr, srv.Handler()))
}
