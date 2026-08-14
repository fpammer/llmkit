package llmkit

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"
)

func TestRetriesOn429(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if calls.Add(1) == 1 {
			w.Header().Set("Retry-After", "0")
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":{"message":"rate limited"}}`))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`))
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m", WithRetries(2), WithBackoff(time.Millisecond, 10*time.Millisecond))
	res, err := c.ChatWithTools(context.Background(), "", []Message{{Role: "user", Content: "u"}}, nil)
	if err != nil {
		t.Fatalf("chatWithTools: %v", err)
	}
	if res.Content != "ok" {
		t.Fatalf("content = %q", res.Content)
	}
	if calls.Load() != 2 {
		t.Fatalf("calls = %d, want 2", calls.Load())
	}
}

func TestRetriesExhausted(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"error":{"message":"boom"}}`))
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m", WithRetries(2), WithBackoff(time.Millisecond, 10*time.Millisecond))
	_, err := c.ChatWithTools(context.Background(), "", []Message{{Role: "user", Content: "u"}}, nil)
	if err == nil {
		t.Fatal("expected error after exhausted retries")
	}
	if calls.Load() != 3 { // 1 + 2 retries
		t.Fatalf("calls = %d, want 3", calls.Load())
	}
}

func TestNoRetryWhenDisabled(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m") // default: retries off
	_, err := c.ChatWithTools(context.Background(), "", []Message{{Role: "user", Content: "u"}}, nil)
	if err == nil {
		t.Fatal("expected error")
	}
	if calls.Load() != 1 {
		t.Fatalf("calls = %d, want 1", calls.Load())
	}
}

func TestRetryContextCancel(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m", WithRetries(5), WithBackoff(50*time.Millisecond, time.Second))
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := c.ChatWithTools(ctx, "", []Message{{Role: "user", Content: "u"}}, nil); err == nil {
		t.Fatal("expected ctx error")
	}
}

func TestStreamingDoesNotRetry(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusTooManyRequests)
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m", WithRetries(3), WithBackoff(time.Millisecond, 10*time.Millisecond))
	_, err := c.Chat(context.Background(), "s", "u")
	if err == nil {
		t.Fatal("expected error")
	}
	if calls.Load() != 1 {
		t.Fatalf("streaming retried: calls = %d, want 1", calls.Load())
	}
}
