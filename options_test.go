package llmkit

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestDefaults(t *testing.T) {
	c := New("https://openrouter.ai/api/v1", "k", "m")
	if c.temperature != 0.4 {
		t.Errorf("temperature = %v, want 0.4", c.temperature)
	}
	if c.stall != 2*time.Minute {
		t.Errorf("stall = %v, want 2m", c.stall)
	}
	if c.maxRetries != 0 {
		t.Errorf("maxRetries = %v, want 0 (off)", c.maxRetries)
	}
	if c.host != "openrouter.ai" {
		t.Errorf("host = %q", c.host)
	}
	if c.baseURL != "https://openrouter.ai/api/v1" {
		t.Errorf("baseURL = %q", c.baseURL)
	}
	if c.jsonMode {
		t.Errorf("jsonMode should default off")
	}
}

func TestOptionsApplied(t *testing.T) {
	c := New("http://localhost:11434/v1/", "k", "m",
		WithTemperature(0),
		WithStall(5*time.Minute),
		WithSessionID("snoozejob-eval"),
		WithRetries(3),
		WithBackoff(500*time.Millisecond, 10*time.Second),
		WithJSONMode(),
		WithAudit(func(ctx context.Context, e AuditEvent) {}),
	)
	if c.temperature != 0 || c.stall != 5*time.Minute || c.sessionID != "snoozejob-eval" {
		t.Errorf("basic opts: %+v", c)
	}
	if c.maxRetries != 3 || c.baseBackoff != 500*time.Millisecond || c.maxBackoff != 10*time.Second {
		t.Errorf("retry opts: %+v", c)
	}
	if !c.jsonMode {
		t.Error("jsonMode not applied")
	}
	if c.audit == nil {
		t.Error("audit not applied")
	}
	if c.baseURL != "http://localhost:11434/v1" {
		t.Errorf("trailing slash not trimmed: %q", c.baseURL)
	}
}

func TestWithLabelInAuditEvent(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, `{"choices":[{"delta":{"content":"ok"}}]}`)
		writeSSE(w, "[DONE]")
	}))
	defer srv.Close()

	var labels []string
	c := New(srv.URL, "k", "m", WithLabel("eval"),
		WithAudit(func(ctx context.Context, e AuditEvent) { labels = append(labels, e.Label) }))
	if _, err := c.Chat(context.Background(), "sys", "user"); err != nil {
		t.Fatalf("chat: %v", err)
	}
	if len(labels) != 1 || labels[0] != "eval" {
		t.Fatalf("labels = %v, want one \"eval\"", labels)
	}
}
