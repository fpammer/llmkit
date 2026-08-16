package llmkit

import (
	"context"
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

func TestWithLabelTagsLogLines(t *testing.T) {
	c := New("http://localhost:11434/v1", "k", "m", WithLabel("eval"))
	if got := c.tag("Chat"); got != "llmkit Chat [eval]" {
		t.Errorf("tag = %q, want %q", got, "llmkit Chat [eval]")
	}
	c2 := New("http://localhost:11434/v1", "k", "m")
	if got := c2.tag("ChatHistory"); got != "llmkit ChatHistory" {
		t.Errorf("unlabeled tag = %q, want %q", got, "llmkit ChatHistory")
	}
}
