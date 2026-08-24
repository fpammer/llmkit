package llmkit

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

// identityRecorder captures request headers and serves a minimal chat
// completion over SSE.
type identityRecorder struct {
	ua, title, referer atomic.Pointer[string]
}

func (rec *identityRecorder) handler(t *testing.T) http.Handler {
	t.Helper()
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		set := func(dst *atomic.Pointer[string], v string) { dst.Store(&v) }
		set(&rec.ua, r.Header.Get("User-Agent"))
		set(&rec.title, r.Header.Get("X-Title"))
		set(&rec.referer, r.Header.Get("HTTP-Referer"))
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, `{"choices":[{"delta":{"content":"ok"}}]}`)
		writeSSE(w, "[DONE]")
	})
}

func (rec *identityRecorder) get(p *atomic.Pointer[string]) string {
	if v := p.Load(); v != nil {
		return *v
	}
	return ""
}

func TestChatSendsDefaultUserAgent(t *testing.T) {
	rec := &identityRecorder{}
	srv := httptest.NewServer(rec.handler(t))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	if _, err := c.Chat(context.Background(), "sys", "user"); err != nil {
		t.Fatalf("chat: %v", err)
	}
	ua := rec.get(&rec.ua)
	if ua == "" || ua == "Go-http-client/1.1" {
		t.Fatalf("expected llmkit default user agent, got %q", ua)
	}
	if !strings.HasPrefix(ua, "llmkit/") {
		t.Fatalf("user agent should start with llmkit/, got %q", ua)
	}
	if rec.get(&rec.title) != "" || rec.get(&rec.referer) != "" {
		t.Fatal("attribution headers must be absent without WithAppInfo")
	}
}

func TestChatUserAgentOverride(t *testing.T) {
	rec := &identityRecorder{}
	srv := httptest.NewServer(rec.handler(t))
	defer srv.Close()

	c := New(srv.URL, "k", "m", WithUserAgent("myapp/1.2.3"))
	if _, err := c.Chat(context.Background(), "sys", "user"); err != nil {
		t.Fatalf("chat: %v", err)
	}
	if ua := rec.get(&rec.ua); ua != "myapp/1.2.3" {
		t.Fatalf("user agent = %q, want myapp/1.2.3", ua)
	}
}

func TestChatWithToolsSendsUserAgent(t *testing.T) {
	var ua string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ua = r.Header.Get("User-Agent")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`))
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	if _, err := c.ChatWithTools(context.Background(), "sys", []Message{{Role: "user", Content: "u"}}, nil); err != nil {
		t.Fatalf("chatWithTools: %v", err)
	}
	if !strings.HasPrefix(ua, "llmkit/") {
		t.Fatalf("user agent = %q, want llmkit/ prefix", ua)
	}
}

func TestEmbedSendsUserAgent(t *testing.T) {
	var ua string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ua = r.Header.Get("User-Agent")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"embedding":[0.1]}],"usage":{"prompt_tokens":1}}`))
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	if _, err := c.Embed(context.Background(), "m", "x"); err != nil {
		t.Fatalf("embed: %v", err)
	}
	if !strings.HasPrefix(ua, "llmkit/") {
		t.Fatalf("user agent = %q, want llmkit/ prefix", ua)
	}
}

func TestOpenRouterAttributionHeaders(t *testing.T) {
	rec := &identityRecorder{}
	srv := httptest.NewServer(rec.handler(t))
	defer srv.Close()

	// Host stays openrouter.ai; baseURL is redirected to the test
	// server, mirroring how stream_test.go pins hosts.
	c := New("https://openrouter.ai/api/v1", "k", "m",
		WithAppInfo("myapp", "https://myapp.example"))
	c.baseURL = srv.URL
	if _, err := c.Chat(context.Background(), "sys", "user"); err != nil {
		t.Fatalf("chat: %v", err)
	}
	if got := rec.get(&rec.title); got != "myapp" {
		t.Fatalf("X-Title = %q, want myapp", got)
	}
	if got := rec.get(&rec.referer); got != "https://myapp.example" {
		t.Fatalf("HTTP-Referer = %q, want https://myapp.example", got)
	}
}

func TestAttributionHeadersAbsentOffOpenRouter(t *testing.T) {
	rec := &identityRecorder{}
	srv := httptest.NewServer(rec.handler(t))
	defer srv.Close()

	c := New(srv.URL, "k", "m",
		WithAppInfo("myapp", "https://myapp.example"))
	if _, err := c.Chat(context.Background(), "sys", "user"); err != nil {
		t.Fatalf("chat: %v", err)
	}
	if rec.get(&rec.title) != "" || rec.get(&rec.referer) != "" {
		t.Fatalf("attribution headers must be absent off openrouter: X-Title=%q HTTP-Referer=%q",
			rec.get(&rec.title), rec.get(&rec.referer))
	}
}
