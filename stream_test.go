package llmkit

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// writeSSE writes one SSE data event and flushes it to the client.
func writeSSE(w http.ResponseWriter, payload string) {
	fmt.Fprintf(w, "data: %s\n\n", payload)
	if fl, ok := w.(http.Flusher); ok {
		fl.Flush()
	}
}

// writeSSEComment writes one SSE keep-alive comment line and flushes.
func writeSSEComment(w http.ResponseWriter, text string) {
	fmt.Fprintf(w, ": %s\n\n", text)
	if fl, ok := w.(http.Flusher); ok {
		fl.Flush()
	}
}

func TestChatHappyPath(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, `{"choices":[{"delta":{"content":"hello"}}]}`)
		writeSSEComment(w, "OPENROUTER PROCESSING")
		writeSSE(w, `{"choices":[{"delta":{"content":" world"}}]}`)
		writeSSE(w, `{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`)
		writeSSE(w, "[DONE]")
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	res, err := c.Chat(context.Background(), "sys", "user")
	if err != nil {
		t.Fatalf("chat: %v", err)
	}
	if res.Text != "hello world" {
		t.Fatalf("got %q", res.Text)
	}
	if res.Usage == nil || res.Usage.PromptTokens != 10 || res.Usage.CompletionTokens != 5 {
		t.Fatalf("usage = %+v", res.Usage)
	}
}

func TestChatSessionID(t *testing.T) {
	var got string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var req wireRequest
		_ = json.Unmarshal(body, &req)
		got = req.SessionID
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, `{"choices":[{"delta":{"content":"ok"}}]}`)
		writeSSE(w, "[DONE]")
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m", WithSessionID("test-session"))
	if _, err := c.Chat(context.Background(), "sys", "user"); err != nil {
		t.Fatalf("chat: %v", err)
	}
	if got != "test-session" {
		t.Fatalf("expected session_id %q, got %q", "test-session", got)
	}
}

func TestChatCachesSystemPromptForOpenRouter(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var raw map[string]any
		if err := json.Unmarshal(body, &raw); err != nil {
			t.Fatalf("unmarshal request: %v", err)
		}
		messages, ok := raw["messages"].([]any)
		if !ok || len(messages) < 1 {
			t.Fatalf("expected at least one message, got %+v", raw["messages"])
		}
		sys, ok := messages[0].(map[string]any)
		if !ok || sys["role"] != "system" {
			t.Fatalf("expected first message role system, got %+v", messages[0])
		}
		blocks, ok := sys["content"].([]any)
		if !ok || len(blocks) != 1 {
			t.Fatalf("expected system content to be one content block, got %+v", sys["content"])
		}
		block, ok := blocks[0].(map[string]any)
		if !ok {
			t.Fatalf("expected content block object, got %T", blocks[0])
		}
		cacheControl, ok := block["cache_control"].(map[string]any)
		if !ok || cacheControl["type"] != "ephemeral" {
			t.Fatalf("expected ephemeral cache_control, got %+v", block["cache_control"])
		}
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, `{"choices":[{"delta":{"content":"ok"}}]}`)
		writeSSE(w, "[DONE]")
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	if _, err := c.Chat(context.Background(), "system prompt", "user prompt"); err != nil {
		t.Fatalf("chat: %v", err)
	}
}

func TestChatPlainSystemForOpenAI(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var req wireRequest
		if err := json.Unmarshal(body, &req); err != nil {
			t.Fatalf("unmarshal request: %v", err)
		}
		if len(req.Messages) < 1 {
			t.Fatalf("expected at least one message, got %d", len(req.Messages))
		}
		sys := req.Messages[0]
		if sys.Role != "system" {
			t.Fatalf("expected first message role system, got %q", sys.Role)
		}
		if s, ok := sys.Content.(string); !ok || s != "system prompt" {
			t.Fatalf("expected plain string system content, got %T %v", sys.Content, sys.Content)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, `{"choices":[{"delta":{"content":"ok"}}]}`)
		writeSSE(w, "[DONE]")
	}))
	defer srv.Close()

	c := New("https://api.openai.com/v1", "k", "m")
	c.baseURL = srv.URL // redirect to test server without changing host
	if _, err := c.Chat(context.Background(), "system prompt", "user prompt"); err != nil {
		t.Fatalf("chat: %v", err)
	}
}

func TestChatStreamRequestFields(t *testing.T) {
	mux := http.NewServeMux()
	var openaiReq, otherReq wireRequest
	var openaiAccept, otherAccept string
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &openaiReq)
		openaiAccept = r.Header.Get("Accept")
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, `{"choices":[{"delta":{"content":"ok"}}]}`)
		writeSSE(w, "[DONE]")
	})
	mux.HandleFunc("/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &otherReq)
		otherAccept = r.Header.Get("Accept")
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, `{"choices":[{"delta":{"content":"ok"}}]}`)
		writeSSE(w, "[DONE]")
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	// Non-OpenAI host: served at "/" so baseURL+"/chat/completions" hits mux.
	if _, err := New(srv.URL, "k", "m").Chat(context.Background(), "s", "u"); err != nil {
		t.Fatalf("chat other: %v", err)
	}
	// OpenAI host: host stays api.openai.com, baseURL redirected to the mux path.
	c := New("https://api.openai.com/v1", "k", "m")
	c.baseURL = srv.URL + "/v1"
	if _, err := c.Chat(context.Background(), "s", "u"); err != nil {
		t.Fatalf("chat openai: %v", err)
	}

	if !otherReq.Stream {
		t.Error("stream flag missing on non-OpenAI request")
	}
	if otherReq.StreamOptions != nil {
		t.Error("stream_options must be omitted for non-OpenAI hosts")
	}
	if otherAccept != "text/event-stream" {
		t.Errorf("non-OpenAI Accept = %q, want text/event-stream", otherAccept)
	}
	if !openaiReq.Stream {
		t.Error("stream flag missing on OpenAI request")
	}
	if openaiReq.StreamOptions == nil || !openaiReq.StreamOptions.IncludeUsage {
		t.Error("stream_options.include_usage missing on OpenAI request")
	}
	if openaiAccept != "text/event-stream" {
		t.Errorf("OpenAI Accept = %q, want text/event-stream", openaiAccept)
	}
}

func TestChatEmptyStreamIsError(t *testing.T) {
	cases := []struct {
		name    string
		events  []string
		wantErr string
	}{
		{"choices but no content", []string{
			`{"choices":[{"delta":{}}]}`,
			`{"choices":[{"delta":{},"finish_reason":"stop"}]}`,
			"[DONE]",
		}, "llmkit returned empty response"},
		{"no choices at all", []string{`{"choices":[]}`, "[DONE]"}, "llmkit returned empty response"},
		{"stream ends without DONE after keep-alive only", []string{": ping"}, "llmkit stream ended without"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			events := tc.events
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				for _, ev := range events {
					if strings.HasPrefix(ev, ":") {
						writeSSEComment(w, strings.TrimPrefix(ev, ": "))
						continue
					}
					writeSSE(w, ev)
				}
			}))
			defer srv.Close()

			c := New(srv.URL, "k", "m")
			res, err := c.Chat(context.Background(), "sys", "user")
			if err == nil {
				t.Fatalf("expected error, got output %q", res.Text)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("err = %v, want %q", err, tc.wantErr)
			}
		})
	}
}

func TestChatStreamErrorChunk(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, `{"choices":[{"delta":{"content":"par"}}]}`)
		writeSSE(w, `{"error":{"message":"insufficient credits","type":"insufficient_credits"}}`)
		writeSSE(w, "[DONE]")
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	res, err := c.Chat(context.Background(), "sys", "user")
	if err == nil {
		t.Fatalf("expected error, got output %q", res.Text)
	}
	if !strings.Contains(err.Error(), "insufficient credits") {
		t.Fatalf("err = %v, want api error message", err)
	}
}

func TestChatStallAborts(t *testing.T) {
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, `{"choices":[{"delta":{"content":"par"}}]}`)
		<-release // provider went silent mid-stream
	}))
	t.Cleanup(func() { close(release); srv.Close() })

	c := New(srv.URL, "k", "m", WithStall(50*time.Millisecond))
	start := time.Now()
	res, err := c.Chat(context.Background(), "sys", "user")
	if err == nil {
		t.Fatalf("expected stall error, got output %q", res.Text)
	}
	if !strings.Contains(err.Error(), "stalled") {
		t.Fatalf("err = %v, want stalled error", err)
	}
	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Fatalf("stall abort took %s, want fast", elapsed)
	}
}

func TestChatCallerCancelIsNotStall(t *testing.T) {
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, `{"choices":[{"delta":{"content":"par"}}]}`)
		<-release
	}))
	t.Cleanup(func() { close(release); srv.Close() })

	c := New(srv.URL, "k", "m", WithStall(time.Hour)) // stall watchdog far away
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(100 * time.Millisecond)
		cancel()
	}()
	_, err := c.Chat(ctx, "sys", "user")
	if err == nil {
		t.Fatal("expected error on caller cancel")
	}
	if strings.Contains(err.Error(), "stalled") {
		t.Fatalf("caller cancel misreported as stall: %v", err)
	}
}

func TestChatKeepAlivePreventsStall(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for i := 0; i < 5; i++ {
			time.Sleep(40 * time.Millisecond)
			writeSSEComment(w, "OPENROUTER PROCESSING")
		}
		writeSSE(w, `{"choices":[{"delta":{"content":"done"}}]}`)
		writeSSE(w, "[DONE]")
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m", WithStall(200*time.Millisecond)) // stall < total runtime, wide margin for slow CI
	res, err := c.Chat(context.Background(), "sys", "user")
	if err != nil {
		t.Fatalf("chat: %v", err)
	}
	if res.Text != "done" {
		t.Fatalf("text = %q, want %q", res.Text, "done")
	}
}

func TestChatCRLFLineEndings(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		// Some providers emit SSE with CRLF line endings.
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\r\n\r\n"+
			"data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\r\n\r\n"+
			"data: [DONE]\r\n\r\n")
		if fl, ok := w.(http.Flusher); ok {
			fl.Flush()
		}
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	res, err := c.Chat(context.Background(), "sys", "user")
	if err != nil {
		t.Fatalf("chat: %v", err)
	}
	if res.Text != "hello world" {
		t.Fatalf("text = %q, want %q", res.Text, "hello world")
	}
}

func TestChatUsageOnlyFinalChunk(t *testing.T) {
	// OpenAI with stream_options.include_usage sends a final chunk that
	// carries usage but an empty choices array.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, `{"choices":[{"delta":{"content":"ok"}}]}`)
		writeSSE(w, `{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}`)
		writeSSE(w, "[DONE]")
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	res, err := c.Chat(context.Background(), "sys", "user")
	if err != nil {
		t.Fatalf("chat: %v", err)
	}
	if res.Text != "ok" {
		t.Fatalf("text = %q, want %q", res.Text, "ok")
	}
}

func TestChatOversizedLineIsError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, `{"choices":[{"delta":{"content":"x`+strings.Repeat("a", 2<<20)+`"}}]}`)
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	res, err := c.Chat(context.Background(), "sys", "user")
	if err == nil {
		t.Fatalf("expected error for >1MB line, got %q", res.Text)
	}
	if !strings.Contains(err.Error(), "read stream") {
		t.Fatalf("err = %v, want read stream error", err)
	}
}

func TestChatTruncatedAtEOFFails(t *testing.T) {
	// Connection closes cleanly mid-report: no [DONE], no finish_reason.
	// This must surface as an error, never as a complete-looking result.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, `{"choices":[{"delta":{"content":"## partial report"}}]}`)
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	res, err := c.Chat(context.Background(), "sys", "user")
	if err == nil {
		t.Fatalf("expected truncation error, got output %q", res.Text)
	}
	if !strings.Contains(err.Error(), "without [DONE]/finish_reason") {
		t.Fatalf("err = %v, want truncation error", err)
	}
}

func TestChatStreamTruncatedEmptyReportsTruncation(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		// Stream that sends reasoning only, then cuts with no [DONE] or finish_reason
		writeSSE(w, `{"choices":[{"delta":{"reasoning_content":"thinking..."}}]}`)
		writeSSE(w, `{"choices":[{"delta":{"reasoning_content":"more..."}}]}`)
		// EOF — no [DONE], no finish_reason
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	res, err := c.Chat(context.Background(), "sys", "user")
	if err == nil {
		t.Fatalf("expected error, got output %q", res.Text)
	}
	if strings.Contains(err.Error(), "returned empty response") {
		t.Fatalf("should report truncation, not empty response: %v", err)
	}
	if !strings.Contains(err.Error(), "stream ended without") {
		t.Fatalf("should report stream-ended-without: %v", err)
	}
}

func TestChatFinishReasonWithoutDONEOK(t *testing.T) {
	// Some providers end the stream with finish_reason but no [DONE].
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, `{"choices":[{"delta":{"content":"ok"}}]}`)
		writeSSE(w, `{"choices":[{"delta":{},"finish_reason":"stop"}]}`)
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	res, err := c.Chat(context.Background(), "sys", "user")
	if err != nil {
		t.Fatalf("chat: %v", err)
	}
	if res.Text != "ok" {
		t.Fatalf("text = %q, want %q", res.Text, "ok")
	}
}

func TestChatOutputCap(t *testing.T) {
	half := strings.Repeat("a", 600<<10) // two chunks total 1.2MB > 1MB cap
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, `{"choices":[{"delta":{"content":"`+half+`"}}]}`)
		writeSSE(w, `{"choices":[{"delta":{"content":"`+half+`"}}]}`)
		writeSSE(w, "[DONE]")
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	res, err := c.Chat(context.Background(), "sys", "user")
	if err == nil {
		t.Fatalf("expected output-cap error, got %d bytes", len(res.Text))
	}
	if !strings.Contains(err.Error(), "exceeded") {
		t.Fatalf("err = %v, want output-cap error", err)
	}
}

func TestChatErrorChunkEmptyMessage(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, `{"error":{"message":"","type":"rate_limited","code":429}}`)
		writeSSE(w, "[DONE]")
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	res, err := c.Chat(context.Background(), "sys", "user")
	if err == nil {
		t.Fatalf("expected error, got output %q", res.Text)
	}
	if !strings.Contains(err.Error(), "rate_limited") {
		t.Fatalf("err = %v, want fallback to error type", err)
	}
}

func TestChatTruncatedFlag(t *testing.T) {
	cases := []struct {
		name        string
		finish      string
		wantTruncat bool
	}{
		{"content_filter", "content_filter", true},
		{"length", "length", true},
		{"stop", "stop", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				writeSSE(w, `{"choices":[{"delta":{"content":"ok"}}]}`)
				writeSSE(w, `{"choices":[{"delta":{},"finish_reason":"`+tc.finish+`"}]}`)
				writeSSE(w, "[DONE]")
			}))
			defer srv.Close()

			c := New(srv.URL, "k", "m")
			res, err := c.Chat(context.Background(), "sys", "user")
			if err != nil {
				t.Fatalf("finish_reason %s should not be fatal: %v", tc.finish, err)
			}
			if res.Text != "ok" {
				t.Fatalf("text = %q, want %q", res.Text, "ok")
			}
			if res.Truncated != tc.wantTruncat {
				t.Fatalf("Truncated = %v, want %v", res.Truncated, tc.wantTruncat)
			}
		})
	}
}

func TestChatTruncatedFlagInAuditEvent(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, `{"choices":[{"delta":{"content":"ok"}}]}`)
		writeSSE(w, `{"choices":[{"delta":{},"finish_reason":"length"}]}`)
		writeSSE(w, "[DONE]")
	}))
	defer srv.Close()

	var events []AuditEvent
	c := New(srv.URL, "k", "m", WithAudit(func(ctx context.Context, e AuditEvent) {
		events = append(events, e)
	}))
	if _, err := c.Chat(context.Background(), "sys", "user"); err != nil {
		t.Fatalf("chat: %v", err)
	}
	if len(events) != 1 || !events[0].Truncated {
		t.Fatalf("audit events = %+v, want one truncated event", events)
	}
}

func TestChatSlowHeadersNotStalled(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Provider is alive but takes longer than the stall window to
		// send headers (prompt-cache building, buffering proxy).
		time.Sleep(300 * time.Millisecond)
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, `{"choices":[{"delta":{"content":"ok"}}]}`)
		writeSSE(w, "[DONE]")
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m", WithStall(100*time.Millisecond)) // stall < header latency
	res, err := c.Chat(context.Background(), "sys", "user")
	if err != nil {
		t.Fatalf("chat: %v", err)
	}
	if res.Text != "ok" {
		t.Fatalf("text = %q, want %q", res.Text, "ok")
	}
}

func TestChatHistoryMessagesOrder(t *testing.T) {
	var got wireRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		json.Unmarshal(body, &got)
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, `{"choices":[{"delta":{"content":"ok"}}]}`)
		writeSSE(w, "[DONE]")
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	res, err := c.ChatHistory(context.Background(), "be brief", []Message{
		{Role: "user", Content: "q1"},
		{Role: "assistant", Content: "a1"},
		{Role: "user", Content: "q2"},
	})
	if err != nil {
		t.Fatalf("chatHistory: %v", err)
	}
	if res.Text != "ok" {
		t.Fatalf("text = %q", res.Text)
	}
	if len(got.Messages) != 4 || got.Messages[0].Role != "system" ||
		got.Messages[1].Content != "q1" || got.Messages[2].Content != "a1" || got.Messages[3].Content != "q2" {
		t.Fatalf("messages = %+v", got.Messages)
	}
}
