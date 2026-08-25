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
)

func TestChatWithToolsRoundTrip(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var req wireRequest
		if err := json.Unmarshal(body, &req); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		// Tool definitions must arrive in the OpenAI function shape.
		if len(req.Tools) != 1 || req.Tools[0].Type != "function" || req.Tools[0].Function.Name != "get_price" {
			t.Fatalf("tools = %+v", req.Tools)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"","tool_calls":[` +
			`{"id":"call_1","type":"function","function":{"name":"get_price","arguments":"{\"ticker\":\"VOO\"}"}}]}}]}`))
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	res, err := c.ChatWithTools(context.Background(), "you trade", []Message{{Role: "user", Content: "price of VOO?"}},
		[]ToolDefinition{{Name: "get_price", Description: "Get a price", Parameters: json.RawMessage(`{"type":"object"}`)}})
	if err != nil {
		t.Fatalf("chatWithTools: %v", err)
	}
	if len(res.ToolCalls) != 1 || res.ToolCalls[0].ID != "call_1" || res.ToolCalls[0].Name != "get_price" {
		t.Fatalf("toolCalls = %+v", res.ToolCalls)
	}
	if string(res.ToolCalls[0].Args) != `{"ticker":"VOO"}` {
		t.Fatalf("args = %s", res.ToolCalls[0].Args)
	}
}

func TestChatWithToolsTextOnly(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"just text"}}]}`))
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	res, err := c.ChatWithTools(context.Background(), "", []Message{{Role: "user", Content: "hi"}}, nil)
	if err != nil {
		t.Fatalf("chatWithTools: %v", err)
	}
	if res.Content != "just text" || len(res.ToolCalls) != 0 {
		t.Fatalf("res = %+v", res)
	}
}

func TestChatWithToolsNoChoices(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[]}`))
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	_, err := c.ChatWithTools(context.Background(), "", []Message{{Role: "user", Content: "hi"}}, nil)
	if err == nil || !strings.Contains(err.Error(), "no choices") {
		t.Fatalf("err = %v, want no choices", err)
	}
}

func TestChatWithToolsDataEnvelope(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":{"choices":[{"message":{"role":"assistant","content":"hi"}}],` +
			`"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}},"success":true}`))
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	res, err := c.ChatWithTools(context.Background(), "", []Message{{Role: "user", Content: "hi"}}, nil)
	if err != nil {
		t.Fatalf("chatWithTools: %v", err)
	}
	if res.Content != "hi" {
		t.Fatalf("content = %q", res.Content)
	}
	if res.Usage == nil || res.Usage.TotalTokens != 15 {
		t.Fatalf("usage = %+v, want TotalTokens 15", res.Usage)
	}
}

func TestChatWithToolsAPIError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"error":{"message":"bad model","type":"invalid_request_error"}}`))
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	_, err := c.ChatWithTools(context.Background(), "", []Message{{Role: "user", Content: "hi"}}, nil)
	if err == nil || !strings.Contains(err.Error(), "bad model") {
		t.Fatalf("err = %v, want api error", err)
	}
}

func TestChatWithToolsUsage(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"hi"}}],
			"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`)
	}))
	defer srv.Close()
	c := New(srv.URL, "k", "m")
	res, err := c.ChatWithTools(context.Background(), "s", []Message{{Role: "user", Content: "u"}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.Usage == nil || res.Usage.TotalTokens != 15 {
		t.Fatalf("usage = %+v, want TotalTokens 15", res.Usage)
	}
}

func TestWithToolChoice(t *testing.T) {
	var body []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ = io.ReadAll(r.Body)
		fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","tool_calls":[
			{"id":"1","type":"function","function":{"name":"report","arguments":"{}"}}]}}]}`)
	}))
	defer srv.Close()
	c := New(srv.URL, "k", "m", WithToolChoice("report"))
	_, err := c.ChatWithTools(context.Background(), "s", []Message{{Role: "user", Content: "u"}},
		[]ToolDefinition{{Name: "report", Description: "d", Parameters: json.RawMessage(`{}`)}})
	if err != nil {
		t.Fatal(err)
	}
	var req struct {
		ToolChoice *struct {
			Type     string                `json:"type"`
			Function struct{ Name string } `json:"function"`
		} `json:"tool_choice"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		t.Fatal(err)
	}
	if req.ToolChoice == nil || req.ToolChoice.Function.Name != "report" {
		t.Fatalf("tool_choice = %+v, want forced function report", req.ToolChoice)
	}
}

func TestJSONModeRequestShape(t *testing.T) {
	var got wireRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		json.Unmarshal(body, &got)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"{}"}}]}`))
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m", WithJSONMode())
	if _, err := c.ChatWithTools(context.Background(), "sys", []Message{{Role: "user", Content: "u"}}, nil); err != nil {
		t.Fatalf("chatWithTools: %v", err)
	}
	if got.ResponseFormat == nil || got.ResponseFormat.Type != "json_object" {
		t.Fatalf("response_format = %#v", got.ResponseFormat)
	}
}

func TestEmbed(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasSuffix(r.URL.Path, "/embeddings") {
			t.Errorf("path = %s", r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"embedding":[0.1,0.2]}],"usage":{"prompt_tokens":7}}`))
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	res, err := c.Embed(context.Background(), "text-embedding-3-small", "hello")
	if err != nil {
		t.Fatalf("embed: %v", err)
	}
	if len(res.Vector) != 2 || res.Vector[1] != 0.2 || res.Tokens != 7 {
		t.Fatalf("res = %+v", res)
	}
}

func TestEmbedEmptyDataIsError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[]}`))
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	if _, err := c.Embed(context.Background(), "m", "x"); err == nil {
		t.Fatal("expected error for empty data")
	}
}

func TestChatWithToolsTruncatedFlag(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"partial answ"},"finish_reason":"length"}]}`))
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	res, err := c.ChatWithTools(context.Background(), "", []Message{{Role: "user", Content: "hi"}}, nil)
	if err != nil {
		t.Fatalf("chatWithTools: %v", err)
	}
	if res.Content != "partial answ" || !res.Truncated {
		t.Fatalf("res = %+v", res)
	}
}

func TestChatWithToolsNotTruncatedOnStop(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"full"},"finish_reason":"stop"}]}`))
	}))
	defer srv.Close()

	c := New(srv.URL, "k", "m")
	res, err := c.ChatWithTools(context.Background(), "", []Message{{Role: "user", Content: "hi"}}, nil)
	if err != nil {
		t.Fatalf("chatWithTools: %v", err)
	}
	if res.Truncated {
		t.Fatalf("res.Truncated = true on finish_reason=stop")
	}
}
