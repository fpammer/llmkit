package llmkit

import (
	"encoding/json"
	"testing"
)

func TestBuildSystemMessageHostGating(t *testing.T) {
	sys := buildSystemMessage("api.openai.com", "be plain")
	if s, ok := sys.Content.(string); !ok || s != "be plain" {
		t.Fatalf("openai system content = %#v", sys.Content)
	}
	sys = buildSystemMessage("openrouter.ai", "cache me")
	blocks, ok := sys.Content.([]wireContentBlock)
	if !ok || len(blocks) != 1 {
		t.Fatalf("openrouter system content = %#v", sys.Content)
	}
	if blocks[0].CacheControl == nil || blocks[0].CacheControl.Type != "ephemeral" {
		t.Fatalf("cache_control = %#v", blocks[0].CacheControl)
	}
}

func TestBuildRequestBodyStreamGating(t *testing.T) {
	c := New("https://openrouter.ai/api/v1", "k", "m")
	body := buildRequestBody(c, []wireMessage{{Role: "user", Content: "hi"}}, true)
	var raw map[string]any
	if err := json.Unmarshal(body, &raw); err != nil {
		t.Fatal(err)
	}
	if raw["stream"] != true {
		t.Errorf("stream = %v, want true", raw["stream"])
	}
	if _, has := raw["stream_options"]; has {
		t.Error("stream_options must be absent for non-OpenAI hosts")
	}

	oc := New("https://api.openai.com/v1", "k", "m")
	obody := buildRequestBody(oc, []wireMessage{{Role: "user", Content: "hi"}}, true)
	json.Unmarshal(obody, &raw)
	if raw["stream"] != true {
		t.Errorf("openai stream = %v", raw["stream"])
	}
	so, ok := raw["stream_options"].(map[string]any)
	if !ok || so["include_usage"] != true {
		t.Errorf("stream_options = %#v", raw["stream_options"])
	}

	nbody := buildRequestBody(c, []wireMessage{{Role: "user", Content: "hi"}}, false)
	raw = map[string]any{}
	json.Unmarshal(nbody, &raw)
	if _, has := raw["stream"]; has {
		t.Error("stream must be absent when false (omitempty)")
	}
}

func TestToWireMessageToolCalls(t *testing.T) {
	m := Message{Role: "assistant", ToolCalls: []ToolCall{{ID: "1", Name: "f", Args: json.RawMessage(`{"a":1}`)}, {ID: "2", Name: "g"}}}
	w := toWireMessage(m)
	if len(w.ToolCalls) != 2 || w.ToolCalls[0].Function.Arguments != `{"a":1}` {
		t.Fatalf("w = %+v", w)
	}
	if w.ToolCalls[1].Function.Arguments != "{}" {
		t.Fatalf("empty args must serialize as {}: %q", w.ToolCalls[1].Function.Arguments)
	}
}

func TestNormalizeUsage(t *testing.T) {
	// OpenRouter shape
	u := normalizeUsage(&wireUsage{PromptTokens: 100, PromptCacheHitTokens: 80, PromptCacheMissTokens: 20})
	if u.CachedTokens != 80 || u.CacheMissTokens != 20 {
		t.Errorf("openrouter: %+v", u)
	}
	// DeepSeek-native shape
	u = normalizeUsage(&wireUsage{PromptTokens: 100, PromptTokensDetails: &wirePromptTokensDetails{CachedTokens: 70, CacheWriteTokens: 30}})
	if u.CachedTokens != 70 || u.CacheMissTokens != 30 {
		t.Errorf("deepseek: %+v", u)
	}
	// plain
	u = normalizeUsage(&wireUsage{PromptTokens: 100, CompletionTokens: 5, TotalTokens: 105})
	if u.CachedTokens != 0 || u.CacheMissTokens != 100 || u.PromptTokens != 100 {
		t.Errorf("plain: %+v", u)
	}
}
