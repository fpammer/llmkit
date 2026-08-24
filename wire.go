package llmkit

import (
	"encoding/json"
	"unicode/utf8"
)

type wireCacheControl struct {
	Type string `json:"type"`
}

type wireContentBlock struct {
	Type         string            `json:"type"`
	Text         string            `json:"text"`
	CacheControl *wireCacheControl `json:"cache_control,omitempty"`
}

type wireToolFunction struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

type wireToolChoice struct {
	Type     string           `json:"type"`
	Function wireToolFunction `json:"function"`
}

type wireToolDef struct {
	Type     string           `json:"type"`
	Function wireToolFunction `json:"function"`
}

type wireToolCallFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type wireToolCall struct {
	ID       string               `json:"id"`
	Type     string               `json:"type"`
	Function wireToolCallFunction `json:"function"`
}

type wireMessage struct {
	Role       string         `json:"role"`
	Content    any            `json:"content"`
	ToolCalls  []wireToolCall `json:"tool_calls,omitempty"`
	ToolCallID string         `json:"tool_call_id,omitempty"`
	Name       string         `json:"name,omitempty"`
}

type wireStreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type wireResponseFormat struct {
	Type string `json:"type"`
}

type wireRequest struct {
	Model          string              `json:"model"`
	SessionID      string              `json:"session_id,omitempty"`
	Messages       []wireMessage       `json:"messages"`
	Temperature    float64             `json:"temperature"`
	Tools          []wireToolDef       `json:"tools,omitempty"`
	ToolChoice     *wireToolChoice     `json:"tool_choice,omitempty"`
	Stream         bool                `json:"stream,omitempty"`
	StreamOptions  *wireStreamOptions  `json:"stream_options,omitempty"`
	ResponseFormat *wireResponseFormat `json:"response_format,omitempty"`
}

type wirePromptTokensDetails struct {
	CachedTokens     int `json:"cached_tokens,omitempty"`
	CacheWriteTokens int `json:"cache_write_tokens,omitempty"`
}

type wireUsage struct {
	PromptTokens          int                      `json:"prompt_tokens"`
	CompletionTokens      int                      `json:"completion_tokens"`
	TotalTokens           int                      `json:"total_tokens"`
	PromptTokensDetails   *wirePromptTokensDetails `json:"prompt_tokens_details,omitempty"`
	PromptCacheHitTokens  int                      `json:"prompt_cache_hit_tokens,omitempty"`
	PromptCacheMissTokens int                      `json:"prompt_cache_miss_tokens,omitempty"`
}

type wireChoice struct {
	Index        int         `json:"index"`
	Message      wireMessage `json:"message"`
	FinishReason string      `json:"finish_reason"`
}

type wireResponse struct {
	Choices []wireChoice  `json:"choices"`
	Usage   *wireUsage    `json:"usage,omitempty"`
	Error   *wireAPIError `json:"error,omitempty"`
}

type wireEnvelope struct {
	Data *wireResponse `json:"data"`
}

type wireAPIError struct {
	Message string `json:"message"`
	Type    string `json:"type"`
}

type wireDelta struct {
	Content string `json:"content"`
}

type wireStreamChoice struct {
	Delta        wireDelta `json:"delta"`
	FinishReason string    `json:"finish_reason"`
}

type wireStreamChunk struct {
	Choices []wireStreamChoice `json:"choices"`
	Usage   *wireUsage         `json:"usage,omitempty"`
	Error   *wireAPIError      `json:"error,omitempty"`
}

// buildSystemMessage returns the system message for the request. For
// non-OpenAI hosts the static system prompt is wrapped in a content
// block with an ephemeral cache_control marker so providers like
// OpenRouter and DeepSeek can reuse the prefix across calls.
// api.openai.com receives a plain string because it manages prompt
// caching automatically and may reject the non-standard field.
func buildSystemMessage(host, content string) wireMessage {
	if host == "api.openai.com" {
		return wireMessage{Role: "system", Content: content}
	}
	return wireMessage{
		Role: "system",
		Content: []wireContentBlock{{
			Type:         "text",
			Text:         content,
			CacheControl: &wireCacheControl{Type: "ephemeral"},
		}},
	}
}

// toWireMessage converts a public Message to the wire form, mapping
// tool calls into the OpenAI function-call shape. Empty Args
// serializes as the "{}" placeholder the API expects.
func toWireMessage(m Message) wireMessage {
	w := wireMessage{Role: m.Role, Content: m.Content, ToolCallID: m.ToolCallID, Name: m.Name}
	if len(m.ToolCalls) > 0 {
		w.ToolCalls = make([]wireToolCall, len(m.ToolCalls))
		for i, tc := range m.ToolCalls {
			args := string(tc.Args)
			if args == "" {
				args = "{}"
			}
			w.ToolCalls[i] = wireToolCall{
				ID: tc.ID, Type: "function",
				Function: wireToolCallFunction{Name: tc.Name, Arguments: args},
			}
		}
	}
	return w
}

// buildRequestBody assembles and marshals the chat request. stream=false
// omits the field entirely (omitempty).
func buildRequestBody(c *HTTPClient, msgs []wireMessage, stream bool) []byte {
	req := wireRequest{
		Model:       c.model,
		SessionID:   c.sessionID,
		Messages:    msgs,
		Temperature: c.temperature,
		Stream:      stream,
	}
	if stream && c.host == "api.openai.com" {
		req.StreamOptions = &wireStreamOptions{IncludeUsage: true}
	}
	if c.jsonMode {
		req.ResponseFormat = &wireResponseFormat{Type: "json_object"}
	}
	if c.toolChoice != "" {
		req.ToolChoice = &wireToolChoice{Type: "function", Function: wireToolFunction{Name: c.toolChoice}}
	}
	raw, _ := json.Marshal(req) // wire types are marshal-safe by construction
	return raw
}

// normalizeUsage maps a wire usage object onto the public Usage struct,
// normalizing both the OpenRouter shape and the DeepSeek-native shape.
func normalizeUsage(u *wireUsage) *Usage {
	if u == nil {
		return nil
	}
	out := &Usage{
		PromptTokens:     u.PromptTokens,
		CompletionTokens: u.CompletionTokens,
		TotalTokens:      u.TotalTokens,
	}
	switch {
	case u.PromptCacheHitTokens > 0 || u.PromptCacheMissTokens > 0:
		out.CachedTokens, out.CacheMissTokens = u.PromptCacheHitTokens, u.PromptCacheMissTokens
	case u.PromptTokensDetails != nil:
		out.CachedTokens, out.CacheMissTokens = u.PromptTokensDetails.CachedTokens, u.PromptTokensDetails.CacheWriteTokens
	default:
		out.CacheMissTokens = u.PromptTokens
	}
	return out
}

// truncate shortens s to at most n bytes without splitting a multi-byte
// rune, appending "..." when truncation happened.
func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	for n > 0 && !utf8.RuneStart(s[n]) {
		n-- // don't split a multi-byte rune
	}
	return s[:n] + "..."
}
