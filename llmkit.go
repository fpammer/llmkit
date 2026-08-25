// Package llmkit is a minimal, hardened OpenAI-compatible chat client
// shared across the pammer.it Go services.
//
// Chat and ChatHistory stream server-sent events with a stall watchdog:
// a call aborts when the body produces no bytes for the stall window
// (keep-alive comments count as output), but healthy long generations
// are never killed by a total-duration timeout. ChatWithTools and Embed
// use plain non-streaming requests. Prompt caching is automatic:
// system prompts carry an ephemeral cache_control marker on every host
// except api.openai.com, which manages caching itself.
//
// The client is intentionally generic (messages in, text out);
// prompt-building and response-parsing belong to callers.
package llmkit

import (
	"context"
	"encoding/json"
)

// Message is one conversational turn. Role is "user", "assistant", or
// "tool". ToolCalls is set on assistant turns that request tool
// execution; ToolCallID and Name are set on role="tool" turns that
// return a tool's output.
type Message struct {
	Role       string     `json:"role"`
	Content    string     `json:"content,omitempty"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
	Name       string     `json:"name,omitempty"`
}

// ToolCall is one assistant-initiated tool invocation. ID and Name come
// from the model's response and are passed through unchanged on the
// next turn.
type ToolCall struct {
	ID   string          `json:"id"`
	Name string          `json:"name"`
	Args json.RawMessage `json:"args"`
}

// ToolDefinition is one OpenAI-compatible tool definition.
type ToolDefinition struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Parameters  json.RawMessage `json:"parameters"`
}

// ToolResult is the parsed assistant turn from ChatWithTools. Content
// is the model's text (empty when only tool_calls are returned).
// ToolCalls is non-empty when the model wants to call tools.
type ToolResult struct {
	Content   string
	ToolCalls []ToolCall
	Usage     *Usage
	Truncated bool
}

// Usage is the token accounting for one call, normalized across the
// OpenRouter shape (prompt_cache_hit_tokens/prompt_cache_miss_tokens)
// and the DeepSeek-native shape (prompt_tokens_details).
type Usage struct {
	PromptTokens     int
	CompletionTokens int
	TotalTokens      int
	CachedTokens     int
	CacheMissTokens  int
}

// Result is the outcome of one streamed chat call. Truncated reports
// finish_reason "length" or "content_filter": Text is present but
// incomplete.
type Result struct {
	Text      string
	Usage     *Usage
	Truncated bool
}

// EmbedResult is the outcome of one embeddings call.
type EmbedResult struct {
	Vector []float32
	Tokens int
}

// Client sends chat turns to an OpenAI-compatible endpoint and returns
// the assistant's text.
type Client interface {
	// Chat streams one system+user turn and returns the accumulated
	// text.
	Chat(ctx context.Context, system, user string) (Result, error)
	// ChatHistory streams a system message plus a full multi-turn
	// conversation. Providers handle true multi-turn better than
	// history stuffed into one user string.
	ChatHistory(ctx context.Context, system string, msgs []Message) (Result, error)
	// ChatWithTools sends the conversation plus tool definitions and
	// returns either tool calls or text. Non-streaming by design:
	// assembling tool_call argument deltas from SSE is not worth it.
	ChatWithTools(ctx context.Context, system string, msgs []Message, tools []ToolDefinition) (ToolResult, error)
	// Embed returns the embedding vector for text using the given
	// model (e.g. "openai/text-embedding-3-small").
	Embed(ctx context.Context, model, text string) (EmbedResult, error)
}
