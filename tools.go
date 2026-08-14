package llmkit

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"
)

// ChatWithTools sends a system message, the conversation history, and
// tool definitions. When the model returns tool_calls they are parsed
// into ToolResult.ToolCalls (Content empty). Otherwise the assistant
// text is returned in ToolResult.Content. Non-streaming by design.
func (c *HTTPClient) ChatWithTools(ctx context.Context, system string, msgs []Message, tools []ToolDefinition) (ToolResult, error) {
	start := time.Now()
	wire := make([]wireMessage, 0, len(msgs)+1)
	if system != "" {
		wire = append(wire, buildSystemMessage(c.host, system))
	}
	for _, m := range msgs {
		wire = append(wire, toWireMessage(m))
	}
	req := wireRequest{
		Model:       c.model,
		SessionID:   c.sessionID,
		Messages:    wire,
		Temperature: c.temperature,
	}
	for _, td := range tools {
		req.Tools = append(req.Tools, wireToolDef{Type: "function", Function: wireToolFunction{
			Name: td.Name, Description: td.Description, Parameters: td.Parameters,
		}})
	}
	if c.jsonMode {
		req.ResponseFormat = &wireResponseFormat{Type: "json_object"}
	}
	raw, err := json.Marshal(req)
	if err != nil {
		return ToolResult{}, fmt.Errorf("marshal request: %w", err)
	}
	res, usage, err := c.post(ctx, "ChatWithTools", "/chat/completions", raw)
	if err != nil {
		c.auditCall(ctx, "ChatWithTools", nil, time.Since(start), err)
		return ToolResult{}, err
	}
	out := c.decodeToolResult(res, usage)
	c.auditCall(ctx, "ChatWithTools", usage, time.Since(start), nil)
	return out, nil
}

// decodeToolResult extracts text and tool calls from a non-streaming
// response.
func (c *HTTPClient) decodeToolResult(res *wireResponse, usage *Usage) ToolResult {
	if res == nil || len(res.Choices) == 0 {
		return ToolResult{}
	}
	content, _ := messageContent(res.Choices[0].Message)
	out := ToolResult{Content: content}
	for _, tc := range res.Choices[0].Message.ToolCalls {
		out.ToolCalls = append(out.ToolCalls, ToolCall{
			ID:   tc.ID,
			Name: tc.Function.Name,
			Args: json.RawMessage(tc.Function.Arguments),
		})
	}
	return out
}

// post performs the non-streaming request, returning the parsed
// response (whose Usage is normalized on demand by callers).
func (c *HTTPClient) post(ctx context.Context, method, path string, body []byte) (*wireResponse, *Usage, error) {
	resp, err := c.postOnce(ctx, method, path, body)
	if err != nil {
		return nil, nil, err
	}
	return resp, normalizeUsage(resp.Usage), nil
}

// messageContent extracts the text content from a chat message,
// handling plain-string, nil, and array-of-blocks content.
func messageContent(m wireMessage) (string, error) {
	switch v := m.Content.(type) {
	case nil:
		return "", nil
	case string:
		return v, nil
	case []wireContentBlock:
		var parts []string
		for _, b := range v {
			parts = append(parts, b.Text)
		}
		return strings.Join(parts, ""), nil
	case []interface{}:
		var parts []string
		for _, item := range v {
			block, ok := item.(map[string]interface{})
			if !ok {
				continue
			}
			text, _ := block["text"].(string)
			parts = append(parts, text)
		}
		return strings.Join(parts, ""), nil
	default:
		return "", fmt.Errorf("unsupported message content type %T", m.Content)
	}
}
