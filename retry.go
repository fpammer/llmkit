package llmkit

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
)

// postOnce performs exactly one POST attempt. In this form (retry
// disabled) it is the whole non-streaming transport.
func (c *HTTPClient) postOnce(ctx context.Context, method, path string, body []byte) (*wireResponse, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		c.baseURL+path, bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	if c.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		log.Printf("llmkit %s: model=%s http do: %v", method, c.model, err)
		return nil, fmt.Errorf("llmkit http: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		b, _ := io.ReadAll(resp.Body)
		log.Printf("llmkit %s: model=%s status=%d body=%s",
			method, c.model, resp.StatusCode, truncate(string(b), 500))
		return nil, fmt.Errorf("llmkit api status %d: %s", resp.StatusCode, truncate(string(b), 500))
	}
	var out wireResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, fmt.Errorf("parse response: %w", err)
	}
	if out.Error != nil && out.Error.Message != "" {
		return nil, fmt.Errorf("llmkit error: %s", out.Error.Message)
	}
	if len(out.Choices) == 0 {
		return nil, fmt.Errorf("llmkit returned no choices")
	}
	return &out, nil
}
