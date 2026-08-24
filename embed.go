package llmkit

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"time"
)

type embedRequest struct {
	Model string `json:"model"`
	Input string `json:"input"`
}

type embedResponseData struct {
	Embedding []float32 `json:"embedding"`
}

type embedResponse struct {
	Data  []embedResponseData `json:"data"`
	Usage struct {
		PromptTokens int `json:"prompt_tokens"`
	} `json:"usage"`
}

// Embed returns the embedding vector for text using the given model,
// along with the prompt token count.
func (c *HTTPClient) Embed(ctx context.Context, model, text string) (EmbedResult, error) {
	start := time.Now()
	body, err := json.Marshal(embedRequest{Model: model, Input: text})
	if err != nil {
		return EmbedResult{}, fmt.Errorf("marshal embed request: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		c.baseURL+"/embeddings", bytes.NewReader(body))
	if err != nil {
		return EmbedResult{}, fmt.Errorf("build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	c.setIdentityHeaders(req.Header)
	if c.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		log.Printf("%s: model=%s http do: %v", c.tag("Embed"), model, err)
		return EmbedResult{}, fmt.Errorf("llmkit http: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		b, _ := io.ReadAll(resp.Body)
		log.Printf("%s: model=%s status=%d body=%s", c.tag("Embed"), model, resp.StatusCode, truncate(string(b), 500))
		return EmbedResult{}, fmt.Errorf("llmkit api status %d: %s", resp.StatusCode, truncate(string(b), 500))
	}
	var out embedResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return EmbedResult{}, fmt.Errorf("decode embed response: %w", err)
	}
	if len(out.Data) == 0 {
		return EmbedResult{}, fmt.Errorf("llmkit empty embed response")
	}
	res := EmbedResult{Vector: out.Data[0].Embedding, Tokens: out.Usage.PromptTokens}
	c.auditCall(ctx, "Embed", &Usage{PromptTokens: out.Usage.PromptTokens}, time.Since(start), nil)
	return res, nil
}
