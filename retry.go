package llmkit

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math/rand"
	"net/http"
	"strconv"
	"time"
)

// retryableError marks a failed attempt whose cause allows a retry.
// retryAfter carries a server-provided Retry-After hint (0 = none).
type retryableError struct {
	err        error
	retryAfter time.Duration
}

func (e *retryableError) Error() string { return e.err.Error() }
func (e *retryableError) Unwrap() error { return e.err }

// isRetryable reports whether err came from a 429/5xx response or a
// transport error.
func isRetryable(err error) bool {
	var re *retryableError
	return errors.As(err, &re)
}

// post performs the non-streaming request with the configured retry
// policy (429/5xx, exponential backoff with jitter, Retry-After honored,
// ctx-aware waits). Retries are non-streaming-only: a consumed SSE body
// cannot be replayed.
func (c *HTTPClient) post(ctx context.Context, method, path string, body []byte) (*wireResponse, *Usage, error) {
	backoff := c.baseBackoff
	var lastErr error
	for attempt := 0; attempt <= c.maxRetries; attempt++ {
		if attempt > 0 {
			d := time.Duration(float64(backoff) * (0.75 + rand.Float64()*0.5))
			select {
			case <-ctx.Done():
				return nil, nil, ctx.Err()
			case <-time.After(d):
			}
			backoff *= 2
			if backoff > c.maxBackoff {
				backoff = c.maxBackoff
			}
		}
		res, usage, err := c.postOnce(ctx, method, path, body)
		if err == nil {
			return res, usage, nil
		}
		if !isRetryable(err) {
			return nil, nil, err
		}
		var rerr *retryableError
		if errors.As(err, &rerr) && rerr.retryAfter > 0 && rerr.retryAfter < c.maxBackoff {
			backoff = rerr.retryAfter
		}
		lastErr = err
	}
	return nil, nil, lastErr
}

// postOnce performs exactly one POST attempt. Retryable failures (429,
// 5xx, transport errors) are wrapped in retryableError so post() can
// distinguish them without string matching.
func (c *HTTPClient) postOnce(ctx context.Context, method, path string, body []byte) (*wireResponse, *Usage, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		c.baseURL+path, bytes.NewReader(body))
	if err != nil {
		return nil, nil, fmt.Errorf("build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	c.setIdentityHeaders(req.Header)
	if c.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		log.Printf("%s: model=%s http do: %v", c.tag(method), c.model, err)
		return nil, nil, &retryableError{err: fmt.Errorf("llmkit http: %w", err)}
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode >= 500 {
		b, _ := io.ReadAll(resp.Body)
		apiErr := fmt.Errorf("llmkit api status %d: %s", resp.StatusCode, truncate(string(b), 500))
		retryAfter := time.Duration(0)
		if ra := resp.Header.Get("Retry-After"); ra != "" {
			if sec, err := strconv.Atoi(ra); err == nil && sec > 0 {
				retryAfter = time.Duration(sec) * time.Second
			}
		}
		return nil, nil, &retryableError{err: apiErr, retryAfter: retryAfter}
	}
	if resp.StatusCode >= 400 {
		b, _ := io.ReadAll(resp.Body)
		log.Printf("%s: model=%s status=%d body=%s", c.tag(method), c.model, resp.StatusCode, truncate(string(b), 500))
		return nil, nil, fmt.Errorf("llmkit api status %d: %s", resp.StatusCode, truncate(string(b), 500))
	}
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, nil, fmt.Errorf("read response: %w", err)
	}
	var out wireResponse
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, nil, fmt.Errorf("parse response: %w", err)
	}
	if out.Error != nil && out.Error.Message != "" {
		return nil, nil, fmt.Errorf("llmkit error: %s", out.Error.Message)
	}
	if len(out.Choices) == 0 {
		var env wireEnvelope
		if err := json.Unmarshal(raw, &env); err == nil && env.Data != nil && len(env.Data.Choices) > 0 {
			out = *env.Data
		} else {
			return nil, nil, fmt.Errorf("llmkit returned no choices")
		}
	}
	return &out, normalizeUsage(out.Usage), nil
}
