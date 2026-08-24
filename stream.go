package llmkit

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"strings"
	"sync/atomic"
	"time"
)

// defaultStall is the no-output window after which a streamed call is
// aborted when no explicit stall was configured.
const defaultStall = 2 * time.Minute

// maxOutputBytes caps the accumulated assistant output. A model stuck
// in a repeat loop keeps the stream alive (defeating the stall
// watchdog) and would otherwise grow without bound.
const maxOutputBytes = 1 << 20

// Chat streams one system+user turn at the configured temperature and
// returns the accumulated assistant text. The SSE wire format is an
// implementation detail: callers receive one complete string, so output
// is only produced once the model finished. An empty stream is a hard
// error, never a silent empty result.
func (c *HTTPClient) Chat(ctx context.Context, system, user string) (Result, error) {
	var msgs []wireMessage
	if system != "" {
		msgs = append(msgs, buildSystemMessage(c.host, system))
	}
	msgs = append(msgs, wireMessage{Role: "user", Content: user})
	return c.doStream(ctx, "Chat", msgs)
}

// ChatHistory streams a system message followed by the conversation
// history as a real messages[] array.
func (c *HTTPClient) ChatHistory(ctx context.Context, system string, msgs []Message) (Result, error) {
	wire := make([]wireMessage, 0, len(msgs)+1)
	if system != "" {
		wire = append(wire, buildSystemMessage(c.host, system))
	}
	for _, m := range msgs {
		wire = append(wire, toWireMessage(m))
	}
	return c.doStream(ctx, "ChatHistory", wire)
}

// doStream is the transport: request, SSE scan loop, stall watchdog,
// truncation and output-cap guards. Ported from snoozejob's hardened
// client.
func (c *HTTPClient) doStream(ctx context.Context, method string, msgs []wireMessage) (Result, error) {
	start := time.Now()
	raw := buildRequestBody(c, msgs, true)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		c.baseURL+"/chat/completions", bytes.NewReader(raw))
	if err != nil {
		return Result{}, fmt.Errorf("build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	c.setIdentityHeaders(req.Header)
	if c.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}
	sctx, cancel := context.WithCancel(ctx)
	defer cancel()
	var stalled atomic.Bool
	resp, err := c.http.Do(req.WithContext(sctx))
	if err != nil {
		log.Printf("%s: model=%s http do: %v", c.tag(method), c.model, err)
		err = fmt.Errorf("llmkit http: %w", err)
		c.auditCall(ctx, method, nil, time.Since(start), err)
		return Result{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		body, _ := io.ReadAll(resp.Body)
		log.Printf("%s: model=%s status=%d body=%s", c.tag(method), c.model, resp.StatusCode, truncate(string(body), 500))
		err = fmt.Errorf("llmkit api status %d: %s", resp.StatusCode, truncate(string(body), 500))
		c.auditCall(ctx, method, nil, time.Since(start), err)
		return Result{}, err
	}

	// The stall watchdog governs the body only: a provider that takes a
	// long time to send headers is alive, and the caller's context
	// still bounds that phase. Keep-alive comments and every received
	// line reset the window.
	watchdog := time.AfterFunc(c.stall, func() {
		stalled.Store(true)
		cancel()
	})
	defer watchdog.Stop()

	var content strings.Builder
	var usage *Usage
	truncated := false
	sawDone, sawFinish := false, false
	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for scanner.Scan() {
		watchdog.Reset(c.stall)
		line := scanner.Text()
		if line == "" || strings.HasPrefix(line, ":") {
			continue // event boundary or SSE keep-alive comment
		}
		payload, ok := strings.CutPrefix(line, "data:")
		if !ok {
			continue // not a data event (event:, id:, retry:)
		}
		payload = strings.TrimSpace(payload)
		if payload == "" {
			continue
		}
		if payload == "[DONE]" {
			sawDone = true
			break
		}
		var chunk wireStreamChunk
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
			if stalled.Load() {
				log.Printf("%s: model=%s stalled (no data for %s)", c.tag(method), c.model, c.stall)
				err = fmt.Errorf("llmkit stalled (no data for %s): partial line: %w", c.stall, err)
				c.auditCall(ctx, method, nil, time.Since(start), err)
				return Result{}, err
			}
			log.Printf("%s: model=%s parse chunk: %v", c.tag(method), c.model, err)
			err = fmt.Errorf("parse stream chunk: %w", err)
			c.auditCall(ctx, method, nil, time.Since(start), err)
			return Result{}, err
		}
		if chunk.Error != nil {
			msg := chunk.Error.Message
			if msg == "" {
				msg = chunk.Error.Type
			}
			if msg == "" {
				msg = "unknown api error"
			}
			log.Printf("%s: model=%s api error: %s", c.tag(method), c.model, msg)
			err = fmt.Errorf("llmkit error: %s", msg)
			c.auditCall(ctx, method, nil, time.Since(start), err)
			return Result{}, err
		}
		if chunk.Usage != nil {
			usage = normalizeUsage(chunk.Usage)
		}
		if len(chunk.Choices) > 0 {
			content.WriteString(chunk.Choices[0].Delta.Content)
			if reason := chunk.Choices[0].FinishReason; reason != "" {
				sawFinish = true
				if reason == "length" || reason == "content_filter" {
					truncated = true
				}
			}
			if content.Len() > maxOutputBytes {
				log.Printf("%s: model=%s output exceeded %d bytes", c.tag(method), c.model, maxOutputBytes)
				err = fmt.Errorf("llmkit output exceeded %d bytes", maxOutputBytes)
				c.auditCall(ctx, method, nil, time.Since(start), err)
				return Result{}, err
			}
		}
	}
	if err := scanner.Err(); err != nil {
		if stalled.Load() {
			log.Printf("%s: model=%s stalled (no data for %s)", c.tag(method), c.model, c.stall)
			err = fmt.Errorf("llmkit stalled (no data for %s): %w", c.stall, err)
		} else {
			log.Printf("%s: model=%s read stream: %v", c.tag(method), c.model, err)
			err = fmt.Errorf("read stream: %w", err)
		}
		c.auditCall(ctx, method, nil, time.Since(start), err)
		return Result{}, err
	}
	out := content.String()
	if strings.TrimSpace(out) == "" {
		log.Printf("%s: model=%s returned empty response", c.tag(method), c.model)
		err = fmt.Errorf("llmkit returned empty response")
		c.auditCall(ctx, method, nil, time.Since(start), err)
		return Result{}, err
	}
	if !sawDone && !sawFinish {
		log.Printf("%s: model=%s stream ended without [DONE]/finish_reason", c.tag(method), c.model)
		err = fmt.Errorf("llmkit stream ended without [DONE]/finish_reason (output may be truncated)")
		c.auditCall(ctx, method, nil, time.Since(start), err)
		return Result{}, err
	}
	if truncated {
		log.Printf("%s: model=%s output truncated by token limit or filter", c.tag(method), c.model)
	}
	if usage != nil {
		log.Printf("%s: model=%s prompt_tokens=%d completion_tokens=%d total_tokens=%d cached_tokens=%d cache_miss_tokens=%d duration=%s", c.tag(method), c.model, usage.PromptTokens, usage.CompletionTokens, usage.TotalTokens, usage.CachedTokens, usage.CacheMissTokens, time.Since(start))
	} else {
		log.Printf("%s: model=%s duration=%s (no usage data)", c.tag(method), c.model, time.Since(start))
	}
	c.auditCall(ctx, method, usage, time.Since(start), nil)
	return Result{Text: out, Usage: usage}, nil
}
