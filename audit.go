package llmkit

import (
	"context"
	"time"
)

// auditCall invokes the audit hook when one is registered. It must
// never panic the caller: a panicking observer is recovered and logged.
func (c *HTTPClient) auditCall(ctx context.Context, method string, u *Usage, d time.Duration, err error) {
	if c.audit == nil {
		return
	}
	e := AuditEvent{Method: method, Model: c.model, Duration: d, Err: err}
	if u != nil {
		e.PromptTokens, e.CompletionTokens = u.PromptTokens, u.CompletionTokens
	}
	c.audit(ctx, e)
}
