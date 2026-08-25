package llmkit

import (
	"context"
	"time"
)

// auditCall invokes the audit hook when one is registered.
func (c *HTTPClient) auditCall(ctx context.Context, method string, u *Usage, d time.Duration, truncated bool, err error) {
	if c.audit == nil {
		return
	}
	e := AuditEvent{Method: method, Model: c.model, Label: c.label, Duration: d, Truncated: truncated, Err: err}
	if u != nil {
		e.PromptTokens, e.CompletionTokens = u.PromptTokens, u.CompletionTokens
		e.Usage = u
	}
	c.audit(ctx, e)
}
