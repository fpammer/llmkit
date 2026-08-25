package llmkit

import (
	"context"
	"time"
)

// Option customizes a Client at construction time.
type Option func(*HTTPClient)

// WithTemperature sets the sampling temperature. Use 0 for
// deterministic outputs (JSON extraction, classification); ~0.4 for
// prose.
func WithTemperature(temp float64) Option {
	return func(c *HTTPClient) { c.temperature = temp }
}

// WithStall sets how long the response body may produce no bytes
// before a streamed call is aborted (keep-alive comments count as
// output; the pre-header phase is bounded only by the caller's
// context). Values <= 0 select the 2-minute default.
func WithStall(d time.Duration) Option {
	return func(c *HTTPClient) { c.stall = d }
}

// WithSessionID sets the OpenRouter session_id sticky-routing key.
// Empty disables it.
func WithSessionID(id string) Option {
	return func(c *HTTPClient) { c.sessionID = id }
}

// WithRetries enables retries on 429/5xx responses with exponential
// backoff and jitter. n <= 0 disables retries (the default).
func WithRetries(n int) Option {
	return func(c *HTTPClient) { c.maxRetries = n }
}

// WithBackoff overrides the retry backoff bounds (defaults 1s base,
// 30s max). Only meaningful together with WithRetries.
func WithBackoff(base, max time.Duration) Option {
	return func(c *HTTPClient) { c.baseBackoff, c.maxBackoff = base, max }
}

// WithLabel attaches the given label to every AuditEvent emitted for
// this client. Use one client per application phase (eval, dedup,
// discover) so interleaved audit output stays attributable.
func WithLabel(label string) Option {
	return func(c *HTTPClient) { c.label = label }
}

// WithUserAgent overrides the User-Agent header sent on every request.
// The default identifies the library: "llmkit/<version>". Set this to
// your application's name and version so providers can attribute
// traffic, e.g. "myapp/1.2.3".
func WithUserAgent(ua string) Option {
	return func(c *HTTPClient) { c.userAgent = ua }
}

// WithAppInfo sets application attribution for OpenRouter: the X-Title
// and HTTP-Referer headers, used for app ranking on the OpenRouter
// leaderboard. Only sent to openrouter.ai; ignored by every other
// provider.
func WithAppInfo(title, url string) Option {
	return func(c *HTTPClient) {
		c.appTitle = title
		c.appURL = url
	}
}

// WithJSONMode requests JSON object output via response_format.
func WithJSONMode() Option {
	return func(c *HTTPClient) { c.jsonMode = true }
}

// WithToolChoice forces every request from this client to call the
// named function (OpenAI tool_choice object form). Empty means auto.
func WithToolChoice(name string) Option {
	return func(c *HTTPClient) {
		c.toolChoice = name
	}
}

// AuditEvent describes one completed call for auditing.
type AuditEvent struct {
	Method           string // "Chat", "ChatHistory", "ChatWithTools", "Embed"
	Model            string
	Label            string // client label set via WithLabel, if any
	PromptTokens     int
	CompletionTokens int
	Usage            *Usage // full token accounting when the provider reported it
	Duration         time.Duration
	Truncated        bool
	Err              error
}

// AuditFunc observes every completed call. Persistence and redaction
// are the caller's business.
type AuditFunc func(ctx context.Context, e AuditEvent)

// WithAudit registers an observer invoked after every call, successful
// or not.
func WithAudit(fn AuditFunc) Option {
	return func(c *HTTPClient) { c.audit = fn }
}
