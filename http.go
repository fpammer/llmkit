package llmkit

import (
	"net/http"
	"net/url"
	"strings"
	"time"
)

// HTTPClient is an OpenAI-compatible chat/embeddings client. Construct
// with New; the zero value is not usable.
type HTTPClient struct {
	baseURL     string
	host        string
	apiKey      string
	model       string
	sessionID   string
	temperature float64
	stall       time.Duration
	maxRetries  int
	baseBackoff time.Duration
	maxBackoff  time.Duration
	jsonMode    bool
	toolChoice  string
	label       string
	audit       AuditFunc
	http        *http.Client
}

// tag returns the log prefix for a call to method, including the
// client label (set via WithLabel) when present, e.g.
// "llmkit Chat [eval]". Labels let multi-client applications attribute
// log lines to the calling phase.
func (c *HTTPClient) tag(method string) string {
	if c.label != "" {
		return "llmkit " + method + " [" + c.label + "]"
	}
	return "llmkit " + method
}

// New constructs a client pointing at an OpenAI-compatible base URL
// (e.g. "https://openrouter.ai/api/v1" or
// "http://localhost:11434/v1"). There is deliberately no
// total-duration timeout: healthy long generations must not be killed.
func New(baseURL, apiKey, model string, opts ...Option) *HTTPClient {
	c := &HTTPClient{
		baseURL:     strings.TrimRight(baseURL, "/"),
		apiKey:      apiKey,
		model:       model,
		temperature: 0.4,
		stall:       2 * time.Minute,
		baseBackoff: 1 * time.Second,
		maxBackoff:  30 * time.Second,
		http:        &http.Client{},
	}
	if u, err := url.Parse(c.baseURL); err == nil {
		c.host = u.Hostname()
	}
	for _, opt := range opts {
		opt(c)
	}
	if c.stall <= 0 {
		c.stall = 2 * time.Minute
	}
	return c
}
