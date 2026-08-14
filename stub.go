package llmkit

import "context"

// Stub is a canned Client for tests and dev modes.
type Stub struct {
	chat    Result
	history Result
	tools   ToolResult
	embed   EmbedResult
	err     error
}

// StubOption customizes a Stub.
type StubOption func(*Stub)

// WithStubChat sets the canned Chat result. A plain string is wrapped
// into a Result with no usage.
func WithStubChat(r any) StubOption {
	return func(s *Stub) {
		if t, ok := r.(string); ok {
			s.chat = Result{Text: t}
			return
		}
		s.chat = r.(Result)
	}
}

// WithStubHistory sets the canned ChatHistory result.
func WithStubHistory(r Result) StubOption {
	return func(s *Stub) { s.history = r }
}

// WithStubTools sets the canned ChatWithTools result.
func WithStubTools(r ToolResult) StubOption {
	return func(s *Stub) { s.tools = r }
}

// WithStubEmbed sets the canned Embed result.
func WithStubEmbed(r EmbedResult) StubOption {
	return func(s *Stub) { s.embed = r }
}

// WithStubError makes every method return err.
func WithStubError(err error) StubOption {
	return func(s *Stub) { s.err = err }
}

// NewStub returns a Stub with sensible non-empty defaults so the
// zero-configuration case exercises pipelines end to end.
func NewStub(opts ...StubOption) *Stub {
	s := &Stub{
		chat:    Result{Text: `{"ok":true}`},
		history: Result{Text: `{"ok":true}`},
		tools:   ToolResult{Content: `{"ok":true}`},
		embed:   EmbedResult{Vector: []float32{0.1, 0.2, 0.3}},
	}
	for _, opt := range opts {
		opt(s)
	}
	return s
}

// Chat returns the canned result.
func (s *Stub) Chat(ctx context.Context, system, user string) (Result, error) {
	return s.chat, s.err
}

// ChatHistory returns the canned result.
func (s *Stub) ChatHistory(ctx context.Context, system string, msgs []Message) (Result, error) {
	return s.history, s.err
}

// ChatWithTools returns the canned result.
func (s *Stub) ChatWithTools(ctx context.Context, system string, msgs []Message, tools []ToolDefinition) (ToolResult, error) {
	return s.tools, s.err
}

// Embed returns the canned result.
func (s *Stub) Embed(ctx context.Context, model, text string) (EmbedResult, error) {
	return s.embed, s.err
}
