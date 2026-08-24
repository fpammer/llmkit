# llmkit

A streaming LLM client for Go that I use in my personal projects.

- **Streaming** Chat and ChatHistory over SSE with a stall watchdog —
  aborts only when the model produces no output for the stall window;
  healthy long generations are never killed by a total-duration timeout.
- **Non-streaming** ChatWithTools (tool/function calls) and Embed
  (embeddings endpoint).
- **Prompt-cache aware** — system prompts carry an ephemeral
  `cache_control` marker for OpenRouter/DeepSeek (skipped for
  api.openai.com, which manages caching itself); `session_id` sticky
  routing for OpenRouter.
- **Identifies itself** — every request sends a `User-Agent` of
  `llmkit/<version>` (from Go build info) unless overridden with
  `WithUserAgent`; `WithAppInfo` adds OpenRouter's `X-Title` /
  `HTTP-Referer` attribution headers on openrouter.ai only.
- **Optional retries** on 429/5xx with exponential backoff, jitter, and
  `Retry-After` honored.
- **Optional audit hook** — observe every completed call for logging or
  persistence.
- Stdlib only. No external dependencies. Go 1.25+.

## Install

```bash
go get github.com/fpammer/llmkit
```

## Quick start

```go
c := llmkit.New("https://openrouter.ai/api/v1", os.Getenv("LLM_API_KEY"), "openai/gpt-4o-mini",
    llmkit.WithStall(5*time.Minute),
    llmkit.WithSessionID("myapp-eval"),
)
res, err := c.Chat(ctx, "You are concise.", "Summarize this.")
if err != nil {
    log.Fatal(err)
}
fmt.Println(res.Text)
fmt.Printf("tokens: %d + %d\n", res.Usage.PromptTokens, res.Usage.CompletionTokens)
```

## API

### `Client` interface

```go
type Client interface {
    Chat(ctx, system, user string) (Result, error)                                    // streaming
    ChatHistory(ctx, system string, msgs []Message) (Result, error)                  // streaming
    ChatWithTools(ctx, system string, msgs []Message, tools []ToolDefinition) (ToolResult, error) // non-streaming
    Embed(ctx, model, text string) (EmbedResult, error)                                // non-streaming
}
```

### Options

| Option | Default | Description |
|---|---|---|
| `WithTemperature(f)` | `0.4` | Sampling temperature (0 for JSON/classification) |
| `WithStall(d)` | `2m` | No-output window before aborting a stream |
| `WithSessionID(s)` | `""` | OpenRouter sticky-routing key |
| `WithUserAgent(ua)` | `"llmkit/<version>"` | User-Agent sent on every request |
| `WithAppInfo(title, url)` | off | OpenRouter `X-Title` / `HTTP-Referer` attribution |
| `WithRetries(n)` | `0` (off) | Retry count on 429/5xx |
| `WithBackoff(base, max)` | `1s, 30s` | Retry backoff bounds |
| `WithJSONMode()` | off | Request JSON object output |
| `WithAudit(fn)` | `nil` | Observe every completed call |

### Stub

`NewStub` returns a canned client for tests and dev mode:

```go
s := llmkit.NewStub(
    llmkit.WithStubChat("canned response"),
    llmkit.WithStubError(errors.New("simulate failure")),
)
```

## License

MIT
