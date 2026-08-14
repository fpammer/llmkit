package llmkit

import (
	"context"
	"errors"
	"testing"
)

func TestStubDefaults(t *testing.T) {
	s := NewStub()
	res, err := s.Chat(context.Background(), "sys", "user")
	if err != nil || res.Text == "" {
		t.Fatalf("res=%+v err=%v", res, err)
	}
	if _, err := s.ChatWithTools(context.Background(), "", nil, nil); err != nil {
		t.Fatalf("tools: %v", err)
	}
	if _, err := s.Embed(context.Background(), "m", "t"); err != nil {
		t.Fatalf("embed: %v", err)
	}
}

func TestStubConfigured(t *testing.T) {
	boom := errors.New("stub boom")
	s := NewStub(
		WithStubChat(Result{Text: "chat canned", Usage: &Usage{TotalTokens: 3}}),
		WithStubTools(ToolResult{ToolCalls: []ToolCall{{ID: "9", Name: "f"}}}),
		WithStubEmbed(EmbedResult{Vector: []float32{1}}),
		WithStubError(boom),
	)
	if _, err := s.ChatHistory(context.Background(), "", nil); !errors.Is(err, boom) {
		t.Fatalf("history err = %v, want boom", err)
	}
	// error applies to every method
	if _, err := s.Chat(context.Background(), "", ""); !errors.Is(err, boom) {
		t.Fatalf("chat err = %v", err)
	}
}

func TestStubChatStringConvenience(t *testing.T) {
	ok := NewStub(WithStubChat("plain string convenience"))
	res, _ := ok.Chat(context.Background(), "", "")
	if res.Text != "plain string convenience" {
		t.Fatalf("text = %q", res.Text)
	}
}
