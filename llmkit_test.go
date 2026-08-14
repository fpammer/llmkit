package llmkit_test

import (
	"testing"

	"github.com/fpammer/llmkit"
)

func TestTypesSurface(t *testing.T) {
	r := llmkit.Result{Text: "x", Usage: &llmkit.Usage{PromptTokens: 1}}
	if r.Text != "x" || r.Usage.PromptTokens != 1 {
		t.Fatalf("r = %+v", r)
	}
	tr := llmkit.ToolResult{ToolCalls: []llmkit.ToolCall{{ID: "1", Name: "f"}}}
	if tr.ToolCalls[0].ID != "1" {
		t.Fatalf("tr = %+v", tr)
	}
}
