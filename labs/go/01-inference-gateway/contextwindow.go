package main

// TrimToWindow enforces a context window: keep at most `window` tokens.
// The first `systemTokens` tokens (system prompt) are always preserved if the
// budget allows; the remaining budget is filled with the most recent tokens.
func TrimToWindow(tokens []string, systemTokens, window int) []string {
	if window <= 0 {
		return nil
	}
	if len(tokens) <= window {
		return append([]string(nil), tokens...)
	}
	if systemTokens >= window {
		out := make([]string, window)
		copy(out, tokens[:window])
		return out
	}
	keepRecent := window - systemTokens
	out := make([]string, 0, window)
	out = append(out, tokens[:systemTokens]...)
	out = append(out, tokens[len(tokens)-keepRecent:]...)
	return out
}
