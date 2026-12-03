# Repository Agent Rules

These rules apply automatically to every agent session operating in this repository.

## 1. Single-Writer / Read-Only Concurrency Guard (Automatic)
Before modifying any file (`write_file`, `edit_file`, or file-mutating shell commands), follow `.agents/skills/single-writer-lock/SKILL.md`:
- Check whether `.agents/.writer.lock` exists in the repository root.
- If held by another active agent/session, switch immediately to **Strict Read-Only Mode** (inspection only, no file edits) and notify the user.
- Otherwise, create `.agents/.writer.lock` with your session/task info before editing, and delete it immediately after edits finish.
- When launching subagents on the shared workspace (`Workspace: "inherit"`), keep at most **1 writer**; all other subagents must be read-only (`TypeName: "research"`).

## 2. Independent Maker-Checker Code Review (Automatic)
Whenever you finish modifying code under `src/`, `scripts/`, `tests/`, or `configs/` (not needed for pure Markdown/documentation-only edits), automatically follow `.agents/skills/code-review/SKILL.md`:
- Run relevant tests, then launch **1** isolated `pro` (`research`) subagent in a fresh context window to review `git diff` and report any `Critical` / `Major` / `Minor` findings with `file:line` evidence.

## 3. Inference Output Judging (Manual Only)
Do **not** automatically trigger `.agents/skills/wikitext-llm-judge/SKILL.md`. Run LLM-as-a-Judge evaluation on `results/raw/*.jsonl` only when the user explicitly asks to grade or judge inference outputs.
