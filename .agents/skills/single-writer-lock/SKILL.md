---
name: single-writer-lock
description: >-
  Enforces a Single-Writer / Multi-Reader concurrency policy so that when one AI agent
  is actively editing files in this repository, all other agents and subagents remain
  strictly read-only to prevent edit conflicts. Use before editing code or spawning
  subagents/swarms in parallel.
---

# Single-Writer / Read-Only Concurrency Guard Skill

Prevents race conditions, overwritten edits, and merge conflicts when multiple AI agents or subagents interact with `/Users/wanghuiyu/Desktop/model_quantization` concurrently.

---

## Core Policy: One Writer, All Others Read-Only

1. **Active Writer Lock (`.agents/.writer.lock`)**:
   - Before modifying any project file (`write_file`, `edit_file`, or file-mutating shell commands), check whether `.agents/.writer.lock` exists in the repository root.
   - **If `.agents/.writer.lock` exists and is held by another active session/agent**:
     - Enter **Strict Read-Only Mode** immediately.
     - Only read-only inspection (`read_file`, `git status`, `git diff`, `grep`, `ls`) is permitted.
     - **Do NOT** call `write_file`, `edit_file`, or any command that modifies repository files.
     - Inform the user who holds the lock (session ID, timestamp, task) and ask whether to wait in read-only mode or explicitly override/clear the lock.
   - **If no active lock exists**:
     - Create `.agents/.writer.lock` containing the current session identifier, UTC timestamp, and scope of files being edited.
     - Perform the edits and verification tests.
     - Delete `.agents/.writer.lock` as soon as editing is complete (do not commit the lockfile).

2. **Subagent & Swarm Isolation**:
   - When spawning helper agents via `invoke_subagent` on the shared workspace (`Workspace: "inherit"`):
     - **At most 1 writer** (either the parent or one designated subagent, never both simultaneously).
     - **All other subagents MUST use `TypeName: "research"`** (read-only) so they can inspect code, review diffs, or research without modifying files.
   - If parallel writes are genuinely unavoidable, each extra writer must run in an isolated `Workspace: "share"` or `Workspace: "branch"` worktree, never in the shared working tree.
