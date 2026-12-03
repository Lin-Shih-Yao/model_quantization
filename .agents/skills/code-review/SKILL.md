---
name: code-review
description: >-
  Runs an independent Maker-Checker code review using a single isolated `pro` subagent
  with a fresh context window over `git diff` and changed files. Use whenever the user
  asks to review code, check recent changes, or audit a diff (e.g. "review code",
  "幫我 review", "審查程式碼").
---

# Independent Maker-Checker Code Review Skill

This skill enforces a single-reviewer **Maker-Checker** workflow: the authoring context does not self-approve its own code. Instead, **one** isolated `pro` subagent inspects the diff in a fresh context window with strict evidence requirements.

---

## Workflow

### 1. Gather the Target Diff
1. Check `git status` and `git diff` (both unstaged and `--cached`).
2. If the working tree is clean and no target commit was specified, inspect the latest commit via `git show --stat HEAD` and `git diff HEAD~1`.
3. Run existing unit tests (e.g., `pytest` or relevant `tests/test_*.py`) so test results are available alongside the review.

### 2. Invoke One Isolated `pro` Reviewer Subagent
Launch **1** subagent via `invoke_subagent`:
- `TypeName`: `"research"` (strictly read-only; cannot mutate files)
- `Model`: `"pro"` (maximum reasoning depth)
- `Role`: `"Independent Code Reviewer"`
- `Prompt`: Pass **only** the `git diff` (or list of changed files + commit range) and the checklist below. Do **not** include the author's reasoning or justification so the reviewer remains unbiased.

#### Mandatory Review Checklist
Instruct the reviewer to check only real, verifiable issues backed by **exact file path and line numbers**:
1. **Numerical & Tensor Safety**: Division-by-zero guards (`scale == 0`), `dtype` (`bfloat16`/`float16`/`int8`) and `device` (`cuda`/`mps`/`cpu`) alignment, tensor shape assumptions.
2. **VRAM & Resource Management**: PyTorch forward/pre-forward hooks properly detached (`remove()`), memory cleanup (`empty_cache()`, `gc.collect()`), file/process cleanup.
3. **Cross-Platform & Edge Cases**: `multiprocessing` (`spawn` on macOS vs `fork` on Linux), UTF-8 file I/O, empty-input handling, error paths.
4. **Code Quality**: No duplicated logic, concise single-purpose helpers, no breaking changes to public interfaces.
5. **Repo Hygiene**: No Chinese characters in `src/`, `scripts/`, `tests/`, `README.md`, or `FINAL_REPORT.md`; no hardcoded tokens or secrets.

#### Required Output Format from Reviewer
- **Verdict**: `APPROVED` or `CHANGES_REQUIRED`
- **Findings** (grouped by `Critical`, `Major`, `Minor`): Each item must include `file:line`, concrete impact, and suggested fix. Skip vague stylistic nitpicks.

### 3. Report & Convergence Loop (Max 2 Rounds)
1. Present the reviewer's verdict, test results, and findings concisely to the user.
2. If `CHANGES_REQUIRED` and the user wants fixes applied, fix the `Critical` / `Major` items, re-run tests, and send the updated `git diff` back to the same reviewer subagent via `send_message` (capped at **2 review rounds**).
