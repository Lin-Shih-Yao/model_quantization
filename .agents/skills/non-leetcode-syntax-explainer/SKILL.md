---
name: non-leetcode-syntax-explainer
description: >-
  Explains any non-LeetCode, system-level, or PyTorch-specific syntax encountered
  during code review, contrasting it with familiar LeetCode patterns for the user.
---

# Non-LeetCode Syntax Explainer Skill

This skill guides the agent whenever explaining, reviewing, or walking through codebase logic with the user.

## Core Principle: LeetCode as the Baseline Mental Model
The user is primarily familiar with standard LeetCode Python idioms:
- Basic data structures: `list`, `dict`, `set`, `tuple`, `deque`.
- Basic operations: `for`/`while` loops, `len()`, `append()`, `pop()`, `min()`, `max()`, `range()`, slicing `nums[i:j]`, list comprehensions.
- Standard class structures: `class Solution` with helper methods calling `self.helper(...)`.

## Trigger Condition
Whenever any code snippet contains syntax, operations, or idioms that diverge from standard LeetCode problems, **proactively highlight and explain them**:

1. **PyTorch Tensor Primitives**:
   - `.item()` (Scalar extraction vs dict `.items()`)
   - `.detach()` (Autograd graph detachment vs `copy` / `list[:]`)
   - Tensor-level operations: `feat.abs()`, `feat.float()`, `.amax(dim=...)`, `torch.quantile()`
   - Broadcasting and multi-dimensional reductions: `dim=[0, 1]`, `torch.maximum()`

2. **Bitwise Arithmetic**:
   - `1 << (bits - 1)` (Bitwise left shift used for power-of-two calculations like $2^{b-1}$)

3. **System & Framework Constructs**:
   - PyTorch Forward Hooks (`register_forward_hook`, `hook_fn(module, input, output)`)
   - Context managers: `with torch.no_grad():`
   - Memory management: `.cpu()`, `torch.cuda.empty_cache()`
   - Generators & Iterators: `iter()`, `next()`, `StopIteration`

## Explanation Style
When encountering these non-LeetCode lines:
1. Explicitly point out the line: "Notice this syntax: `<code_span>`".
2. Contrast with LeetCode: "In LeetCode you would normally see `<leetcode_way>`, but in PyTorch / ML engineering `<syntax>` does `<exact_purpose>`".
3. Provide a clear, minimal mental model.
