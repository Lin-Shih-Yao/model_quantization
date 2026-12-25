---
name: l3-challenge-logger
description: >-
  Evaluates engineering challenges, debugging iterations, and test failures encountered
  during execution or git history against a Big-Tech L3 Software/ML Engineer interview bar.
  Logs qualifying root-cause war stories into DEV_JOURNEY.md with STAR framing, exact
  file:line / commit evidence, and a 30-second interview pitch.
---

# L3 Engineering Challenge Logger Skill

Captures high-signal, interview-ready engineering war stories whenever running code, benchmarks, or tests hits a non-trivial failure and requires root-cause debugging and iteration.

---

## Trigger Conditions

Invoke this skill automatically or on user request when:
1. Running code, benchmarks, or tests encounters a real runtime failure, OOM, numerical anomaly (NaN/Inf/PPL spike), or unexpected evaluation behavior that required root-cause investigation and a code fix.
2. The user asks to audit recent commits / revisions and log interview-worthy challenges.

---

## L3 Engineering Bar Rubric (Record vs. Skip)

Evaluate every debugging incident strictly through the lens of a **Big-Tech L3 (Junior-to-Mid SWE / MLE) Technical Interview**:

### ✅ RECORD (Meets L3+ Bar)
Log the incident in `DEV_JOURNEY.md` if it involves **at least one** of the following:
1. **Systems / Hardware Constraints**: GPU VRAM OOM profiling, caching allocator fragmentation, oversized logits (`vocab × seq_len`), `fp16` overflow vs `bf16` fallback, CPU/GPU device synchronization, zero-copy `meta` device unwrapping.
2. **Framework / Library Internals**: Hitting undocumented or hard framework limits (e.g., PyTorch `torch.quantile` $2^{24}$ element wall), custom `StoppingCriteria`, Forward Hook lifecycle / memory leaks.
3. **Model Architecture & Numerical Pathology**: Attention sink / `<bos>` dependency (e.g., Gemma 4 PLE), outlier channel spikes (PAR), clipping vs unclipped ablation reversals, Base vs Instruct distribution divergence.
4. **Algorithmic / Engineering Trade-offs**: Designing an exact or bounded-error replacement (e.g., `topk`/`kthvalue`, chunked Cross-Entropy, `logits_to_keep`, token streaming packing) verified by quantitative before/after metrics.

### ❌ SKIP (Below L3 Bar — Do NOT Log)
Do **not** pollute `DEV_JOURNEY.md` with:
- Simple typos, missing imports, wrong CLI argument names, or trivial syntax errors.
- Routine refactoring, formatting, docstring edits, or adding boilerplate files with no debugging hurdle.
- One-off environment issues (e.g., forgot to activate `.venv` or typo in local file path).

---

## Required Log Entry Format (in `DEV_JOURNEY.md`)

When an incident qualifies, append a numbered entry to `DEV_JOURNEY.md` following this structure:

```markdown
### <N>. <Concise Technical Title>
* **L3 難度判定**：`<系統瓶頸 / 框架底層限制 / 模型架構病理 / 數值與演算法權衡>`
* **遭遇症狀 (Situation / Task)**：具體錯誤訊息、異常數字（如 PPL 飆升、OOM GiB 數）與觸發條件。
* **根因分析 (Root Cause)**：底層數學、硬體或框架機制為何導致此現象。
* **解法與工程取捨 (Action)**：具體修改策略、為何選此方案而非替代方案。
* **驗證結果 (Result)**：修復前後的量化數據或測試驗證結果。
* **對應 Commit 與檔案**：Commit hash + `[file](file:///absolute/path#Lx-Ly)`。
* **🎤 面試 30 秒口述重點**：一段可直接用於面試回答的精煉總結（第一人稱）。
```

---

## Workflow

1. **Check Single-Writer Lock**: Follow `.agents/skills/single-writer-lock/SKILL.md` before editing `DEV_JOURNEY.md`.
2. **Verify Facts**: Always confirm exact commit hashes, metrics, and `file:line` references directly from git / source files before writing.
3. **Deduplicate**: Read `DEV_JOURNEY.md` first to ensure the challenge is not already logged.
4. **Append & Summarize**: Write the structured entry to `DEV_JOURNEY.md`, release `.agents/.writer.lock`, and report the L3 classification verdict (`RECORD` vs `SKIP`) concisely to the user.
