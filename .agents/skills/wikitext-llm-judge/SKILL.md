---
name: wikitext-llm-judge
description: >-
  Performs blind LLM-as-a-Judge evaluation on open-ended inference outputs (such as WikiText continuations)
  saved in `results/raw/*.jsonl`. Use whenever the user asks to grade, score, or judge inference results
  (e.g. "評分推論", "幫我評分推論資料", "LLM-as-a-Judge"). Recommended judge model: Hydrogen Medium.
---

# WikiText & Inference Output LLM-as-a-Judge Skill

This skill defines the standardized, bias-minimized **LLM-as-a-Judge** workflow for evaluating open-ended text continuation outputs (e.g., `results/raw/*__wikitext.jsonl`) against their original prefix and ground-truth continuation.

## Recommended Judge Configuration
- **Model**: **Hydrogen Medium** (optimal balance of semantic judgment accuracy, context capacity, and throughput).

---

## Workflow

### 1. Locate & Prepare Inference Data
1. Check `results/raw/` for target `.jsonl` files (e.g., `*__wikitext.jsonl`).
2. Run the project's downstream analyzer to compute automatic reference/degeneration metrics (`rouge_l_f1`, `distinct_2`, `repetition_rate`) and export the side-by-side sheet:
   ```bash
   python scripts/analyze_inference_data.py --judge_task wikitext --judge_limit 30
   ```
3. **Blind Judging (Mandatory for Rigor)**:
   Before scoring, anonymize `(model, quant_method)` labels per sample into randomized candidate IDs (`Candidate A`, `Candidate B`, `Candidate C`, ...) using a temporary mapping script in scratch or memory so quantization precision names (`none`, `w8a16`, `fake_w16a8`, `fake_w16a4`) do not bias the scores.

### 2. Scoring Rubric
Evaluate each candidate continuation against the **Prefix** (`raw_prompt`) and **Ground-Truth Continuation** (`ground_truth`):

1. **Fluency (1–5)**:
   - `5`: Natural, grammatical Wikipedia-style prose.
   - `3`: Understandable with minor awkwardness or abrupt phrasing.
   - `1`: Severe syntactic breakdown, gibberish, or broken tokens.
2. **Coherence (1–5)**:
   - `5`: Seamlessly continues the exact topic, entities, and tone of the prefix.
   - `3`: Loosely related to the topic but drifts or introduces inconsistencies.
   - `1`: Completely off-topic or nonsensical.
3. **No-Degeneration (`Pass` / `Fail`)**:
   - `Pass`: Normal prose termination without loops or garbage.
   - `Fail`: Stuck in n-gram repetition loops, empty/ultra-short (`< 5` words), or excessive non-ASCII garbage.

### 3. Aggregate, Unblind & Persist Results
1. After grading all sampled items, unblind `Candidate A/B/C/...` back to `(model, quant_method)`.
2. Compute per-configuration averages:
   - Mean **Fluency** (1–5)
   - Mean **Coherence** (1–5)
   - **No-Degeneration Pass Rate** (%)
3. Save the full per-sample + summary report to:
   - `results/wikitext_judge_scores.md` (summary table + representative examples)
   - `results/wikitext_judge_scores.csv` (machine-readable scores)

### 4. Present Findings
Report the summary table, highlight divergence between quantization configurations (e.g., `BF16` vs `W8A16` vs `W16A8` vs `W16A4`), and ask whether the user would like to sync the results into `FINAL_REPORT.md` and `FINAL_REPORT_zh.md`.
