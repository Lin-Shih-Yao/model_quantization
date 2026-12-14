# LLM Post-Training Quantization & Activation Outlier Benchmark

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.4+](https://img.shields.io/badge/pytorch-2.4+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Device: CUDA / Apple Silicon MPS](https://img.shields.io/badge/Hardware-CUDA%20%7C%20MPS-green.svg)]()

> **Note**: For the traditional Chinese version of this documentation, please see [README_zh.md](README_zh.md).  
> For the comprehensive technical findings and empirical analysis, refer to [FINAL_REPORT.md](FINAL_REPORT.md).

An end-to-end empirical research and evaluation framework for **Large Language Model (LLM) Post-Training Quantization (PTQ)**, systematic cross-domain calibration analysis, and **activation outlier diagnostics** across edge-deployable LLMs.

---

## 🎯 Key Objectives

1. **Precision & Architecture Sensitivity Matrix:**  
   Empirically assess quantization resilience across heterogeneous edge architectures (Llama 3.2, Qwen 3.5, Gemma 2) under multiple bit-width configurations (W8A16, W16A8, W16A4).
2. **Cross-Domain Calibration Generalization:**  
   Evaluate how diverse calibration distributions (**WikiText-2**, **C4**, **GSM8K**, **HumanEval**) impact cross-domain linguistic perplexity.
3. **Activation Outlier Localization:**  
   Trace and quantify activation channel spikes and peak-to-average ratios (PAR) across transformer layers to identify breakdown thresholds under extreme low bits (A4).

---

## 🔬 Target Edge Models

We evaluate representative edge-deployable causal language models:

| Model Family | Model ID | Parameters | Architecture Highlights |
| :--- | :--- | :---: | :--- |
| **Llama** (Meta) | `meta-llama/Llama-3.2-1B-Instruct`<br>`meta-llama/Llama-3.2-3B-Instruct` | 1.24B / 3.21B | 128k context, standard RMSNorm, Grouped Query Attention (GQA), academic gold baseline |
| **Qwen** (Alibaba) | `Qwen/Qwen3.5-2B`<br>`Qwen/Qwen3.5-4B` | 2.21B / 4.54B | SwiGLU activation, RoPE embeddings, GQA |
| **Gemma** (Google) | `google/gemma-2-2b-it` | 2.61B | GeGLU activation, Logit soft-capping, sliding-window attention |

---

## ⚡ 5-Stage Decoupled Quantization Architecture

The repository enforces a clean, modular pipeline separating calibration extraction, simulated fake quantization, evaluation, and hardware telemetry:

```mermaid
graph TD
    M1["Module 1: src/data/loader.py<br>Token Streaming Packing Buffer<br>WikiText-2, C4, GSM8K, HumanEval"] -->|"Uniform Tensor: N x 2048"| M2["Module 2: src/quantization/calibration.py<br>Unified LayerObserver<br>Captures extrema, 99.99% quantiles & channel scales"]
    M2 -->|"Calibration Profiles: .json / .pt"| M3["Module 3: src/quantization/fake_quant.py<br>Dynamic Pre-Forward Hook Injector<br>Symmetric W16A8 / W16A4 emulation"]
    M3 -->|"Hooked Causal Model"| M4["Module 4: src/eval/ppl.py<br>Standard 2048-Window Sliding PPL<br>Crash-resilient CSV logging"]
    M5["Module 5: scripts/run_pipeline.py<br>Matrix Orchestrator & Controller"] -.->|"VRAM survival cleanup & dispatch"| M1
    M5 -.->|"VRAM survival cleanup & dispatch"| M2
    M5 -.->|"VRAM survival cleanup & dispatch"| M3
    M5 -.->|"VRAM survival cleanup & dispatch"| M4
```

### Architectural Highlights:
* **Token Streaming Packing Buffer:** Seamlessly concatenates short-text entries (e.g., HumanEval, GSM8K) into continuous 2048-token chunks without artificial pad tokens.
* **Symmetric Clipping Operator:** Aligns dynamic fake quantization with physical `W8A8Linear` kernels using $99.99\%$ quantile thresholds.
* **Strict VRAM Survival Policy:** Executes explicit garbage collection and cache eviction (`del model`, `torch.cuda.empty_cache()`, `gc.collect()`) after every evaluation step, preventing memory leaks during long runs.

---

## 📊 Empirical Baseline & PTQ Results

Evaluated on the full official **WikiText-2 Test Set** (Context length: 2048, Stride: 512, Target Mask: -100):

| Model | Parameters | Precision | Measured PPL | Degradation ($\Delta$ PPL) | VRAM Footprint | Throughput (tokens/s, t/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen 3.5 4B** | 4.54 B | BF16 Baseline | **`8.2480`** | — | ~8.5 GB | 58.8 t/s |
| **Llama 3.2 3B** | 3.21 B | BF16 Baseline | **`9.5177`** | — | ~6.5 GB | 78.3 t/s |
| **Qwen 3.5 2B** | 2.21 B | BF16 Baseline | **`10.6631`** | — | ~4.3 GB | 126.0 t/s |
| **Llama 3.2 1B** | 1.24 B | BF16 Baseline | **`11.4027`** | — | ~2.5 GB | 179.6 t/s |
| 🏆 **Llama 3.2 1B** | 1.24 B | **W8A16 PTQ** | **`11.4300`** | **`+0.0273` (`+0.24%`)** | **~1.3 GB (-50%)** | **150.3 t/s** |
| **Gemma 2 2B** | 2.61 B | BF16 Baseline | **`11.8346`** | — | ~4.5 GB | 188.9 t/s |
| **Gemma 4 E2B** | ~4.7 B* | BF16 Baseline (`none`) | **`164.0714`** | — | ~9.4 GB | 93.95 t/s |
| **Gemma 4 E2B** | ~4.7 B* | **W8A16 PTQ** | **`170.9565`** | **`+6.8851` (`+4.20%`)** | **~4.7 GB (-50%)** | **92.57 t/s** |
| **Gemma 4 E2B** | ~4.7 B* | **W8A8 (Unclipped)** | **`266.8746`** | **`+102.8032` (`+62.66%`)** | **~4.7 GB (`--no_weight_cache`)** | **92.05 t/s** |

> 💡 **W8A16 Milestone:** Replacing 112 projection matrices with INT8 linear layers produces textbook-grade compression: **0.24% perplexity delta with 50% memory savings** on Llama 3.2 1B (and `+4.20%` on Gemma 4 E2B, whereas unclipped W8A8 increases PPL by `+62.66%` on Gemma 4 E2B; *Gemma 4 E2B includes Per-Layer Embeddings / PLE).

### Downstream Task Evaluation & Failure Mode Analysis (73 Completed Runs Across 5 Models)

#### Evaluation & Scoring Methodology
Each dataset uses deterministic greedy decoding (`do_sample=False`) and a dedicated, reproducible scoring & failure-taxonomy module:

| Task | Sample Scope | Generation Cap | Primary Metric | Scoring & Failure Taxonomy Method |
| :--- | :---: | :---: | :---: | :--- |
| **WikiText-2 PPL** (`src/eval/ppl.py`) | Full Test Set (~300k tokens) | — | Perplexity (`PPL`) | Official strided sliding-window (`max_length=2048`, `stride=512`, `-100` context masking) |
| **GSM8K** (`src/eval/tasks/gsm8k.py`) | 200 test samples (`seed=42`) | 512 tokens | `flexible_extract` (`strict_match`) | Regex extraction of final answer; partitions outputs into `correct`, `wrong_answer`, `format_lost`, `no_number` |
| **HumanEval** (`src/eval/tasks/humaneval.py`) | All 164 problems | 512 tokens | `Pass@1` | AST pre-check + isolated `subprocess.run` unit-test sandbox (`5.0s` timeout); partitions into `pass`, `assertion_error`, `runtime_error`, `syntax_error`, `timeout` |
| **WikiText-2 Continuation** (`src/eval/tasks/wikitext.py`) | 100 test passages (`seed=42`) | 80 tokens | `ROUGE-L F1` / `Coherent` | 64-word prefix → 64-word reference; computes `ROUGE-L`, `Distinct-2`, `RepRate`, and mutually exclusive buckets (`coherent_heuristic`, `repetitive`, `empty_or_short`, `garbage`), plus optional blind LLM-as-a-Judge |

Evaluated on **GSM8K** (200 sampled test problems, `flexible_extract`), **HumanEval** (all 164 test problems, `pass@1`), and **WikiText-2 Continuation** (100 sampled passages, `max_new_tokens=80`, `ROUGE-L F1` / `Coherent Rate`):

| Model | Precision | GSM8K Accuracy | HumanEval Pass@1 | WikiText ROUGE-L (Coherent) | Dominant Failure Pathology / Observation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Llama 3.2 1B** | BF16 (`none`) | 33.50% | 24.39% | 12.21% (`90%`) | Healthy baseline (`format_lost`: 62.5%) |
| 🏆 **Llama 3.2 1B** | **W8A16** | **38.50%** | **23.78%** | **12.85% (`89%`)** | **Near-lossless reasoning & fluency preservation** |
| **Llama 3.2 1B** | **W8A8 (Unclipped)** | 2.50% | 0.00% | 4.51% (`53%`) | `format_lost`: 73.5% (GSM8K); `syntax_error`: 93.9% (HumanEval); loop stop active |
| **Llama 3.2 1B** | W16A8 (Fake) | 0.00% | 0.00% | 1.06% (`2%`) | Severe repetition loops (`RepRate`: 0.9198 GSM8K, 0.8274 WikiText) |
| **Llama 3.2 1B** | W16A4 (Fake) | 1.50% | 0.00% | 0.10% (`26%`) | Syntactic collapse (`syntax_error`: 78.66% HumanEval; `format_lost`: 71.0%) |
| **Llama 3.2 3B** | BF16 (`none`) | 77.50% | 48.17% | 17.05% (`100%`) | Healthy baseline (`strict_match`: 61.50%) |
| 🏆 **Llama 3.2 3B** | **W8A16** | **81.00%** | **50.61%** | **16.74% (`100%`)** | **Reasoning, coding & prose fully preserved** |
| **Llama 3.2 3B** | **W8A8 (Unclipped)** | **26.00%** | **17.68%** | **15.88% (`98%`)** | **Rescued from 0% collapse** (`no_number`: 0%; `format_lost`: 73.0%; coherent prose) |
| **Llama 3.2 3B** | W16A8 (Fake) | 0.00% | 0.00% | 5.08% (`12%`) | 100% 512-cap hit; `no_number`: 92.0% (GSM8K), `syntax_error`: 91.46% |
| **Llama 3.2 3B** | W16A4 (Fake) | 0.00% | 0.00% | 1.45% (`71%`) | 100% 512-cap hit; `format_lost`: 90.5% (GSM8K), `syntax_error`: 98.78% |
| **Qwen 3.5 2B** | BF16 (`none`) | 63.50% | 43.29% | 14.63% (`99%`) | Healthy baseline (`strict_match`: 63.00%) |
| 🏆 **Qwen 3.5 2B** | **W8A16** | **66.50%** | **40.85%** | **14.58% (`99%`)** | **Task performance preserved** |
| **Qwen 3.5 2B** | **W8A8 (Unclipped)** | **49.50%** | **25.61%** | **15.07% (`99%`)** | **Functional W8+A8** (`strict_match`: 42.5%; step-size dilation vs clipped `W16A8`) |
| **Qwen 3.5 2B** | W16A8 (Fake) | **64.50%** | **25.61%** | **14.87% (`96%`)** | **Resists A8 collapse** on math & prose; partial drop on coding |
| **Qwen 3.5 2B** | W16A4 (Fake) | 0.50% | 0.00% | 4.27% (`53%`) | Total collapse (`syntax_error`: 100.0% HumanEval; 45% non-ASCII garbage WikiText) |
| **Gemma 2 2B** | BF16 (`none`) | 60.00% | 43.29% | 13.65% (`100%`) | Healthy baseline |
| 🏆 **Gemma 2 2B** | **W8A16** | **61.00%** | **42.07%** | **13.92% (`100%`)** | **Near-lossless reasoning, coding & prose** |
| **Gemma 2 2B** | **W8A8 (Unclipped)** | **44.50%** | **26.83%** | **14.02% (`98%`)** | **Functional W8+A8** (0.0% `syntax_error` on HumanEval; coherent prose) |
| **Gemma 2 2B** | W16A8 (Fake) | **58.00%** | **37.80%** | — | **Resists A8 collapse** (`-2.0%` GSM8K, `-5.49%` HumanEval) |
| **Gemma 2 2B** | W16A4 (Fake) | 0.00% | 0.00% | — | Total collapse (`format_lost`: 94.5% GSM8K, `syntax_error`: 98.78% HumanEval) |
| **Qwen 3.5 4B** | BF16 (`none`) | 10.50%* | 50.61% | 9.70% (`100%`) | *100% hit 512-cap (GSM8K); strong coding (`50.61%`) & coherent prose |
| **Qwen 3.5 4B** | **W8A16** | **12.50%*** | **52.44%** | **9.70% (`100%`)** | **Lossless vs BF16** (*100% hit 512-cap GSM8K; +1.83% HumanEval) |
| **Qwen 3.5 4B** | **W8A8 (Unclipped)** | 9.00%* | **14.63%** | **12.44% (`100%`)** | *96.5% hit 512-cap (GSM8K); `syntax_error`: 76.22% (HumanEval); coherent prose |
| **Qwen 3.5 4B** | W16A8 (Fake) | 14.00%* | **39.63%** | **10.36% (`99%`)** | *99% hit 512-token cap on GSM8K; `syntax_error`: 51.22% (HumanEval); coherent prose |
| **Qwen 3.5 4B** | W16A4 (Fake) | 1.50% | 0.00% | 4.77% (`97%`) | Collapse (`format_lost`: 96.0% GSM8K, `syntax_error`: 99.39% HumanEval, ROUGE-L halved) |

* **W8A16 Robustness:** Weight-only INT8 preserves arithmetic reasoning, Python coding, and open-ended continuation across all tested architectures.
* **Cross-Architecture Divergence at `W16A8`:** While **Llama 3.2 1B / 3B** collapse to `0.00%` at `W16A8` due to repetition loops (`RepRate` up to `0.9198`), **Qwen 3.5 2B** (`64.50%` GSM8K) and **Gemma 2 2B** (`58.00%` GSM8K, `37.80%` HumanEval) remain largely functional.
* **Universal Collapse at `W16A4`:** Every model collapses to `0.00%–1.50%` under 4-bit activations (`syntax_error` 78.66%–100.0% on HumanEval; 45% non-ASCII garbage on Qwen 3.5 2B WikiText).
* **Ablation on `Llama 3.2 3B` (`W16A8` GSM8K, Clipping vs. Symmetry):** Removing 99.99% quantile clipping recovers GSM8K from `0.00%` (`sym_clipped`, 100% 512-cap `no_number`) to **`30.00%`** (`sym_unclipped`) and **`37.00%`** (`asym_unclipped`, `strict_correct: 11.50%`), proving that aggressive outlier clipping—rather than bit-width alone—triggers the A8 repetition collapse, while asymmetric zero-point outperforms symmetric by `+7.00%` (though still below BF16 `77.50%` / `W8A16` `81.00%`). All `W16A4` variants remain at `0.00%`.
* **Deployment-Realistic `W8A8 (Unclipped)` Main Line (15/15 Runs):** Switching `W8A8` to unclipped + `weight_dequant_cache` speeds up decoding by `1.8×–3.0×` vs. `W8A16` and rescues `Llama 3.2 3B` from `0.00%` to `26.00%` GSM8K / `17.68%` HumanEval / `15.88%` (`98%` coherent) WikiText. Conversely, on clipping-tolerant models (`Qwen 3.5 2B`, `Gemma 2 2B`), unclipped `W8A8` drops `~13.5%–15.0%` on GSM8K vs. clipped `W16A8` because unclipped outliers widen the 8-bit step size alongside W8 rounding—demonstrating the exact trade-off SmoothQuant is designed to resolve.

![Downstream Accuracy Degradation](results/figures/downstream_accuracy_degradation.png)
![Downstream Failure Modes](results/figures/downstream_failure_modes.png)

---

## 🔬 Experimental Findings & Troubleshooting Notes

Controlled-variable experiments on Kaggle Tesla T4 (`14.56 GiB`) resolved the root causes behind earlier Gemma 4 WikiText-2 PPL anomalies and established the clean evaluation protocol:

1. **Base Model vs. Instruction-Tuned Alignment Tax (`7.8397` vs. `252.50`):**
   * `google/gemma-4-E2B-it` (instruction-tuned) exhibits severe **Alignment Tax** on unformatted WikiText-2 text (`max_length=1024, stride=512, max_steps=5`: **`252.50`** PPL; wrapping a single sentence in its Chat Template drops PPL to `54.36`), even while achieving `76.50%` on GSM8K and `71.95%` on HumanEval.
   * Switching PPL evaluation to the standard pretrained Base checkpoint **`google/gemma-4-E2B`** (matching GPTQ / AWQ / SmoothQuant conventions) immediately restores a textbook baseline of **`7.8397`** (`258.98 tokens/s`, `max_length=1024, stride=512, max_steps=5`).
2. **Position-0 `<bos>` Anchor Sensitivity in Gemma 4 PLE (`251.77` vs. `13,967.86`):**
   * Gemma 4's Per-Layer Input Embeddings (PLE) strictly require `<bos>` at position 0. Removing `<bos>` on subsequent sliding windows spikes PPL from `251.77` to **`13,967.86`** (and **`114,786`** on a single sentence without `<bos>`). `src/eval/ppl.py` therefore preserves `<bos>` (masked with `-100`) at the start of every sliding window.
3. **FP16 Overflow Auto-Upgrade to BF16 (`252.50` vs. `251.77`):**
   * Gemma 4's `final_logit_softcapping` and `per_layer_inputs` overflow in `float16` (`65,504` ceiling). `src/models/loader.py` automatically upgrades `float16` requests to `bfloat16` for Gemma 4 checkpoints, matching `float32` accuracy (`252.50` in `bfloat16` vs. `251.77` in `float32`) without precision loss, while chunked cross-entropy (`_compute_chunked_nll`) + `--no_weight_cache` keeps peak VRAM within 16 GB GPUs.

---

## 🔍 Activation Outlier Profiling

Through forward-hook activation profiling, we mapped internal activation spikes and peak-to-average ratios (PAR):
* **Qwen 3.5 2B (Layer 23):** Isolated channels surge to **`40.50`** (18.2× the layer mean).
* **Gemma 2 2B (Layer 34):** Peak activations reach **`58.00`** with a **`123.4×` Peak-to-Average Ratio**.

These empirical findings illustrate why standard uniform quantization suffers catastrophic collapse under 4-bit activations (A4) due to step-size dilation, providing key diagnostic telemetry on low-bit failure modes.

---

## 🚀 Quickstart

### 1. Environment Setup
```bash
# Clone repository
git clone https://github.com/Lin-Shih-Yao/model_quantization.git
cd model_quantization

# Create virtual environment & install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download Model Weights
```bash
# Download single model (supports --token for gated models)
python scripts/download_model.py --model_id meta-llama/Llama-3.2-1B-Instruct

# Download all benchmark models
python scripts/download_model.py --all
```

### 3. Run Automated 5-Stage Quantization Pipeline
```bash
# Rapid dry run verification (~30 seconds)
python scripts/run_pipeline.py

# Full matrix evaluation (4 datasets x 3 N_samples x 2 bit-widths)
python scripts/run_pipeline.py --full

# Parallel execution across dual nodes
python scripts/run_pipeline.py --full --node Node_A --datasets wikitext2 c4
python scripts/run_pipeline.py --full --node Node_B --datasets gsm8k humaneval
```

### 4. Run WikiText-2 PPL & Offline Activation Calibration
```bash
# Standard Base-model WikiText-2 PPL (default: google/gemma-4-E2B, max_length=1024, stride=512)
python -m src.eval.ppl --model_id google/gemma-4-E2B --max_length 1024 --stride 512 --dtype bfloat16

# Offline activation calibration
python scripts/run_calibration.py --model_id Qwen/Qwen3.5-2B --dataset wikitext2 --n_samples 128 --seq_len 2048
```

### 5. Run Unit Tests
```bash
python tests/test_calibration.py
python tests/test_fake_quant.py
python tests/test_w8a16.py
python tests/test_w8a8.py
```

### 6. Re-score & Analyze Downstream Results (CPU-Only)
```bash
# Re-score saved results/raw/*.jsonl predictions to results/summary_rescored.csv
python -m src.eval.downstream --score_only

# Generate failure-mode breakdown CSV (results/downstream_analysis.csv) and plots (results/figures/)
python scripts/analyze_inference_data.py
```

---

## 📁 Repository Structure

```
model_quantization/
├── FINAL_REPORT.md            # Comprehensive project technical report
├── README.md                  # Main English project documentation
├── README_zh.md               # Traditional Chinese documentation
├── requirements.txt           # Core project dependencies
├── configs/
│   └── pipeline_config.py     # Matrix evaluation configuration
├── src/
│   ├── data/
│   │   └── loader.py          # Module 1: Multi-domain streaming data loader
│   ├── quantization/
│   │   ├── calibration.py     # Module 2: Unified activation observer & scale calculator
│   │   ├── observer.py        # LayerObserver tracking extrema, clipping & channel peaks
│   │   ├── fake_quant.py      # Module 3: Dynamic Pre-Forward Hook fake quantizer
│   │   ├── w8a16.py           # Physical INT8 weight-only linear layer
│   │   └── w8a8.py            # Physical INT8 weight & activation layer
│   ├── eval/
│   │   ├── ppl.py             # Module 4: Standard sliding-window perplexity evaluator
│   │   ├── downstream.py      # Downstream task evaluation & --score_only re-scoring engine
│   │   ├── profile_matrix.py  # Activation outlier and spike diagnostics
│   │   └── tasks/
│   │       ├── gsm8k.py       # GSM8K scoring & math failure-mode taxonomy
│   │       ├── humaneval.py   # HumanEval sandboxed execution & error taxonomy
│   │       └── wikitext.py    # WikiText-2 open-ended continuation & degeneration metrics
│   └── models/
│       ├── loader.py          # Device-adaptive causal model and tokenizer loader
│       └── inference.py       # Pure-text inference engine
├── scripts/
│   ├── run_pipeline.py        # Module 5: Automated matrix orchestration controller
│   ├── run_calibration.py    # Standalone calibration CLI
│   ├── analyze_inference_data.py  # Cross-model inference data analyzer & figure generator
│   └── download_model.py      # Unified model weight downloader
└── tests/                     # Unit test suites (Calibration, Fake Quant, W8A16, W8A8)
```

---

## 🗺️ Future Work (Not Yet Implemented)

> ⚠️ **Scope Note**: The items below are planned research directions motivated by our activation outlier diagnostics and are **not yet implemented** in this repository.

* [ ] **Walsh-Hadamard Transform (WHT):** Training-free block-diagonal Hadamard transforms to distribute channel peak energy across hidden dimensions.
* [ ] **Learnable Cayley Rotations (SpinQuant Architecture):** Optimizing orthogonal matrices over the Stiefel manifold to minimize per-layer reconstruction error.
* [ ] **Sub-4-Bit Activation Benchmarking:** Comparing unrotated vs. rotated representations under extreme precision targets (W4A4, W3A3).

---

## 📜 References

1. **SmoothQuant:** Accurate and Efficient Post-Training Quantization for Large Language Models (*Xiao et al., 2023*)
2. **QuaRot:** Outlier-Free 4-Bit LLM Inference via Orthogonal Rotations (*Ashkboos et al., 2024*)
3. **SpinQuant:** LLM Quantization with Learned Rotations (*Liu et al., 2024*)
4. **Hugging Face Transformers:** Perplexity of Fixed-Length Models Benchmark Standards.

---

## 📄 License
This project is licensed under the [MIT License](LICENSE).

