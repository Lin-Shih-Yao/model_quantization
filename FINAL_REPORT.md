# Post-Training Quantization (PTQ) & Activation Outlier Topology Profiling for Edge LLMs
## Cross-Domain Empirical Engineering Whitepaper

**Classification:** Production Evaluation & Diagnostic Benchmark  
**System Scope:** Edge AI Systems, Model Profiling & Quantization Diagnostics  
**Repository:** [github.com/Lin-Shih-Yao/model_quantization](https://github.com/Lin-Shih-Yao/model_quantization)  
**Publication Date:** November 2026  
**Taxonomy:** Post-Training Quantization (PTQ), Memory-Bandwidth Bound, Model Profiling, Activation Outliers, Peak-to-Average Ratio (PAR), Failure Mode Analysis, Outlier Topology Mapping

---

## 🧭 Executive Dashboard (Project Scorecard)

| Core Dimension | Empirical Metric & Delivery Status | Diagnostic Insight (Key Takeaway) |
| :--- | :--- | :--- |
| **Mission Objective** | **Edge LLM (1B–4B) Inference Benchmarking, Cross-Domain Sensitivity & Numerical Pathology Profiling** | Objectively profile black-box model behaviors; locate memory-bound bottlenecks and low-bit numerical collapse |
| **Key Milestone** | **Llama-3.2-1B W8A16 Degradation: +0.24% (PPL +0.0273)** | Physical substitution of 112 Linear layers; halves memory bus traffic (**-49.2%**); sustains 150.3 t/s throughput |
| **Golden Baselines** | **Full Strided Sliding-Window PPL Replicated across 5 Models** | Qwen 3.5 4B (8.25), Llama 3.2 3B (9.52), Qwen 3.5 2B (10.66), Llama 3.2 1B (11.40), Gemma 2 2B (11.83) |
| **Critical Discovery** | **Deep Activation Peak-to-Average Ratio (PAR) up to 123.4×** | Localized Qwen 3.5 2B L23 (40.50) & Gemma 2 2B L34 (58.00) spikes; reveals step-size dilation as mathematical root cause |
| **Multi-Domain Calibration** | **48 Full Matrix Datasets Archived (4 Models × 4 Domains × 3 Scales)** | Covers WikiText-2, C4, GSM8K, HumanEval; quantified domain-shift impact on tensor dynamic range |
| **Testbed Specifications** | **Dual Hardware Benchmarking (NVIDIA T4 16GB [Google Colab] vs. Apple M3 16GB UMA)** | Characterized discrete PCIe GDDR6 (320 GB/s) vs. client-side unified memory architecture (100 GB/s UMA) |
| **Deliverable Boundary** | **Full Empirical Verification Delivered** | Provides high-resolution activation topology mapping and edge quantization guidelines |

---

## 1. Executive Background & Hardware Bottlenecks (Profiling Scope)

> **Bottom Line Up Front (BLUF)**: Under single-batch edge autoregressive decoding, inference performance is strictly **Memory-Bandwidth Bound**. Weight-Only INT8 is the most robust production baseline; conversely, aggressive 4-bit activation quantization inevitably triggers numerical pathology from deep non-linear accumulation, necessitating topological diagnostic mapping.

### 1.1. Physical Constraints of Edge Hardware Execution
During autoregressive decoding at $\text{Batch Size} = 1$, each generated token requires streaming the entire model weight footprint from DRAM into on-chip cache:
* **Severely Depressed Arithmetic Intensity**: The operational intensity ($\text{FLOPs/Byte}$) is orders of magnitude below hardware compute saturation. Inference latency is fundamentally dictated by **Memory Bandwidth**.
* **Memory Capacity Ceilings**: On 16 GB edge devices, subtracting OS overhead, KV Cache allocations, and runtime buffers leaves a narrow envelope for model parameters, heavily favoring weight footprint compression.

### 1.2. Engineering Deficiencies in Community Implementations
* **Length-Sensitivity Distortion**: When evaluating short-context code or mathematical tokens, naive padding injects sparse zeroes into Self-Attention, corrupting activation dynamic ranges.
* **Unprobed Deep Pathology**: Standard benchmarks only monitor end-to-end PPL, lacking fine-grained instrumentation to map how internal tensor representations degrade across layer depths.

---

## 2. Hardware Testbed Matrix & Specifications

> **BLUF**: To guarantee that throughput, latency, and memory footprints are defensibly reproducible in production, benchmarks were strictly partitioned across two standardized reference testbeds representing cloud edge GPUs and client-side edge SoCs.

| System Parameter | Testbed Alpha (Server-Side Edge Benchmark) | Testbed Beta (Client-Side Edge Reference) |
| :--- | :--- | :--- |
| **Processor Silicon** | **NVIDIA Tesla T4** (Turing Architecture, 70W TDP) | **Apple M3** (Apple Silicon ARM64, 4P+4E) |
| **Execution Instance** | **Google Cloud Platform / Google Colab Instance** | **MacBook Air Physical Workstation** |
| **Memory Subsystem** | 16 GB GDDR6 (Discrete PCIe 3.0 x16 Bus) | 16 GB Unified Memory (UMA, Zero-Copy Shared) |
| **Peak Bandwidth** | **320.0 GB/s** | **100.0 GB/s** |
| **Host Environment** | Linux 6.1 x86_64, CUDA 12.2, Driver 535+ | macOS Sonoma (Darwin 24.0.0) |
| **Framework Backend**| PyTorch 2.4.0 (CUDA Engine) | PyTorch 2.4.0 (Apple MPS Acceleration Engine) |
| **Primary Workload** | Full 2048-Window PPL Baselines, Physical W8A16 PTQ | Pure-Text Edge Throughput (tokens/s, t/s), Resident RAM Profiling |

---

## 3. System Architecture & Reliability Engineering

> **BLUF**: The framework utilizes a 5-stage decoupled micro-pipeline. By introducing token streaming packing and proactive memory lifecycle reclamation, the system eliminates memory leaks and data distortion across extended matrix evaluations.

```mermaid
graph TD
    M1["Module 1: Data Engine<br>Token Streaming Packing Buffer<br>WikiText-2, C4, GSM8K, HumanEval"] -->|"Zero-Padding Uniform Tensor: N x 2048"| M2["Module 2: Observer System<br>Unified LayerObserver<br>Running Extrema, 99.99% Quantile & Channel Scales"]
    M2 -->|"Structured Metadata: .json / .pt"| M3["Module 3: Operator Emulation<br>Dynamic Pre-Forward Hook Injector<br>Symmetric W8A8 / W16A4 Emulation"]
    M3 -->|"Target Hooked Causal LM"| M4["Module 4: Evaluation Harness<br>Strided Sliding-Window PPL Engine<br>Crash-Resilient CSV Persistence"]
    M5["Module 5: Matrix Controller<br>Multi-Node Orchestrator"] -.->|"Active VRAM Lifecycle Management"| M1
    M5 -.->|"Active VRAM Lifecycle Management"| M2
    M5 -.->|"Active VRAM Lifecycle Management"| M3
    M5 -.->|"Active VRAM Lifecycle Management"| M4
```

### Production Reliability Mechanisms:

1. **Token Packing without Padding Waste**:
   * *Boundary Probing*: HumanEval ($<200$ tokens) and GSM8K sequences are short. Traditional padding introduces $>90\%$ sparse non-informative tokens into Self-Attention.
   * *Architecture Defense*: Implemented a continuous token-level streaming buffer that concatenates raw token streams before slicing into uniform, zero-waste $(N, 2048)$ blocks.

2. **Active VRAM Lifecycle Management**:
   * *Bottleneck Localization*: Long-sequence forward passes induce internal fragmentation within PyTorch's `CachingAllocator`, triggering non-deterministic CUDA OOM crashes when iterating across multiple models.
   * *Architecture Defense*: Enforced deterministic teardown at every model, dataset, and precision boundary:
     ```python
     fake_quantizer.detach()
     del model, tokenizer
     if torch.cuda.is_available():
         torch.cuda.empty_cache()
     elif torch.backends.mps.is_available():
         torch.mps.empty_cache()
     gc.collect()
     ```

3. **Official Strided Sliding-Window Perplexity**:
   * *Harness Defense*: Non-overlapping token chunking starves prefix tokens of historical attention (Context Starvation), artificially inflating perplexity by 15%–30%.
   * *Resolution*: Strictly enforced official benchmark standards (Context: 2048, Stride: 512, Target Mask: `-100`), ensuring full reproducibility across industrial platforms.

---

## 4. Empirical Benchmark Results & Hardware Impact

> **BLUF**: On the NVIDIA T4 testbed, physical W8A16 module replacement on Llama-3.2-1B reduced model parameter memory by 49.2% with a negligible +0.24% PPL degradation, establishing that Weight-Only INT8 is the optimal production sweet spot under bandwidth constraints.

### 4.1. Unquantized FP16/BF16 Golden Baselines (Testbed Alpha: Tesla T4)
Evaluated on the full official **WikiText-2 Test Set** (~300,000 tokens) on Google Colab / Tesla T4:

| Evaluated Architecture | Parameters | Transformer Layers | Context Window | Measured PPL | Benchmark Steps | Measured Throughput (tokens/s, t/s) | Industry Baseline Alignment |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Qwen 3.5 4B** | 4.54 B | 36 | 2048 | **`8.2480`** | 578 steps (Full) | **58.80 t/s** (5051.8s) | Surpasses technical report expectations |
| **Llama 3.2 3B** | 3.21 B | 28 | 2048 | **`9.5177`** | 562 steps (Full) | **78.30 t/s** (3689.2s) | Sets sub-10.0 flagship baseline |
| **Qwen 3.5 2B** | 2.21 B | 24 | 2048 | **`10.6631`** | 578 steps (Full) | **126.00 t/s** (2356.1s) | Outperforms prior-gen Qwen 2.5 3B (10.72) |
| **Llama 3.2 1B** | 1.24 B | 16 | 2048 | **`11.4027`** | 562 steps (Full) | **179.60 t/s** (1608.0s) | Accurately reproduces official report (11.0–12.0) |
| **Gemma 2 2B** | 2.61 B | 26 | 2048 | **`11.8346`** | 564 steps (Full) | **188.90 t/s** (1531.2s) | Verified text-only architectural convergence |
| **Gemma 4 E2B** | ~4.7 B (PLE) | 35 | 2048 | **`164.0714`** | 568 steps (Full, T4) | **93.95 t/s** (3111.12s) | Pure-text unwrapped (`bfloat16`) + sliding-window BOS baseline |
| **Gemma 4 E2B (W8A16)** | ~4.7 B (PLE) | 35 | 2048 | **`170.9565`** | 568 steps (Full, T4) | **92.57 t/s** (3157.29s) | **`+4.20%` delta** across 205 Linear layers |
| **Gemma 4 E2B (W8A8 Unclipped)** | ~4.7 B (PLE) | 35 | 2048 | **`266.8746`** | 568 steps (Full, T4) | **92.05 t/s** (3175.18s) | **`+62.66%` delta** (`--no_weight_cache` avoids 2.00 GiB fp32 logits OOM) |

---

### 4.2. Client-Side Edge Decoding Performance (BF16 on Testbed Beta: Apple M3, 16GB UMA)
Measured under pure-text autoregressive generation on consumer-grade edge silicon:

| Model ID | Parameters | Cold-Start Weight Load | Generation Throughput (t/s) | Resident Memory (RAM) | Edge Feasibility Assessment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Llama 3.2 1B** | 1.24 B | **~ 3.0 s** | **`15.49 t/s`** | 🟢 **~ 2.5 GB** | **Ultra-lightweight; optimal for always-on edge services** |
| **Llama 3.2 3B** | 3.21 B | ~ 14.6 s | **`7.11 t/s`** | 🟢 **~ 6.5 GB** | **Balanced dialogue quality and responsive latency** |
| **Qwen 3.5 2B** | 2.21 B | ~ 22.5 s | **`7.49 t/s`** | 🟢 **~ 4.3 GB** | Robust code and mathematical symbolic reasoning |
| **Gemma 2 2B** | 2.61 B | ~ 57.7 s | **`4.28 t/s`** | 🟢 **~ 4.5 GB** | Sliding-window attention converges stably |
| **Qwen 3.5 4B** | 4.54 B | ~ 26.8 s | **`3.99 t/s`** | 🟡 **~ 8.5 GB** | High RAM pressure; strongly benefits from W8A16 |

---

### 4.3. Physical W8A16 Post-Training Quantization Impact (Llama 3.2 1B on Tesla T4)
Physical replacement of 112 projection matrices ($Q, K, V, O$ and Gate, Up, Down):

$$\Delta \text{PPL} = \text{PPL}_{\text{W8A16}} - \text{PPL}_{\text{Baseline}} = 11.4300 - 11.4027 = \mathbf{+0.0273}\ (\text{Relative Degradation } \mathbf{+0.24\%})$$

| Production Metric | Unquantized Baseline (BF16) | Physical Quantization (W8A16) | Profiling Insight |
| :--- | :---: | :---: | :--- |
| **Model Parameter Footprint** | 2.48 GB | **1.26 GB** | 🟢 **Halves weight streaming bandwidth demand (-49.2%)** |
| **Peak Runtime Memory** | ~ 2.55 GB | **~ 1.35 GB** | 🟢 Frees headroom for extended context KV Cache |
| **WikiText-2 Perplexity** | 11.4027 | **11.4300** | 🎯 **Degradation limited to +0.24% (near-lossless)** |
| **Evaluation Wall Time (562 steps)**| 1608.00 s | 1922.49 s | Register dequantization overhead remains controlled |
| **Sliding Window Throughput** | 179.60 t/s | **150.29 t/s** | Sustains high-throughput decoding pipeline |

---

### 4.4. Downstream Task Resilience & Failure Mode Taxonomy (73 Completed Runs Across 5 Models)
Evaluated across **GSM8K** (200 sampled problems, `flexible_extract`), **HumanEval** (all 164 problems, `pass@1`, `max_new_tokens=512`), and **WikiText-2 Continuation** (100 sampled passages, `max_new_tokens=80`, `ROUGE-L F1` / `Coherent Rate`):

| Model | Precision | GSM8K Acc | HumanEval Pass@1 | WikiText ROUGE-L (Coherent) | Avg Output Tokens (G / H / W) | Dominant Failure Pathology / Observation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Llama 3.2 1B** | BF16 (`none`) | 33.50% | 24.39% | 12.21% (`90%`) | 186.3 / 54.2 / 46.0 | Healthy baseline (1B `format_lost`: 62.5% GSM8K) |
| 🏆 **Llama 3.2 1B** | **W8A16** | **38.50%** | **23.78%** | **12.85% (`89%`)** | 191.0 / 53.4 / 48.9 | **Reasoning, coding & prose preserved** |
| **Llama 3.2 1B** | **W8A8 (Unclipped)** | 2.50% | 0.00% | 4.51% (`53%`) | 192.8 / 188.4 / 44.7 | `format_lost` 73.5% (GSM8K), `syntax_error` 93.9% (HumanEval); loop stop active |
| **Llama 3.2 1B** | W16A8 (Fake) | 0.00% | 0.00% | 1.06% (`2%`) | 505.6 / 503.8 / 79.1 | **Repetition collapse**: `RepRate` 0.9198 (GSM8K), 0.8274 (WikiText) |
| **Llama 3.2 1B** | W16A4 (Fake) | 1.50% | 0.00% | 0.10% (`26%`) | 509.5 / 508.9 / 78.0 | **Syntactic breakdown**: `syntax_error` 78.66% (HumanEval), `format_lost` 71.0% |
| **Llama 3.2 3B** | BF16 (`none`) | 77.50% | 48.17% | 17.05% (`100%`) | 197.4 / 66.3 / 78.2 | Healthy baseline (`strict_match`: 61.50%) |
| 🏆 **Llama 3.2 3B** | **W8A16** | **81.00%** | **50.61%** | **16.74% (`100%`)** | 198.5 / 64.3 / 78.3 | **Near-lossless task fidelity** (`strict_match`: 62.00%) |
| **Llama 3.2 3B** | **W8A8 (Unclipped)** | **26.00%** | **17.68%** | **15.88% (`98%`)** | 230.6 / 118.0 / 61.1 | **Rescued from 0% collapse** (`no_number` 0%; `format_lost` 73.0%; coherent prose) |
| **Llama 3.2 3B** | W16A8 (Fake) | 0.00% | 0.00% | 5.08% (`12%`) | 512.0 / 512.0 / 77.9 | **100% 512-cap hit**: `no_number` 92.0% (GSM8K), `syntax_error` 91.46% |
| **Llama 3.2 3B** | W16A4 (Fake) | 0.00% | 0.00% | 1.45% (`71%`) | 512.0 / 512.0 / 80.0 | **100% 512-cap hit**: `format_lost` 90.5% (GSM8K), `syntax_error` 98.78% |
| **Qwen 3.5 2B** | BF16 (`none`) | 63.50% | 43.29% | 14.63% (`99%`) | 384.6 / 126.9 / 70.3 | Healthy baseline (`strict_match`: 63.00%) |
| 🏆 **Qwen 3.5 2B** | **W8A16** | **66.50%** | **40.85%** | **14.58% (`99%`)** | 386.0 / 118.3 / 71.1 | **Full multi-task preservation** |
| **Qwen 3.5 2B** | **W8A8 (Unclipped)** | **49.50%** | **25.61%** | **15.07% (`99%`)** | 406.0 / 196.2 / 74.7 | **Functional W8+A8** (`strict_match` 42.5%; step-size dilation vs clipped `W16A8`) |
| **Qwen 3.5 2B** | W16A8 (Fake) | **64.50%** | **25.61%** | **14.87% (`96%`)** | 398.7 / 138.7 / 76.8 | **Resists A8 collapse** on GSM8K & WikiText; partial HumanEval drop |
| **Qwen 3.5 2B** | W16A4 (Fake) | 0.50% | 0.00% | 4.27% (`53%`) | 463.7 / 451.9 / 76.1 | **Total collapse**: `syntax_error` 100.0% (HumanEval), 45% non-ASCII garbage (WikiText) |
| **Gemma 2 2B** | BF16 (`none`) | 60.00% | 43.29% | 13.65% | 185.4 / 141.9 / 63.9 | Healthy baseline (100% coherent WikiText) |
| 🏆 **Gemma 2 2B** | **W8A16** | **61.00%** | **42.07%** | **13.92%** | 185.4 / 143.0 / 65.5 | **Near-lossless reasoning, coding & prose** |
| **Gemma 2 2B** | **W8A8 (Unclipped)** | **44.50%** | **26.83%** | **14.02%** | 202.0 / 131.8 / 64.3 | **Functional W8+A8** (0.0% `syntax_error` HumanEval; 98% coherent WikiText) |
| **Gemma 2 2B** | W16A8 (Fake) | **58.00%** | **37.80%** | — | 190.7 / 133.6 / — | **Resists A8 collapse** (`-2.0%` GSM8K, `-5.49%` HumanEval) |
| **Gemma 2 2B** | W16A4 (Fake) | 0.00% | 0.00% | — | 506.5 / 511.6 / — | **Total collapse**: `format_lost` 94.5% (GSM8K), `syntax_error` 98.78% (HumanEval) |
| **Qwen 3.5 4B** | BF16 (`none`) | 10.50%* | 50.61% | 9.70% | 512.0 / 486.9 / 80.0 | *100% hit 512-cap (GSM8K); strong coding (`50.61%`) & coherent prose |
| **Qwen 3.5 4B** | **W8A16** | **12.50%*** | **52.44%** | **9.70%** | 512.0 / 484.4 / 80.0 | **Lossless vs BF16** (*100% hit 512-cap GSM8K; +1.83% HumanEval) |
| **Qwen 3.5 4B** | **W8A8 (Unclipped)** | 9.00%* | **14.63%** | **12.44%** | 509.2 / 505.9 / 80.0 | *96.5% hit 512-cap (GSM8K); `syntax_error` 76.22% (HumanEval); 100% coherent prose |
| **Qwen 3.5 4B** | W16A8 (Fake) | 14.00%* | **39.63%** | **10.36%** | 511.2 / 495.1 / 80.0 | *99% hit 512-cap (GSM8K); `syntax_error` 51.22% (HumanEval); coherent prose |
| **Qwen 3.5 4B** | W16A4 (Fake) | 1.50% | 0.00% | 4.77% | 402.1 / 391.0 / 77.3 | **Collapse**: `format_lost` 96.0% (GSM8K), `syntax_error` 99.39% (HumanEval), ROUGE-L halved |

* **Cross-Task W8A16 Validation:** Consistent with the +0.24% WikiText-2 PPL delta, physical W8A16 preserves arithmetic reasoning, Python coding, and open-ended continuation across all tested architectures (note that eager PyTorch per-layer dequantization trades decoding t/s for memory savings).
* **Cross-Architecture `W16A8` Divergence:** **Llama 3.2 1B / 3B** collapse to `0.00%` at `W16A8` via repetition loops (`RepRate` up to `0.9198`), whereas **Qwen 3.5 2B** (`64.50%` GSM8K, `25.61%` HumanEval) and **Gemma 2 2B** (`58.00%` GSM8K, `37.80%` HumanEval) retain strong 8-bit activation resilience.
* **Universal `W16A4` Collapse:** All five models collapse to `0.00%–1.50%` under 4-bit activations (`syntax_error` 78.66%–100.0% on HumanEval; 45% non-ASCII garbage on Qwen 3.5 2B WikiText), corroborating the step-size dilation pathology derived in Section 5.
* **`Llama 3.2 3B` Quantization Ablation (`GSM8K`, 5/8 Runs Completed):** Comparing against BF16 (`77.50%`) and `W8A16` (`81.00%`), disabling 99.99% quantile clipping rescues `W16A8` from `0.00%` (`sym_clipped`: `avg_tok=512.0`, `no_number=99.5%`) to **`30.00%`** (`sym_unclipped`, `avg_tok=241.6`) and **`37.00%`** (`asym_unclipped`, `strict_correct=11.50%`, `avg_tok=215.1`). Aggressive outlier clipping—not A8 bit-width alone—causes the 512-token loop collapse, and asymmetric range utilization beats symmetric by `+7.00%`, though step-size dilation still leaves a `-40.5%` gap vs. BF16. Both `W16A4` unclipped variants (`sym` and `asym`) remain at `0.00%`.
* **Deployment-Realistic `W8A8 (Unclipped)` Main Line (15/15 Completed):** Using unclipped activations with `weight_dequant_cache` accelerates inference by `1.8×–3.0×` over `W8A16` and rescues `Llama 3.2 3B` from `0.00%` to `26.00%` GSM8K / `17.68%` HumanEval / `15.88%` (`98%` coherent) WikiText. Conversely, on clipping-tolerant models (`Qwen 3.5 2B`, `Gemma 2 2B`), unclipped `W8A8` trails clipped `W16A8` by `~13.5%–15.0%` on GSM8K because unclipped outliers widen the 8-bit step size alongside W8 rounding—quantifying the exact precision gap that SmoothQuant channel migration targets.

---

## 5. Cross-Domain Calibration & Deep Outlier Topology Profiling

> **BLUF**: Transformer deep layers (Depth $> 20$) develop acute activation outliers (PAR up to $123.4\times$). In 4-bit uniform quantization, extreme spikes dilate the global step size, forcing 99.8% of normal channels to collapse to zero—the mathematical root cause of low-bit PTQ failure.

### 5.1. Cross-Domain Scale Drift Profiling
Evaluating 48 calibration profiles (4 models × 4 domains × 3 sample sizes) empirically uncovered the impact of semantic distributions on dynamic range:
* **Natural Prose (WikiText-2 / C4)**: Exhibits smooth feature distributions. When increasing sample sizes from $N=16$ to $N=128$, dynamic range variance remains $<1.2\%$, establishing optimal baseline stability.
* **Source Code (HumanEval)**: Characterized by repetitive indentation and rigid syntax, suppressing dynamic range across attention projections. Transferring these narrow scales to natural language induces premature clipping saturation.
* **Math Reasoning (GSM8K)**: Step-by-step reasoning tokens induce isolated, high-magnitude spikes in MLP down-projections, requiring aggressive $99.99\%$ quantile truncation.

---

### 5.2. Layer-Wise Outlier Topology Profile
Replacing brittle ASCII drawings with a structured numerical topology matrix across model depths:

| Inspected Depth | Module Location | Peak $\|X\|$ | Layer Mean | Peak-to-Average Ratio (PAR) | Outlier Pathology & Engineering Impact |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Layer 0 – 16 (Shallow)** | Attention / MLP | $< 10.0$ | ~ 0.89 | ~ 11.2× | 🟢 **Well-conditioned**: Readily mapped by uniform quantization |
| **Qwen 3.5 2B (Layer 23)** | Down Projection | **40.50** | 2.22 | **18.2×** | 🟡 **Isolated 4-channel surge**: Induces severe cross-channel scale imbalance |
| **Gemma 2 2B (Layer 34)** | Gate / Up Projection | **58.00** | 0.47 | **123.4×** | 🔴 **Extreme catastrophic spike**: Expands uniform step size by $>10\times$ |

---

### 5.3. Mathematical Derivation of Uniform Quantization Collapse at A4

**Physical Intuition**: Symmetric uniform quantization maps a continuous floating-point interval to discrete integer bins using a single global step size $s$.

#### 1. Uniform Quantization Step Size Formulation:
$$s = \frac{\max(|X|)}{2^{b-1} - 1}$$

#### 2. Numerical Substitution using Gemma 2 2B Layer 34 at 4-Bit Precision ($b=4$, Range $[-8, 7]$):
$$s = \frac{58.00}{2^{4-1} - 1} = \frac{58.00}{7} \approx \mathbf{8.28}$$

#### 3. Representation Annihilation of Normal Channels:
Within Layer 34, **99.8% of normal activation values** lie within the range $[-2.0, 2.0]$. Substituting a typical healthy activation $x = 1.8$ into the rounding kernel:

$$X_{\text{quant}} = \text{Round}\left(\frac{1.8}{8.28}\right) = \text{Round}(0.217) = \mathbf{0}$$

> **Diagnostic Root Cause**: When step size $s$ is dilated to $8.28$ by extreme outliers, all valid activations with absolute magnitude less than $4.14$ (i.e., within the interval $[-4.14, 4.14]$, $|x| < 4.14$) are **forcibly zero-collapsed** upon rounding ($\text{Round}(x / 8.28) = 0$). The network's non-linear representation capacity at this layer is catastrophically destroyed, triggering exponential perplexity divergence.

---

## 6. Diagnostic Conclusions & Production Deployment Guidelines

1. **Production Sweet Spot (W8A16)**:  
   For 1B–4B edge models, Weight-Only INT8 is the definitive production choice. It reduces memory bandwidth consumption by 50% while restricting perplexity degradation to a negligible +0.24%.
2. **Prohibit Domain-Specific Calibration Bias**:  
   Quantization calibration must never rely solely on narrow vertical corpora (e.g., pure code or pure math). Specialized datasets induce premature clipping saturation during generalized conversation.
3. **Low-Bit Activation Quantization Pathology**:  
   Any attempt to quantize activations to 4-bit (W16A4, W4A4) using naive uniform quantization inevitably collapses due to deep-layer activation spikes (PAR up to $123.4\times$). The empirical outlier mapping delivered in this framework provides foundational diagnostic telemetry locating these exact breakdown boundaries.

---
*Generated by the Model Quantization Research Framework.*
