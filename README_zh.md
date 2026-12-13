# LLM 訓練後量化與激活離群特徵分析基準 (Model Quantization & Outlier Benchmark)

> **導讀指南**：英文官方說明文件請見 [README.md](README.md)，完整學術結案技術報告請見 [FINAL_REPORT.md](FINAL_REPORT.md)（中文版：[FINAL_REPORT_zh.md](FINAL_REPORT_zh.md)）。

這是一個專注於**大語言模型（LLM）量化分析**、**跨領域全自動化校準評估**與**神經網路激活離群尖刺診斷（Activation Outlier Diagnostics）**的研究實證框架。

---

## 🎯 專案核心目標

- **橫向基準對齊**：建立主流端側模型（Llama 3.2 1B/3B, Qwen 3.5 2B/4B, Gemma 2 2B）在標準 2048 窗口下之 BF16 官方黃金困惑度基準。
- **實體模組替換 (Physical PTQ)**：實測 W8A16（INT8 權重替換，Llama-1B 損耗僅 0.24%）與 W8A8 模組。
- **跨領域校準泛化矩陣**：以五模組解耦管線遍歷 4 大語料領域（WikiText-2, C4, GSM8K, HumanEval）共 48 組校準資料集採集。
- **激活離群尖刺診斷**：逐層量測神經網路通道極值與峰均比（PAR），精確定位導致極限低位元（A4）崩潰之深層異常通道（如 Qwen Layer 23 與 Gemma Layer 34）。

---

## 🔬 目標分析模型 (Target Models)

專案選取三種具備代表性架構的主流開源端側模型進行深度對比分析：

| 模型系列 | 目標型號 | 架構特色 | 參數量 |
| :--- | :--- | :--- | :---: |
| **Llama** (Meta) | [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)<br>[meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | 128k 超長窗口、標準 RMSNorm、GQA、學術界主流黃金基線 | 1.24 B / 3.21 B |
| **Qwen** (Alibaba) | [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)<br>[Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | SwiGLU 激活、Grouped Query Attention (GQA)、RoPE | 2.21 B / 4.54 B |
| **Gemma** (Google) | [google/gemma-2-2b-it](https://huggingface.co/google/gemma-2-2b-it) | 純文字自回歸、GeGLU 激活、Logit Soft-Capping、滑動窗口注意力 | 2.61 B |

---

## 📁 專案目錄結構

```
model_quantization/
├── README.md                  # 專案說明文件與最新實測成果
├── requirements.txt           # 核心依賴清單
├── .gitignore                 # Git 忽略配置 (自動排除 /models/ 龐大權重)
├── configs/                   # 全域實驗與排程設定
│   ├── __init__.py
│   └── pipeline_config.py     # 五模組管線實驗矩陣配置 (模型、資料集、N、位元)
├── src/
│   ├── __init__.py
│   ├── models/                # 模型載入、推論引擎與架構解耦
│   │   ├── __init__.py
│   │   ├── loader.py          # 模型與 Tokenizer 統一載入器、裝置偵測與路徑解析
│   │   └── inference.py       # 自適應 Chat Template 純文字高效推論引擎
│   ├── data/                  # 數據模組 (多領域校準資料抽取與切片)
│   │   ├── __init__.py
│   │   └── loader.py          # 模組 1: 多領域校準資料載入器 (WikiText2, C4, HumanEval, GSM8K)
│   ├── eval/                  # 評估 Pipeline (PPL 計算, 下游任務, Profiler, 成績單寫入)
│   │   ├── __init__.py
│   │   ├── ppl.py             # 模組 4: 官方標準滑動窗口 PPL 核心評估與 CSV 成績單日誌
│   │   ├── downstream.py      # 下游生成任務評估引擎與 --score_only 離線重算工具
│   │   ├── profile_matrix.py  # 激活特徵矩陣與離群尖刺診斷分析
│   │   └── tasks/             # 下游任務評分與失敗病理分類模組
│   │       ├── gsm8k.py       # GSM8K 數學推理計分與格式遺失/無數字分類
│   │       ├── humaneval.py   # HumanEval 沙盒執行與語法/斷言/執行期錯誤分類
│   │       └── wikitext.py    # WikiText-2 開放續寫退化指標與盲測前處理
│   └── quantization/          # 量化核心演算法模組庫
│       ├── __init__.py
│       ├── calibration.py     # 模組 2: 統一離線激活值校準與 Scale 運算 (支援 PT 與 JSON 匯出)
│       ├── observer.py        # 核心激活觀察器 (極值、99.99% 截斷、通道最大值、Symmetric/Asymmetric Scales)
│       ├── profiler.py        # 輕量相容層: 轉接呼叫統一校準引擎
│       ├── fake_quant.py      # 模組 3: 偽量化核心算子與 Pre-Hook 動態注入器 (對齊 W8A8 數值)
│       ├── w8a16.py           # INT8 Weight-Only 量化模組
│       ├── w8a8.py            # INT8 權重與激活量化 (SmoothQuant 支援)
│       └── utils.py           # 量化尺度 Scale & Zero-point 計算工具函式
├── notebooks/                 # 雲端 Jupyter 筆記本 (Google Colab 專用)
│   └── colab_quantization_benchmark.ipynb # 一鍵雲端評估與視覺化 Notebook
├── scripts/                   # 專案級自動化管線與 CLI 工具
│   ├── run_pipeline.py        # 模組 5: 五模組自動化矩陣量化評估主控制器 (支援 Dry Run)
│   ├── run_calibration.py    # 獨立離線校準與 Scale 導出 CLI
│   ├── analyze_inference_data.py  # 推論資料分析：下游任務跨模型失敗病理彙整與視覺化畫圖工具
│   ├── demo_inference.py      # 純文字輕量化推論測試腳本
│   └── download_model.py      # 模型權重下載工具 (支援單一、自訂清單與 --all 批次下載)
└── tests/                     # 單元測試庫 (驗證量化數值誤差與正交性)
    ├── __init__.py
    ├── test_calibration.py    # 模組 1 & 模組 2 校準極值統計單元測試
    ├── test_fake_quant.py      # 模組 3 偽量化算子與多格式相容測試
    ├── test_w8a16.py          # W8A16 量化精度與層替換測試
    └── test_w8a8.py           # W8A8 量化數值精確度測試
```

---

## ⚡ 核心架構：五模組自動化量化矩陣評估管線

專案將 PTQ（訓練後量化）與評估流程解耦為五大獨立模組，透過控制器自動輪巡 `[Models] × [Datasets] × [N_samples] × [Bits]` 矩陣：

```mermaid
graph TD
    M1["模組 1: src/data/loader.py<br>多領域校準資料抽取<br>WikiText-2, C4, HumanEval, GSM8K"] -->|"固定形狀張量: N x 2048"| M2["模組 2: calibration.py<br>統一校準採集器 LayerObserver<br>統計極值、截斷門檻並存為 PT/JSON"]
    M2 -->|"層級量化參數字典"| M3["模組 3: fake_quant.py<br>偽量化動態注入器 Pre-Hook<br>支援對稱量化: W16A8 / W16A4"]
    M3 -->|"掛載偽量化模型"| M4["模組 4: ppl.py<br>標準滑動窗口困惑度評估<br>即時寫入 CSV 成績單"]
    M5["模組 5: run_pipeline.py<br>主控制器 矩陣調度"] -.->|"調度迴圈與顯存清理"| M1
    M5 -.->|"調度迴圈與顯存清理"| M2
    M5 -.->|"調度迴圈與顯存清理"| M3
    M5 -.->|"調度迴圈與顯存清理"| M4
```

### 管線亮點特性：
1. **極速乾跑驗證 (Dry Run Mode)**：
   - 支援 `test_mode=True`，在極少步數（`max_steps=5`）與小樣本（`N=16`）下秒級驗證全管線各模組是否暢通。
2. **雙節點防撞記錄 (Dual-Node Safe Logging)**：
   - 支援 `Node_A` / `Node_B` 多機並行評估，成績單自動寫入獨立 CSV（支援 Google Drive `/content/drive/MyDrive/results_{node_name}.csv` 或本地 `./results_{node_name}.csv`），檔名與資料夾嚴防覆蓋。
3. **嚴格顯存釋放機制 (VRAM Survival Cleanup)**：
   - 每次測試完一個位元立即卸載 Pre-Hook 並執行顯存垃圾回收；切換模型時徹底刪除模型物件並清除 GPU 快取，確保連續評估不當機。

---

## 🚀 快速開始 (Quickstart)

### 1. 環境建置
本專案已全面適配 **Python 3.11+**，支援 **Apple Silicon MPS (Metal Performance Shaders)** 本地原生加速與 **NVIDIA CUDA (Google Colab)** 雲端算力：

```bash
# 建立並啟用虛擬環境
python3 -m venv .venv
source .venv/bin/activate

# 安裝核心依賴
pip install -r requirements.txt
```

### 2. 模型權重下載
支援將 Hugging Face 權重直接下載至本地 `./models/` 目錄（支援單一模型、自訂清單與全量基準下載，受保護模型支援 `--token` 參數）：

```bash
# 1. 下載單一指定模型 (若為 Gated Model 可附帶 --token)
python scripts/download_model.py --model_id meta-llama/Llama-3.2-1B-Instruct

# 2. 批次下載專案所有基準模型 (Llama 3.2, Qwen 3.5, Gemma)
python scripts/download_model.py --all

# 3. 自訂下載多個模型清單
python scripts/download_model.py --models Qwen/Qwen3.5-2B google/gemma-2-2b-it
```

### 3. 一鍵執行五模組自動化量化矩陣管線
透過主控制器 `scripts/run_pipeline.py` 一鍵自動執行校準、極值採集、偽量化與 PPL 評估：

```bash
# 1. 極速乾跑測試模式 (驗證所有模組銜接正確，耗時 < 1 分鐘)
python scripts/run_pipeline.py

# 2. 全量矩陣評估模式 (依據 CONFIG 設定遍歷所有維度)
python -c "from scripts.run_pipeline import main; main(test_mode=False)"
```

### 4. 獨立離線校準 (Activation Calibration)
若需單獨對模型進行多樣本激活值採集並導出校準 Scale：

```bash
python scripts/run_calibration.py --model_id Qwen/Qwen3.5-2B --n_samples 128 --seq_len 2048 --output_dir ./calibration_results
```

### 5. 純文字高效推論測試
專案提供專為語言模型設計的 `demo_inference.py`，支援自動偵測本地權重與**「非文字模組自動剝離（Text-Only Mode）」**，能主動釋放多模態視覺與語音編碼器，使記憶體佔用降至最低：

```bash
# 測試 Llama 3.2 1B 純文字推論
python scripts/demo_inference.py --model_id ./models/meta-llama_Llama-3.2-1B-Instruct --max_new_tokens 50

# 測試 Qwen 3.5 2B 純文字推論
python scripts/demo_inference.py --model_id ./models/Qwen_Qwen3.5-2B --max_new_tokens 50
```

### 6. 執行單元測試
驗證校準極值收集、W8A16 與 W8A8 數值誤差與層替換邏輯：

```bash
# 驗證校準資料集與極值分析模組
python tests/test_calibration.py

# 驗證 W8A16 算子與替換邏輯
python tests/test_w8a16.py

# 驗證 W8A8 算子與數值精度
python tests/test_w8a8.py
```

### 7. 雲端 GPU 極速評估 (Google Colab)
若本地記憶體有限，建議直接使用專案內的 Colab 雲端筆記本：
- **筆記本檔案**：[`notebooks/colab_quantization_benchmark.ipynb`](notebooks/colab_quantization_benchmark.ipynb)
- **核心優勢**：
  - 支援免費 T4 / A100 獨立 VRAM。
  - 支援完整 2048 官方標準窗口與全量 578 步 WikiText-2 PPL 評估。
  - 支援自動掛載 Google Drive，斷線不遺失評估成績單。

### 8. 下游任務離線重算與失敗病理視覺化（免 GPU）
將 Colab 產出的 `results/raw/*.jsonl` 下載回本機後，可直接執行細部計分、失敗型態分類與畫圖：

```bash
# 1. 重算所有任務分數並輸出 results/summary_rescored.csv
python -m src.eval.downstream --score_only

# 2. 產出跨模型失敗病理彙整表 (results/downstream_analysis.csv) 與視覺化圖表 (results/figures/)
python scripts/analyze_inference_data.py
```

---

## 📊 本地基準推論效能 (MacBook Air M3, 16GB RAM)

在未量化原版（BF16 浮點精度）下，本機實測推論效能如下：

| 模型名稱 | 文字參數量 | 首次載入時間 | 生成速度 (Throughput, tokens/s, t/s) | 實體記憶體佔用 | 體驗評價 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 🏆 **Llama 3.2 1B** | 1.24 B | **~ 3.0 s** | **`15.49 t/s`** | 🟢 **~ 2.5 GB** | **極速、超輕量** |
| **Llama 3.2 3B** | 3.21 B | ~ 14.6 s | **`7.11 t/s`** | 🟢 **~ 6.5 GB** | **流暢、高品質語意** |
| **Qwen 3.5 2B** | 2.21 B | ~ 22.5 s | **`7.49 t/s`** | 🟢 ~ 4.3 GB | 流暢 |
| **Gemma 2 2B** | 2.61 B | ~ 57.7 s | **`4.28 t/s`** | 🟢 ~ 4.5 GB | 流暢 (滑動窗口注意力) |
| **Qwen 3.5 4B** | 4.54 B | ~ 26.8 s | **`3.99 t/s`** | 🟢 ~ 8.5 GB | 偏吃重 |

---

## 🧪 官方基準評估與學術對齊 (Baseline Evaluation & Profiling)

### 1. WikiText-2 PPL 精度基準 (Perplexity Baseline)
本專案嚴格遵循 Hugging Face 官方標準滑動分塊規範（2048 Context Length, 512 Stride, -100 Context Masking），在 Apple Silicon (Mac M3 MPS) 與 Google Colab (NVIDIA CUDA GPU) 實測模型在未量化（BF16）下的黃金基準分數，並與國際頂級量化論文（BASE-Q, HeRo-Q 等）數據進行嚴格交叉對齊：

| 模型型號 | 實體參數量 | 國際論文 / 官方技術報告 | 本專案實測 PPL (Mac / Colab) | 評估規格與耗時 | 對齊結論 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 👑 **Qwen 3.5 4B** | 4.54 B | `8.0 ~ 8.8` (預期) | 🏆 **`8.25`** *(Colab 全量)* | **Colab 全量 578 步 (~ 84.2 min, 58.8 t/s)** | 🎯 **刷新紀錄！全量實測壓至 8.2480，展現 4B 端側旗艦級超強語言理解水準！** |
| 🥇 **Llama 3.2 3B** | 3.21 B | `9.5 ~ 10.5` (預期) | 🏆 **`9.52`** *(Colab 全量)*<br>🏆 **`9.54`** *(Mac 40 步)* | **Colab 全量 562 步 (~ 61.5 min, 78.3 t/s)**<br>Mac 40 步 (~ 3.7 min, 99.1 t/s) | 🎯 **強勢突破 10.0 大關！全量實測壓至 9.5177，展現 3B 端側頂級語言理解水準！** |
| 🥈 **Qwen 3.5 2B** | 2.21 B | *理論區間 `10.8 ~ 11.5`* | 🏆 **`10.66`** *(Colab 全量)*<br>🏆 **`11.20`** *(Mac 40 步)* | **Colab 全量 578 步 (~ 39.3 min, 126.0 t/s)**<br>Mac 40 步 (~ 5.8 min, 63.2 t/s) | 🎯 **全量評估突破理論上限！以 10.66 逆襲前代 2.5 3B 模型！** |
| 🥉 **Llama 3.2 1B** | 1.24 B | `11.0 ~ 12.0` (Instruct) | 🏆 **`11.40`** *(Colab 全量)*<br>🏆 **`11.29`** *(Mac 40 步)* | **Colab 全量 562 步 (~ 26.8 min, 179.6 t/s)**<br>Mac 40 步 (~ 1.5 min, 244.0 t/s) | 🎯 **極速收斂！以僅 1.2B 參數量精準對齊官方與論文基準，媲美 2B 等級困惑度！** |
| 🌟 **Gemma 2 2B** | 2.61 B | `11.5 ~ 12.5` (Instruct) | 🏆 **`11.83`** *(Colab 全量)* | **Colab 全量 564 步 (~ 25.5 min, 188.9 t/s)** | 🎯 **純文字架構正常收斂！實測 11.8346，精準對齊學術論文與官方基準！** |
| **Qwen 2.5 3B** | 3.09 B | `10.72` (FP16 基線) | — | — | 學術論文參考 (Qwen 3.5 2B 已實測超越此基準) |
| **Qwen 2.5 1.5B** | 1.54 B | `15.69` (BF16 基線) | — | — | 學術論文參考 |

> 💡 **全量評估亮點 (Colab Cloud Benchmark)**：  
> - **Qwen 3.5 4B**：在 Google Colab (CUDA, BF16) 上執行 **578 步全量 WikiText-2（共 297,053 tokens）** 深度評估，耗時 5051.78 秒（~84.2 分鐘，吞吐量 58.80 t/s），最終測得困惑度為 **`8.2480`**！大幅刷新專案全量測試最佳紀錄！
> - **Llama 3.2 3B**：全量 562 步 WikiText-2 實測困惑度達 **`9.5177`**，展現 3B 級別最強基線。
> - **Qwen 3.5 2B**：全量 578 步 WikiText-2 實測困惑度達 **`10.6631`**，超越前代 Qwen 2.5 3B 論文基線（`10.72`）。
> - **Llama 3.2 1B**：全量 562 步實測困惑度為 **`11.4027`**，精準落在官方技術報告 `11.0 ~ 12.0` 區間。
> - **Gemma 2 2B**：全量 564 步實測困惑度為 **`11.8346`**，以純文字架構完美收斂。

#### 執行標準 PPL 評估指令
透過 Python 模組模式直接呼叫 `src/eval/ppl.py`，支援多種規格調度：

```bash
# 1. 執行 40 步快速驗證模式 (建議初次篩選，約 1~5 分鐘)
python -m src.eval.ppl --model_id ./models/meta-llama_Llama-3.2-1B-Instruct --dataset wikitext-2-raw-v1 --max_length 2048 --stride 512 --max_steps 40

# 2. 執行 Llama 3.2 3B 快速驗證
python -m src.eval.ppl --model_id ./models/meta-llama_Llama-3.2-3B-Instruct --dataset wikitext-2-raw-v1 --max_length 2048 --stride 512 --max_steps 40

# 3. 執行全量完整資料集評估 (不帶 --max_steps 即評估全部 578 步，約 30~40 分鐘)
python -m src.eval.ppl --model_id ./models/Qwen_Qwen3.5-2B --dataset wikitext-2-raw-v1 --max_length 2048 --stride 512
```

---

### 2. 量化前激活值離群矩陣診斷 (Activation Outlier Profiling)
在正式量化前，透過 PyTorch Forward Hook 攔截神經網路各層特徵矩陣，分析通道離群尖刺（Outlier Spikes）與峰均比（Peak-to-Average Ratio, PAR），為後續量化策略提供理論依據：

* **Qwen 3.5 2B 實測診斷發現**：
  - 前中層（Layer 0 ~ 17）數值平緩（最大激活值 < 10.0，PAR ~ 11x）。
  - **深層出現極端尖刺**：在 **Layer 23** 捕捉到特定 4 個通道的激活值暴衝至 **`40.50`（高達均值的 18.2 倍！）**。
* **Gemma 2 2B 實測診斷發現**：
  - 在 **Layer 34** 捕捉到激活值峰值達 **`58.00`**，峰均比（PAR）更達到驚人的 **`123.4 倍`**！
* **💡 研究結論（Why Low-Bit Collapses?）**：
  - 這客觀驗證了未量化大模型深層天生具備「少數離群通道」的病理特徵。若直接使用陽春 Uniform 量化會造成災難性截斷；揭露了極限低位元（A4）精度塌陷的底層成因。

```bash
# 執行激活矩陣體檢
python -m src.eval.profile_matrix --model_id ./models/Qwen_Qwen3.5-2B --num_tokens 1024
```

---

### 3. 量化實驗基準成果 (Post-Training Quantization Benchmarks)
本專案透過解耦式量化架構，實測模型在不同量化配置下的官方標準 WikiText-2 PPL 表現：

| 模型型號 | 量化配置 | 權重精度 / 激活精度 | 實測 WikiText-2 PPL | PPL 損耗 (Δ PPL) | 評估規格與耗時 | 量化結論 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Llama 3.2 1B** | **未量化 Baseline** | BF16 / BF16 | **`11.4027`** | — | Colab 全量 562 步 (1608s, 179.6 t/s) | 官方原始浮點基線基準 |
| 🏆 **Llama 3.2 1B** | **W8A16** | **INT8 / BF16** | **`11.4300`** | **`+0.0273` (`+0.24%`)** | **Colab 全量 562 步 (1922.5s, 150.3 t/s)** | 🎯 **教科書級近乎零損耗！顯存減半 (50%)，困惑度僅微幅增加 0.0273，完美保全語言理解力！** |
| **Gemma 4 E2B** | **未量化 Baseline** | BF16 / BF16 | **`164.0714`** | — | Kaggle T4 全量 568 步 (3111.12s, 93.95 t/s) | 純文字抽取（`_unwrap_gemma4_text_model`）＋`<bos>` 補齊後基準 |
| 🏆 **Gemma 4 E2B** | **W8A16** | **INT8 / BF16** | **`170.9565`** | **`+6.8851` (`+4.20%`)** | Kaggle T4 全量 568 步 (3157.29s, 92.57 t/s) | **Weight INT8 近乎無損**（205 層 Linear 替換） |
| **Gemma 4 E2B** | **W8A8 (Unclipped)** | **INT8 / INT8** | **`266.8746`** | **`+102.8032` (`+62.66%`)** | Kaggle T4 全量 568 步 (`--no_weight_cache`, 3175.18s, 92.05 t/s) | **14.56 GiB 零 OOM 通過且吞吐量無損**，無截斷 A8 造成較明顯 PPL 上升 |

> 💡 **W8A16 量化實測亮點 (Llama 3.2 1B)**：
> - **評估規格**：全量 562 步滑動窗口（共計 288,937 tokens），總耗時 1922.49 秒 (~32.0 分鐘)，處理吞吐量達 150.29 tokens/秒。
> - **極致保真度**：在 112 個核心線性投影矩陣（$Q, K, V, O$、Gate, Up, Down）全數替換為 INT8 權重後，WikiText-2 困惑度僅從 `11.4027` 微幅移動至 **`11.4300`**，損耗率僅 **0.24%**，達到學術論文頂級標準！
> - **指令一鍵復現**：
>   ```bash
>   python -m src.eval.ppl --model_id meta-llama/Llama-3.2-1B-Instruct --quant_method w8a16
>   ```

#### 下游實戰任務與失敗病理分析 (5 款模型、73 份已完成實測總表)

##### 各資料集評估與失敗分類方法
所有生成任務皆採貪婪解碼（`do_sample=False`），並由各自獨立模組進行確定性計分與互斥失敗病理分類：

| 任務名稱 | 評估規模 | 生成上限 | 主指標 | 評分與失敗病理分類方式 |
| :--- | :---: | :---: | :---: | :--- |
| **WikiText-2 PPL** (`src/eval/ppl.py`) | 全量測試集 (~30 萬 tokens) | — | 困惑度 (`PPL`) | 官方標準滑動窗口（`max_length=2048`、`stride=512`、`-100` Context Masking） |
| **GSM8K** (`src/eval/tasks/gsm8k.py`) | 200 題 (`seed=42`) | 512 tokens | `flexible_extract` (`strict_match`) | 正則擷取最終數值（末尾數字 / `#### <num>`）；互斥分類為 `correct`、`wrong_answer`、`format_lost`、`no_number` |
| **HumanEval** (`src/eval/tasks/humaneval.py`) | 全量 164 題 | 512 tokens | `Pass@1` | AST 語法預檢 ＋ 獨立 `subprocess.run` 沙盒執行單元測試（`5.0s` timeout）；互斥分類為 `pass`、`assertion_error`、`runtime_error`、`syntax_error`、`timeout` |
| **WikiText-2 續寫** (`src/eval/tasks/wikitext.py`) | 100 段文章 (`seed=42`) | 80 tokens | `ROUGE-L F1` / `Coherent` | 切出 64 字前綴續寫並對照 64 字原文；計算 `ROUGE-L`、`Distinct-2`、`RepRate` 及互斥退化分類（`coherent_heuristic`、`repetitive`、`empty_or_short`、`garbage`），可選配盲測 LLM-as-a-Judge |

針對 **GSM8K**（數學推理 200 題，`flexible_extract`）、**HumanEval**（程式生成 164 題，`pass@1`）與 **WikiText-2 續寫**（100 題、`max_new_tokens=80`，`ROUGE-L F1` / `Coherent 比率`）之實測對比：

| 模型型號 | 量化配置 | GSM8K 準確率 | HumanEval Pass@1 | WikiText ROUGE-L (Coherent) | 主要失敗病理與觀察 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Llama 3.2 1B** | BF16 (`none`) | 33.50% | 24.39% | 12.21% (`90%`) | 正常基準（`format_lost`: 62.5%） |
| 🏆 **Llama 3.2 1B** | **W8A16** | **38.50%** | **23.78%** | **12.85% (`89%`)** | **實戰推理與語句流暢度完整保留** |
| **Llama 3.2 1B** | **W8A8 (Unclipped)** | 2.50% | 0.00% | 4.51% (`53%`) | GSM8K `format_lost`: 73.5%、HumanEval `syntax_error`: 93.9%（早停已觸發） |
| **Llama 3.2 1B** | W16A8 (Fake) | 0.00% | 0.00% | 1.06% (`2%`) | 嚴重重複鬼打牆（GSM8K `RepRate`: 0.9198、WikiText 0.8274） |
| **Llama 3.2 1B** | W16A4 (Fake) | 1.50% | 0.00% | 0.10% (`26%`) | 語法與結構崩潰（HumanEval `syntax_error`: 78.66%） |
| **Llama 3.2 3B** | BF16 (`none`) | 77.50% | 48.17% | 17.05% (`100%`) | 正常基準（`strict_match`: 61.50%） |
| 🏆 **Llama 3.2 3B** | **W8A16** | **81.00%** | **50.61%** | **16.74% (`100%`)** | **數學、寫碼與續寫全面保全** |
| **Llama 3.2 3B** | **W8A8 (Unclipped)** | **26.00%** | **17.68%** | **15.88% (`98%`)** | **從 0% 救回**（`no_number`: 0%、`format_lost`: 73.0%、續寫 98% 連貫） |
| **Llama 3.2 3B** | W16A8 (Fake) | 0.00% | 0.00% | 5.08% (`12%`) | 100% 撞上限；`no_number`: 92.0% (GSM8K)、`syntax_error`: 91.46% |
| **Llama 3.2 3B** | W16A4 (Fake) | 0.00% | 0.00% | 1.45% (`71%`) | 100% 撞上限；`format_lost`: 90.5% (GSM8K)、`syntax_error`: 98.78% |
| **Qwen 3.5 2B** | BF16 (`none`) | 63.50% | 43.29% | 14.63% (`99%`) | 正常基準（`strict_match`: 63.00%） |
| 🏆 **Qwen 3.5 2B** | **W8A16** | **66.50%** | **40.85%** | **14.58% (`99%`)** | **全任務能力穩健保留** |
| **Qwen 3.5 2B** | **W8A8 (Unclipped)** | **49.50%** | **25.61%** | **15.07% (`99%`)** | **實體 W8+A8 可用**（`strict_match`: 42.5%；不截斷拉寬步長較 `W16A8` 略降） |
| **Qwen 3.5 2B** | W16A8 (Fake) | **64.50%** | **25.61%** | **14.87% (`96%`)** | 🔥 **抗 A8 能力強**：數學與續寫幾乎無損、寫碼部分下降 |
| **Qwen 3.5 2B** | W16A4 (Fake) | 0.50% | 0.00% | 4.27% (`53%`) | 徹底崩潰（HumanEval `syntax_error`: 100.0%；WikiText 45% 非 ASCII 亂碼） |
| **Gemma 2 2B** | BF16 (`none`) | 60.00% | 43.29% | 13.65% (`100%`) | 正常基準 |
| 🏆 **Gemma 2 2B** | **W8A16** | **61.00%** | **42.07%** | **13.92% (`100%`)** | **數學、寫碼與續寫皆近乎無損** |
| **Gemma 2 2B** | **W8A8 (Unclipped)** | **44.50%** | **26.83%** | **14.02% (`98%`)** | **實體 W8+A8 可用**（HumanEval `syntax_error`: 0.0%、續寫 98% 連貫） |
| **Gemma 2 2B** | W16A8 (Fake) | **58.00%** | **37.80%** | — | 🔥 **抗 A8 能力強**（GSM8K 僅 -2.0%、HumanEval -5.49%） |
| **Gemma 2 2B** | W16A4 (Fake) | 0.00% | 0.00% | — | 徹底崩潰（GSM8K `format_lost`: 94.5%、HumanEval `syntax_error`: 98.78%） |
| **Qwen 3.5 4B** | BF16 (`none`) | 10.50%* | 50.61% | 9.70% (`100%`) | *GSM8K 100% 觸及 512 上限；寫碼強勁（`50.61%`）且續寫連貫 |
| **Qwen 3.5 4B** | **W8A16** | **12.50%*** | **52.44%** | **9.70% (`100%`)** | **相對 BF16 完全無損**（*GSM8K 100% 撞上限；HumanEval +1.83%） |
| **Qwen 3.5 4B** | **W8A8 (Unclipped)** | 9.00%* | **14.63%** | **12.44% (`100%`)** | *GSM8K 96.5% 撞上限；HumanEval `syntax_error`: 76.22%；續寫 100% 連貫 |
| **Qwen 3.5 4B** | W16A8 (Fake) | 14.00%* | **39.63%** | **10.36% (`99%`)** | *GSM8K 99% 撞上限；HumanEval `syntax_error`: 51.22%；續寫連貫 |
| **Qwen 3.5 4B** | W16A4 (Fake) | 1.50% | 0.00% | 4.77% (`97%`) | 崩潰（GSM8K `format_lost`: 96.0%、HumanEval `syntax_error`: 99.39%、ROUGE-L 腰斬） |

* **W8A16 跨架構定論**：Weight-Only INT8 在所有實測架構的數學、寫碼與開放續寫上皆近乎無損。
* **A8 出現顯著架構耐受差異**：`Llama 3.2 1B / 3B` 在 `W16A8` 即陷入重複鬼打牆並歸零；反觀 **`Qwen 3.5 2B`（GSM8K `64.50%`）與 `Gemma 2 2B`（GSM8K `58.00%`、HumanEval `37.80%`）在 `W16A8` 下仍維持高度可用性**。
* **A4 全線崩潰**：所有模型在 `W16A4` 均跌至 `0%～1.5%`（HumanEval 語法錯誤率 `78.66%～100.0%`，Qwen 2B WikiText 更出現 `45%` 亂碼）。
* **`Llama 3.2 3B` `W16A8` 消融實驗（截斷 vs. 對稱性）**：拿掉 99.99% 分位數截斷後，GSM8K 從 `0.00%`（`sym_clipped`、100% 撞上限）回升至 **`30.00%`**（`sym_unclipped`）與 **`37.00%`**（`asym_unclipped`，嚴格格式 `11.50%`），證實「過度截斷離群值」才是 A8 鬼打牆的主因，且非對稱較對稱高出 `+7.00%`（但仍低於 BF16 `77.50%` 與 `W8A16` `81.00%`）；`W16A4` 則無論是否截斷皆為 `0.00%`。
* **部署級 `W8A8 (Unclipped)` 新主線（15/15 全滿）**：改用不截斷＋`weight_dequant_cache` 後，推論速度較 `W8A16` 快 `1.8×～3.0×`，並成功把 `Llama 3.2 3B` 從 `0.00%` 救回至 GSM8K `26.00%` / HumanEval `17.68%` / WikiText `15.88%`（`98%` 連貫）；相對地，原本抗截斷的 `Qwen 3.5 2B` 與 `Gemma 2 2B` 在不截斷下因極端值拉寬 8-bit 步長並疊加 W8 誤差，GSM8K 較 `W16A8` 下降約 `13.5%–15.0%`，凸顯 SmoothQuant 尺度轉移的必要性。

![Downstream Accuracy Degradation](results/figures/downstream_accuracy_degradation.png)
![Downstream Failure Modes](results/figures/downstream_failure_modes.png)

---

## 🗺️ 後續延伸方向 (Future Work)

> ⚠️ **範圍說明**：以下方向係基於本專案離群值診斷結果所提出的後續研究規劃，**目前尚未納入程式碼庫**。

- **異常值正交旋轉分散**：利用 Walsh-Hadamard 變換（WHT）與 SpinQuant 可學習 Cayley 旋轉平滑深層離群通道能量。
- **極限低位元評估**：在 W4A4、W3A3 等極限配置下，對比無旋轉 PTQ 與正交旋轉量化的困惑度恢復表現。

---

## 📚 核心依賴一覽
- **深度學習與模型**：`torch >= 2.4.0`, `transformers >= 4.45.0`, `accelerate >= 0.28.0`, `datasets >= 2.18.0`
- **科學計算與數值處理**：`scipy >= 1.10.0`, `numpy >= 1.24.0`
- **多模態與輔助處理**：`torchvision`, `protobuf >= 3.20.0`, `sentencepiece >= 0.1.99`
- **分析與測試**：`matplotlib >= 3.7.0`, `tqdm >= 4.65.0`, `pytest >= 7.0.0`, `pyyaml >= 6.0.0`
