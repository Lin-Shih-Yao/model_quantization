# Quantization & Evaluation Pipeline 進度總表

> 更新時間：2026-12-10  
> 圖例：**一般顏色** = 已完成；<span style="color:red">紅色字體</span> = 尚未完成 / 待補齊

---

## 一、全流程總覽（Overview）

| Pipeline 階段 | 產出位置 | 目前進度 | 狀態 |
| :--- | :--- | :---: | :--- |
| **1. 校準檔（Calibration `.pt`）** | `calibration_results/*.pt` | 5 / 5 模型 *(Gemma 4 在 Kaggle)* | 已產出 `gemma-4-E2B-it`（205 層, 128×2048, `21:56`）；待隨下游結果一併傳回本地 |
| **2. 跨領域校準矩陣（48 組 `.json`）** | `calibration_results/calibration_stats/` | 36 / 48 份 *(扣除 Gemma 2)* | <span style="color:red">原 Gemma 2 需全數替換為 `gemma-4-E2B-it` 重跑</span> |
| **3. 下游推論生成（Raw `.jsonl`）** | `results/raw/*.jsonl` | 48 / 60 份 *(扣除 Gemma 2；磁碟實存 58 / 60 份)* | <span style="color:red">Qwen-4B 已補齊 12/12；缺 Gemma 4 (12 份全套重跑)</span> |
| **4. CPU 統一重評分（`--score_only`）** | `results/summary_rescored.csv` | 16 / 60 筆 | <span style="color:red">尚未重跑（目前僅含 Llama 1B/3B 的 GSM8K/HumanEval）</span> |
| **5. 失敗模式分析與圖表生成** | `results/downstream_analysis.csv` & `figures/` | 73 / 75 份（含全部 15 份 `w8a8`） | 已依目前 73 份重新產出（含 GSM8K / HumanEval / WikiText 3 張圖表） |
| **6. WikiText LLM-as-a-Judge 評分** | 手動觸發 `wikitext-llm-judge` | 0 / 20 份 | <span style="color:red">尚未執行（待 WikiText 20 份全收齊）</span> |
| **7. 2×2 消融實驗（雙截斷 vs 無截斷 × 對稱 vs 非對稱）** | `results/ablation_results/raw/` | 5 / 8 份 GSM8K *(中斷於 `w16a8_sym_clipped` 後)* | <span style="color:red">已收齊 5 份（`unclipped` 在 A8 顯著回血至 30–37%）；缺 `w16a4_sym_clipped` 與 `asym_clipped` 組</span> |
| **8. Gemma 4 Bug 修復與全量 PPL / 下游評測** | `src/models/loader.py` / `ppl.py` / `gemma-4-E2B-it` | PPL 3/3 完成；下游待跑 | **Bug 已修復（`b29d6de` + `cd411af`）**：全量 PPL `none` **`164.0714`**、`w8a16` **`170.9565`** (`+4.20%`)、`w8a8` **`266.8746`** (`+62.66%`)；<span style="color:red">待跑 `src.eval.downstream`</span> |
| **9. 新主線：`W8A8 (Unclipped)` 實戰矩陣** | `results/raw/*__w8a8__*.jsonl` & `summary_w8a8.csv` | **15 / 15 全滿** | **已完成 5 款模型 × 3 任務實測**（`Llama 3B` GSM8K `26.0%` 救回、`Qwen 2B` `49.5%`、`Gemma 2B` `44.5%`；TPS 提升 1.8–3.0×） |
| **10. 新增 2 個評測資料集** | `src/eval/tasks/`（例如 `IFEval` + `ECtHR`） | 0 / 2 個 | <span style="color:red">尚未實作與推論</span> |
| **11. 技術報告同步更新** | `FINAL_REPORT.md` / `FINAL_REPORT_zh.md` | 已含 73 份＋5 消融 | <span style="color:red">待 Gemma 4 / LLM-as-a-Judge 完成後補齊最終版</span> |

---

## 二、階段一：校準檔（Calibration Artifacts）

| 模型 | 標準 `.pt` 校準檔（`calibration_results/`） | 跨領域 12 組 `.json` 矩陣（`calibration_stats/`） |
| :--- | :--- | :--- |
| **Llama-3.2-1B-Instruct** | 已完成（112 層, N=128） | 已完成（4 領域 × 3 規模） |
| **Llama-3.2-3B-Instruct** | 已完成（196 層, N=128） | 已完成（4 領域 × 3 規模） |
| **Qwen3.5-2B** | 已完成（96 層, N=128） | 已完成（4 領域 × 3 規模） |
| **Qwen3.5-4B** | 已完成（128 層, N=128） | <span style="color:red">未跑 12 組矩陣（非必要，已有 WikiText `.pt`）</span> |
| **gemma-4-E2B-it** *(替換原 Gemma 2)* | <span style="color:red">待修完 Bug 後重產 `.pt`</span> | <span style="color:red">待修完 Bug 後重跑 12 組 `.json` 矩陣</span> |

---

## 三、階段二：下游推論矩陣（`results/raw/*.jsonl` — 實存 58 / 60）

### 1. `Llama-3.2-1B-Instruct`（12 / 12 全滿）
| 量化模式 | GSM8K（200 題） | HumanEval（164 題） | WikiText（100 題） |
| :--- | :---: | :---: | :---: |
| **`none`（原版）** | 已完成 (200) | 已完成 (164) | 已完成 (100) |
| **`w8a16`** | 已完成 (200) | 已完成 (164) | 已完成 (100) |
| **`fake_w16a8`** | 已完成 (200) | 已完成 (164) | 已完成 (100) |
| **`fake_w16a4`** | 已完成 (200) | 已完成 (164) | 已完成 (100) |

### 2. `Llama-3.2-3B-Instruct`（12 / 12 全滿）
| 量化模式 | GSM8K（200 題） | HumanEval（164 題） | WikiText（100 題） |
| :--- | :---: | :---: | :---: |
| **`none`（原版）** | 已完成 (200) | 已完成 (164) | 已完成 (100) |
| **`w8a16`** | 已完成 (200) | 已完成 (164) | 已完成 (100) |
| **`fake_w16a8`** | 已完成 (200) | 已完成 (164) | 已完成 (100) |
| **`fake_w16a4`** | 已完成 (200) | 已完成 (164) | 已完成 (100) |

### 3. `Qwen3.5-2B`（12 / 12 全滿）
| 量化模式 | GSM8K（200 題） | HumanEval（164 題） | WikiText（100 題） |
| :--- | :---: | :---: | :---: |
| **`none`（原版）** | 已完成 (200) | 已完成 (164) | 已完成 (100) |
| **`w8a16`** | 已完成 (200) | 已完成 (164) | 已完成 (100) |
| **`fake_w16a8`** | 已完成 (200) | 已完成 (164) | 已完成 (100) |
| **`fake_w16a4`** | 已完成 (200) | 已完成 (164) | 已完成 (100) |

### 4. `Qwen3.5-4B`（12 / 12 全滿）
| 量化模式 | GSM8K（200 題） | HumanEval（164 題） | WikiText（100 題） |
| :--- | :---: | :---: | :---: |
| **`none`（原版）** | 已完成 (200) | 已完成 (164) | 已完成 (100) |
| **`w8a16`** | 已完成 (200) | 已完成 (164) | 已完成 (100) |
| **`fake_w16a8`** | 已完成 (200) | 已完成 (164) | 已完成 (100) |
| **`fake_w16a4`** | 已完成 (200) | 已完成 (164) | 已完成 (100) |

### 5. `google/gemma-4-E2B-it`（0 / 12，<span style="color:red">全面替換原 `gemma-2-2b-it` 並全數重跑</span>）
> 原 `gemma-2-2b-it` 已跑完的 10 份（含新補的 `none` 與 `w8a16` WikiText）僅留作歷史對照；待解決 `Gemma 4` Bug（`12707.84` PPL 異常 / `float16` 溢位 / `<bos>` / 多模態 `language_model` / PLE）後，須重跑 PPL、12 組校準矩陣與以下 12 份下游推論：

| 量化模式 | GSM8K（200 題） | HumanEval（164 題） | WikiText（100 題） |
| :--- | :---: | :---: | :---: |
| **`none`（原版）** | <span style="color:red">待重跑</span> | <span style="color:red">待重跑</span> | <span style="color:red">待重跑</span> |
| **`w8a16`** | <span style="color:red">待重跑</span> | <span style="color:red">待重跑</span> | <span style="color:red">待重跑</span> |
| **`fake_w16a8`** | <span style="color:red">待重跑</span> | <span style="color:red">待重跑</span> | <span style="color:red">待重跑</span> |
| **`fake_w16a4`** | <span style="color:red">待重跑</span> | <span style="color:red">待重跑</span> | <span style="color:red">待重跑</span> |

---

## 四、階段三：量化策略 2×2 消融實驗（`Llama-3.2-3B-Instruct` GSM8K，已回傳 5 / 8 份）

> 獨立拆解兩個變因：**「雙截斷去極端值 vs. 不去極端值」** × **「對稱量化 vs. 非對稱量化」**（檔案位於 `results/ablation_results/raw/`，全部 200/200 完整無損；Kaggle 中斷於 `fake_w16a8_sym_clipped` 之後）

| 實驗組別 | 截斷策略（Outlier Clipping） | 量化對稱性 | `W16A8` GSM8K | `W16A4` GSM8K | 狀態 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **組 1：Naive Sym** (`sym_unclipped`) | 不去極端值（Raw Min-Max） | 對稱（Symmetric, ZP=0） | **30.00%** (`avg_tok=241.6`) | **0.00%** (`avg_tok=409.0`) | **已完成 (2/2)** |
| **組 2：Naive Asym** (`asym_unclipped`) | 不去極端值（Raw Min-Max） | 非對稱（Asymmetric, 含 ZP） | **37.00%** (`strict 11.5%`, `avg_tok=215.1`) | **0.00%** (`avg_tok=504.8`) | **已完成 (2/2)** |
| **組 3：Clipped Sym** (`sym_clipped`) | 雙截斷去極端值（Two-Sided Quantile） | 對稱（Symmetric, ZP=0） | **0.00%** (`no_number 99.5%`, `avg_tok=512.0`) | <span style="color:red">未完成（中斷點）</span> | <span style="color:red">完成 1/2（缺 A4）</span> |
| **組 4：Clipped Asym** (`asym_clipped`) | 雙截斷去極端值（Two-Sided Quantile） | 非對稱（Asymmetric, 含 ZP） | <span style="color:red">未完成</span> | <span style="color:red">未完成</span> | <span style="color:red">待跑（主矩陣預設為 `sym_clipped`）</span> |

---

## 五、後續待辦清單（Next Actions）

| 優先順序 | 任務項目 | 說明 | 狀態 |
| :---: | :--- | :--- | :--- |
| **P0** | Push 最新修復至 GitHub | 推送 `observer.py`（`torch.topk`）、`utils.py`（`.json` 支援）、`test_calibration.py` 與 `results/raw/` 新檔 | 已完成 (`b4449b9`) |
| **P1** | 補齊 `Qwen3.5-4B` 剩餘推論（Kaggle） | 已全數補齊 `Qwen3.5-4B` 12/12 份（連同 `gemma-2-2b-it` 的 `none`/`w8a16` WikiText 共解壓 9 份新檔） | 已完成 (12/12) |
| **P2** | **修復 `Gemma 4 E2B` Bug 並全面替換 `Gemma 2`** | 排查 `12707.84` PPL 異常（`float16` 溢位 / `<bos>` / 多模態 `language_model` / PLE），修復後重跑 Gemma 4 的 PPL、離群值分析、校準矩陣與全部 12 份下游推論 | <span style="color:red">尚未執行</span> |
| **P3** | 本地 CPU 重評分與重繪圖表 | 執行 `scripts/analyze_inference_data.py`（已依目前 58 份產出 `downstream_analysis.csv` 與 3 張圖表；待 Gemma 4 補齊後再更新） | 已階段性完成 (58/60) |
| **P4** | WikiText 盲評打分 | 使用 `wikitext-llm-judge` 評分 20 份 WikiText 續寫結果 | <span style="color:red">尚未執行</span> |
| **P5** | 擴充 2 個新評測任務（可選） | 新增無選項、純規則批改任務（如 `IFEval` 指令遵循 + `LexGLUE ECtHR` 法律觸法判定） | <span style="color:red">尚未實作</span> |
| **P6** | 同步更新最終報告與文件 | 將完整 5 模型（含 Gemma 4 替換 Gemma 2）結果更新至 `README` 與 `FINAL_REPORT` | <span style="color:red">尚未更新</span> |
