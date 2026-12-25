# 專案開發歷程回顧與工程問題排查白皮書 (Development Journey & Problem Solving)

> **文件定位**：本文件記錄此端側大模型量化專案在開發歷程中遭遇的 **10 大核心 L3+ 工程挑戰、根本原因（Root Cause）、架構防禦策略** 以及對應之 **Git Commit 與原始碼位置**。專為接手維護、技術面試或技術匯報提供快速脈絡導讀。

---

## 🧭 開發脈絡總覽 (Timeline Overview)

本專案在實作過程中並非單純呼叫開源 API，而是經歷了從 **「單純跑通推論」 $\to$ 「遭遇硬體與數值崩潰」 $\to$ 「重構五模組解耦系統」 $\to$ 「發現深層神經網路激活尖刺」** 的完整工程迭代歷程：

```mermaid
flowchart LR
    A["階段 1: 基礎跑通<br>(推論/下載腳本)"] --> B["階段 2: 遭遇瓶頸<br>(OOM / Padding 污染 / 404)"]
    B --> C["階段 3: 解耦重構<br>(5 模組架構 / 顯存保險絲)"]
    C --> D["階段 4: 數值對齊<br>(FakeQuant vs 物理 W8A8)"]
    D --> E["階段 5: 病理診斷<br>(逐層 PAR / 尖刺定位)"]
```

---

## 🛠️ 十大核心工程問題與排查歷程（L3+ 面試實戰紀錄）

### 1. 記憶體爆炸（OOM）與長序列推論崩潰
* **遭遇症狀**：
  在 Google Colab (16GB T4 GPU) 或本機 Apple M3 (16GB UMA) 進行 2048 窗口長序列評估時，PyTorch 底層 `CachingAllocator` 產生大量不可回收之內部顯存碎片。模型在連續評估 30~50 步後，突然觸發未預期之 CUDA Out-of-Memory (OOM) 或系統記憶體恐慌閃退。
* **根因分析 (Root Cause)**：
  自回歸模型長文本前向傳播的 Activation 與 KV-Cache 暫存量大，單純依賴 Python 垃圾回收無法釋放顯存池中的未釋放 block。
* **架構防禦與實作**：
  - **逐步顯存主動回收機制**：在滑動窗口每前進一步（Step）時，主動調用顯式記憶體釋放：
    ```python
    del outputs, input_ids, target_ids
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()
    gc.collect()
    ```
  - **雙重保險絲 (Safety Circuit Breaker)**：在評估核心加入即時 RAM 監控，當系統記憶體水位超過 85% 時，主動中斷以保護宿主機不當機。
* **對應 Commit 與檔案**：
  - Commit: `549eff1`, `ecb33cf`
  - 核心程式碼：[src/eval/ppl.py](file:///Users/wanghuiyu/Desktop/model_quantization/src/eval/ppl.py#L102-L115)

---

### 2. 短文本資料集補零（Padding）污染自注意力機制
* **遭遇症狀**：
  當拿程式碼資料集（HumanEval，平均 $< 200$ tokens）或小學數學題（GSM8K）作為校準語料時，若採用傳統補零（Zero-padding）強制對齊至 2048 長度，收集到的激活值分佈會出現異常的「零值波谷」，導致算出的量化尺度（Scale）嚴重偏小，量化後的通用推理直接崩潰。
* **根因分析 (Root Cause)**：
  Transformer 的 Self-Attention 機制會受到 Padding Token 的人為干擾；零填充降低了語料的實際資訊熵，破壞了原本連續自然語言的數值動態分佈。
* **架構防禦與實作**：
  - **無損無填充串流打包 (Token Streaming Packing Buffer)**：放棄整題補零，改在 Token 維度實施連續滾動拼接。多篇文章與題目像串肉串般首尾相連，僅在累積滿 2048 tokens 時切出一個飽和張量 `(1, 2048)`，確保 100% 資訊真實度。
* **對應 Commit 與檔案**：
  - Commit: `27a5feb`, `451455f`
  - 核心程式碼：[src/data/loader.py](file:///Users/wanghuiyu/Desktop/model_quantization/src/data/loader.py#L90-L97)

---

### 3. 開源資料集上游依賴變動（HuggingFace 載入死鎖）
* **遭遇症狀**：
  評估基準核心依賴的 `wikitext-2-raw-v1` 在 HuggingFace Datasets 某次上游更新後，呼叫 `load_dataset("wikitext", ...)` 會發生 404 Not Found 或連線超時，導致自動化 CI/CD 與 Colab Pipeline 整個中斷。
* **根因分析 (Root Cause)**：
  依賴單一公開資料集名稱容易受到 HuggingFace 社群權限更動或倉庫重新命名的衝擊。
* **架構防禦與實作**：
  - **多重 Fallback 備援載入器**：在所有資料集載入點包裝 `try-except` 策略，優先嘗試官方最新鏡像，失敗時自動無縫降級至備援源（例如先試 `wikitext`，失敗自動切換 `Salesforce/wikitext`；GSM8K 先試 `openai/gsm8k`，失敗切換 `gsm8k`）。
* **對應 Commit 與檔案**：
  - Commit: `aaabeaf`
  - 核心程式碼：[src/data/loader.py](file:///Users/wanghuiyu/Desktop/model_quantization/src/data/loader.py#L53-L70)、[src/eval/ppl.py](file:///Users/wanghuiyu/Desktop/model_quantization/src/eval/ppl.py#L59)

---

### 4. 偽量化模擬（FakeQuant）與實體層替換（W8A8）數值對不齊
* **遭遇症狀**：
  早期透過 PyTorch Hook 做的動態偽量化（FakeQuantizer，用浮點模擬 INT8 精度損失）算出來的困惑度，與真正替換為實體類別（`W8A8Linear`）的模型表現存在顯著誤差（$\Delta \text{PPL} > 0.5$），無法作為可信的快速模擬工具。
* **根因分析 (Root Cause)**：
  兩套系統採用的「動態範圍截斷（Clipping）」與「零點偏移（Zero-point）」計算公式未統一。一端用了非對稱量化（Asymmetric），另一端用了對稱量化（Symmetric），且分位數截斷門檻（99.99%）未能完全共享。
* **架構防禦與實作**：
  - **收斂統一校準架構 (Unified LayerObserver)**：將極值、99.99% 分位數門檻值及尺度計算徹底收斂於 `src/quantization/observer.py`。
  - 將 FakeQuant 與 W8A8 全面統一為 **對稱量化（Symmetric Quantization）**，共用相同的 Scale 計算邏輯，使模擬結果能 100% 反映物理替換之數值行為。
* **對應 Commit 與檔案**：
  - Commit: `c65144c`, `41f6b28`
  - 核心程式碼：[src/quantization/observer.py](file:///Users/wanghuiyu/Desktop/model_quantization/src/quantization/observer.py)、[src/quantization/fake_quant.py](file:///Users/wanghuiyu/Desktop/model_quantization/src/quantization/fake_quant.py)

---

### 5. 極限低位元（4-bit 激活 A4）崩潰之深層數值病理
* **遭遇症狀**：
  將權重或激活值由 8-bit（W8A8）進一步壓低至 4-bit（W16A4）時，各大模型在標準測試集上的困惑度發生毀滅性塌陷（PPL 飆升至幾千，完全失去語言組織能力）。
* **根因分析與診斷洞察 (Diagnostic Breakthrough)**：
  - 傳統評估只看最後端對端的 PPL，無法知道神經網路內部在哪一層壞掉。
  - 專案特地開發了激活特徵矩陣診斷工具（`src/eval/profile_matrix.py`），逐層監控所有隱藏層通道的**極值與峰均比（PAR, Peak-to-Average Ratio）**。
  - **重大發現**：崩潰並非全網路均勻退化，而是**深層少數特定通道出現極端異常尖刺（Outlier Channel Spikes）**！
    - **Qwen 3.5 2B**：前 17 層最大值平緩（$< 10.0$），但在 **Layer 23** 突發高達 **`40.50`** 的異常高壓（達均值的 18.2 倍）。
    - **Gemma 2 2B**：在 **Layer 34** 激活值直衝 **`58.00`**，峰均比高達 **`123.4×`**！
  - **結論**：當只有 16 個量化階距（4-bit = $2^4$）時，均勻量化的 Step Size 被這幾個少數極端尖刺強行撐大，導致其餘 99.9% 的正常數值全部被擠壓進同一個階距，產生毀滅性的量化截斷誤差。
* **對應 Commit 與檔案**：
  - Commit: `06ed375`
  - 核心程式碼：[src/eval/profile_matrix.py](file:///Users/wanghuiyu/Desktop/model_quantization/src/eval/profile_matrix.py)

---

### 6. PyTorch `torch.quantile()` 超過 $2^{24}$ 元素上限崩潰（4B / Gemma 寬層地雷）
* **L3 難度判定**：`框架底層限制 / 演算法權衡`
* **遭遇症狀 (Situation / Task)**：
  在 Kaggle 上替 `Qwen3.5-4B` 與 `Gemma-2-2B`（MLP `down_proj` 寬度達 `9216`）執行 `seq_len=2048` 校準時，張量元素總數達 $2048 \times 9216 = 18,874,368$，呼叫 `torch.quantile()` 直接噴出 `RuntimeError: quantile() input tensor is too large` 崩潰。
* **根因分析 (Root Cause)**：
  PyTorch 底層 `quantile()` 因 `float32` 索引精度僅 24 位元，寫死了元素總數不得超過 $2^{24}$（16,777,216）的硬性檢查；先前 Llama 1B/3B（`down_proj=8192`）剛好壓線等於 `16,777,216` 驚險過關，跨入 9216 寬層便立即踩雷。
* **解法與工程取捨 (Action)**：
  放棄會有近似誤差的抽樣法，改用 **100% 精準無失真** 的分流演算法：
  - 元素數 $\le 16,000,000$：維持原本 `torch.quantile()`。
  - 元素數 $> 16,000,000$ 且目標倒數第 $k$ 大符合 CUDA 快速核心門檻（$k \le 2048$，例如 4B 的 99.99% 對應 $k=1888$）：改用 **`torch.topk(flat, k, largest=True, sorted=True).values[-1]`**。
  - 若 $k > 2048$（如 70B 超寬層）：自動退回 **`torch.kthvalue`**。
  - 順手將 `feat.abs()` 快取為 `abs_feat` 避免單層重複算 3 次絕對值，並為 `utils.py` 補上 `.json` / `.pt` 雙格式載入支援。
* **驗證結果 (Result)**：
  4B 尺寸 `[1, 2048, 9216]` 零失真順利跑通，成功產出 128 層完整校準檔 `calib_Qwen_Qwen3.5-4B_wikitext2.pt`。
* **對應 Commit 與檔案**：
  - Commit: `b4449b9`
  - 核心程式碼：[src/quantization/observer.py](file:///Users/wanghuiyu/Desktop/model_quantization/src/quantization/observer.py#L43-L56)、[src/quantization/utils.py](file:///Users/wanghuiyu/Desktop/model_quantization/src/quantization/utils.py#L44-L55)
* **🎤 面試 30 秒口述重點**：
  「替 4B 模型做 2048 長度校準時，MLP `down_proj` 達 1,887 萬元素，撞上 PyTorch `torch.quantile` 的 $2^{24}$ 硬性上限。為避免下採樣失真，我改用 $O(N)$ 的 `torch.topk`（鎖定 CUDA $k \le 2048$ 快速路徑）搭配 `torch.kthvalue` 備援，在零失真的前提下徹底解決大張量崩潰。」

---

### 7. W8A8 截斷消融反轉（Unclipped 勝過 Clipped）與貪婪生成死循環止損
* **L3 難度判定**：`數值消融驗證 / 推論工程防禦`
* **遭遇症狀 (Situation / Task)**：
  1. 在進行 2×2 消融實驗（截斷 vs. 不截斷 × 對稱 vs. 非對稱）時，發現原本預想用來救精度的 99.99% Clipping 在 **實體 W8A8** 上反而比不截斷（Unclipped `abs_max`）掉更多分。
  2. 低位元量化（W16A4 / W8A8）崩潰時，Greedy Decoding 會陷入無限鬼打牆跳針，硬生生把 `max_new_tokens=512` 跑滿，白白浪費數小時 GPU 算力。
* **根因分析 (Root Cause)**：
  - 在 8-bit（256 階）解析度下，強行把少數高幅值 Outlier 截平反而摧毀了關鍵語意訊號（而在 4-bit 才因階距不足導致坍塌）。
  - `model.generate(do_sample=False)` 預設沒有週期性重複偵測機制，遇到退化迴圈只能等到 token 上限。
* **解法與工程取捨 (Action)**：
  - **切換 W8A8 預設策略為 Unclipped（`abs_max`）**，並為 W8A8 加入權重快取加速推論。
  - 實作自訂 PyTorch **`ExactLoopStoppingCriteria(StoppingCriteria)`**：在每步生成時檢查尾巴 `cycle_len=16 × min_repeats=4`（64 tokens）是否呈現完全一致的重複循環，一旦偵測到立刻提早終止生成。
* **驗證結果 (Result)**：
  完成 15 組 W8A8 Unclipped 全矩陣推論（Gemma 2 2B HumanEval 0.0% syntax error、WikiText 98% coherent），同時大幅縮短崩潰組的無效推論時間。
* **對應 Commit 與檔案**：
  - Commit: `bc4c45d`, `b29d6de`
  - 核心程式碼：[src/models/inference.py](file:///Users/wanghuiyu/Desktop/model_quantization/src/models/inference.py#L11-L36)、[src/quantization/w8a8.py](file:///Users/wanghuiyu/Desktop/model_quantization/src/quantization/w8a8.py)
* **🎤 面試 30 秒口述重點**：
  「透過 2×2 消融實驗，我們用數據推翻了『99.99% 截斷永遠比較好』的直覺——在 8-bit 下 Unclipped 反而比 Clipped 保留更多深層特徵，因此修正了 W8A8 預設策略；同時寫了 `ExactLoopStoppingCriteria` 偵測 16-token 連續 4 次鬼打牆循環，及時止損無效算力。」

---

### 8. Gemma 4 多模態外殼吃顯存與滑動視窗 `<bos>` 缺失導致 PPL 炸到 13,967
* **L3 難度判定**：`模型架構底層病理 / 零複製顯存優化`
* **遭遇症狀 (Situation / Task)**：
  1. 載入 `Gemma 4 E2B` 時，預設載入的多模態外殼（`Gemma4ForConditionalGeneration`）夾帶 `vision_tower` 與 `audio_tower`，在 16GB T4 上白白吃掉大量顯存，且 `float16` 推論會數值溢位。
  2. 跑滑動視窗 WikiText-2 PPL 時，第 2 窗之後的 PPL 突然從 ~251 核爆到 **13,967.86**（單句無 `<bos>` 甚至高達 **114,786**）。
* **根因分析 (Root Cause)**：
  Gemma 4 引入了 **Per-Layer Input Embeddings (PLE)** 架構，嚴格依賴位置 0 的 `<bos>` 作為 Attention Sink 與逐層狀態初始化錨點；標準滑動視窗在第 2 步以後切出來的子序列開頭沒有 `<bos>`，導致每層 PLE 狀態全線失真。
* **解法與工程取捨 (Action)**：
  - **零複製多模態拆殼（`_unwrap_gemma4_text_model`）**：使用 `with torch.device("meta"):` 建立 0-byte 的 `Gemma4ForCausalLM` 空殼，將原本的 `language_model` 與 `lm_head` 直接掛載過去，釋放視覺與音訊塔顯存；並自動將 Gemma 4 的 `float16` 升級為 `bfloat16`。
  - **滑動視窗強制補 `<bos>`**：在每個滑動視窗最前端補上 `<bos>` token，並將該格 `target_ids` 設為 `-100` 避免計入 Loss。
* **驗證結果 (Result)**：
  Gemma 4 E2B 568 步全量 WikiText-2 PPL 從 **13,967** 成功收斂回正常基線 **164.07**（W8A16 僅 `+4.20%`）。
* **對應 Commit 與檔案**：
  - Commit: `b29d6de`
  - 核心程式碼：[src/models/loader.py](file:///Users/wanghuiyu/Desktop/model_quantization/src/models/loader.py#L61-L95)、[src/eval/ppl.py](file:///Users/wanghuiyu/Desktop/model_quantization/src/eval/ppl.py#L163-L180)
* **🎤 面試 30 秒口述重點**：
  「整合 Gemma 4 時遇到 PPL 莫名飆破 13,967，追查後發現它的 Per-Layer Input Embeddings 強依賴位置 0 的 `<bos>` Attention Sink，我在每個滑動視窗前端補上 `<bos>` 並 mask label 才徹底解決；同時用 `torch.device('meta')` 零複製拆掉視覺/音訊塔，釋放寶貴的 T4 顯存。」

---

### 9. 262k 超大詞表引發 2.00 GiB Logits OOM（T4 16GB 顯存極限突圍）
* **L3 難度判定**：`系統與 GPU 顯存瓶頸優化`
* **遭遇症狀 (Situation / Task)**：
  在 16GB T4 上跑 Gemma 4 W8A8 PPL 評估時，單步 Forward 後計算 Cross-Entropy 立刻觸發 CUDA OOM（單一 fp32 Logits 張量瞬間吃掉 **2.00 GiB**）。
* **根因分析 (Root Cause)**：
  Gemma 4 詞表高達 **262,144**（Llama 3 的 2 倍），若將完整 `2048 × 262,144` 的輸出全部轉成 `float32` 算 Cross-Entropy，單張張量就要 $2048 \times 262144 \times 4\text{ bytes} \approx 2.00\text{ GiB}$；疊加 W8A8 的權重快取後直接撐爆 16GB 顯卡。
* **解法與工程取捨 (Action)**：
  三管齊下消除顯存尖峰：
  1. 新增 **`--no_weight_cache`** 參數，在緊繃顯存環境下以即時反量化換取數 GB 顯存餘裕。
  2. 啟用 Hugging Face **`logits_to_keep`**，跳過前面被 mask 成 `-100` 的歷史 Context，只對真正要評分的 `trg_len` 區段投影 `lm_head` 詞表。
  3. 實作 **`_compute_chunked_nll`** 分塊計算 Cross-Entropy，徹底消滅單次巨型 fp32 Logits 峰值。
* **驗證結果 (Result)**：
  成功在單張 16GB T4 上完整跑完 Gemma 4 E2B W8A8 全量 568 步 PPL（`266.87`，零 OOM）。
* **對應 Commit 與檔案**：
  - Commit: `cd411af`, `e037f86`
  - 核心程式碼：[src/eval/ppl.py](file:///Users/wanghuiyu/Desktop/model_quantization/src/eval/ppl.py#L188-L201)
* **🎤 面試 30 秒口述重點**：
  「Gemma 4 的 262k 大詞表讓 `2048` 長度的 fp32 Logits 單張就吃掉 2 GiB，把 16GB T4 炸到 OOM。我透過 `logits_to_keep` 只算計分尾段、實作分塊 Cross-Entropy，再加上 `--no_weight_cache` 選項，成功把峰值顯存壓回安全線內跑完全程。」

---

### 10. Gemma 4 `-it`（Instruct）與 `Base` PPL 評測分流（區分後訓練效應與量化 Bug）
* **L3 難度判定**：`ML 評估方法論嚴謹性`
* **遭遇症狀 (Situation / Task)**：
  即使修好了 `<bos>` 錨點，`gemma-4-E2B-it` 在 WikiText-2 的原版 PPL 仍高達 **164.07**（遠高於 Gemma 2 的 11.83），一度讓人懷疑模型載入或前處理仍有隱藏 Bug。
* **根因分析 (Root Cause)**：
  拿同一顆 `gemma-4-E2B-it` 去跑下游解題驗證，結果 **GSM8K 高達 76.5%、HumanEval 高達 71.95%**——證明模型本身完全健康！PPL 偏高純粹是 Gemma 4 `-it` 經過極強的後訓練 RL / 對話微調，導致其輸出機率分佈過度尖銳，不再符合維基百科純散文的接龍分佈。
* **解法與工程取捨 (Action)**：
  將評測架構明確分流：`ppl.py` 預設改以 **`google/gemma-4-E2B`（Base 版，1024/512）** 驗證純語言建模 PPL，而 `downstream.py` 統一使用 **`gemma-4-E2B-it`** 與其他模型的 Instruct 版公平對齊評測 GSM8K / HumanEval。
* **驗證結果 (Result)**：
  切換至 `google/gemma-4-E2B` Base 版後，WikiText-2（`max_length=1024, stride=512, max_steps=5`）PPL 立即收斂至標準的 **`7.8397`**（吞吐量 `258.98 tokens/s`，對比 `-it` 同設定 `252.50`），徹底釐清「後訓練分佈偏移」與「量化誤差」的邊界。
* **對應 Commit 與檔案**：
  - Commit: `3066432`
  - 核心程式碼：[src/eval/ppl.py](file:///Users/wanghuiyu/Desktop/model_quantization/src/eval/ppl.py#L261-L276)、[results/summary_gemma4.csv](file:///Users/wanghuiyu/Desktop/model_quantization/results/summary_gemma4.csv)
* **🎤 面試 30 秒口述重點**：
  「修完 `<bos>` 後 `gemma-4-E2B-it` 的原版 PPL 還是高達 164（5 steps 252.5），我們沒有盲目認定是程式 Bug，而是用 GSM8K（76.5%）與 HumanEval（71.95%）交叉驗證模型健康度，進而定位這是指令微調造成的 Alignment Tax，切換至 Base 版後 PPL 立刻收斂到 7.84，成功把 PPL 基準分流至 Base、下游任務留在 IT 版。」

---

### 11. HumanEval 評測沙盒重構：`multiprocessing` 改為 AST 預檢＋`subprocess.run` 隔離
* **L3 難度判定**：`系統併發安全性 / 評測管線效能優化`
* **遭遇症狀 (Situation / Task)**：
  在分析大量 HumanEval 生成結果（164 題 × 多模型與量化組合）時，使用 Python `multiprocessing.Process` 執行受測程式碼容易在 macOS / PyTorch 環境遭遇 `fork` 死鎖或高程序啟動開銷，且無法在執行前就快速攔截低位元量化產生的大量語法錯誤。
* **根因分析 (Root Cause)**：
  `multiprocessing.Process` 在非純淨主執行緒或已初始化 PyTorch/CUDA/MPS 的行程中進行 `fork` 存在執行緒安全風險；且低位元崩潰樣本（如 W16A4 高達 98%–100% `syntax_error`）若全數開子程序執行，會造成嚴重的系統資源浪費。
* **解法與工程取捨 (Action)**：
  在 `src/eval/tasks/humaneval.py` 導入兩段式防禦：
  1. 先以 **`ast.parse(code)`** 在記憶體內零成本攔截語法錯誤，直接標記為 `syntax_error`。
  2. 語法合法者才送入獨立、執行緒安全的 **`subprocess.run(..., timeout=5.0)`** 沙盒執行單元測試，徹底隔離 `fork` 狀態污染與無限迴圈風險。
* **驗證結果 (Result)**：
  全部 164 題 HumanEval 評測可安全併發執行且零死鎖（通過全套 `pytest` 驗證），低位元大量 `syntax_error` 樣本實現毫秒級快篩。
* **對應 Commit 與檔案**：
  - Commit: `bc4c45d`
  - 核心程式碼：[src/eval/tasks/humaneval.py](file:///Users/wanghuiyu/Desktop/model_quantization/src/eval/tasks/humaneval.py#L81-L116)
* **🎤 面試 30 秒口述重點**：
  「在量化後的 HumanEval 沙盒評測中，低位元模型常吐出大量語法壞掉或死循環的程式碼，原本的 `multiprocessing` 在 macOS/PyTorch 下容易死鎖且啟動慢。我改成先用 `ast.parse` 零成本快篩掉語法錯誤，再由完全隔離的 `subprocess.run` 搭配 5 秒 timeout 跑單元測試，兼顧執行緒安全與數倍批改加速。」

---

## 📚 專案工程沉澱與核心價值 (Takeaway for Interviews)

當被問及「這個專案有何工程深度？」時，可總結為以下 3 點：

1. **具備端側硬體思維**：不只調用現成套件，而是針對邊緣設備的記憶體頻寬限制（Memory-Bandwidth Bound）實作了顯存生命週期重置與串流打包防禦。
2. **具備數值根因分析能力 (Root-Cause Profiling)**：不僅量測到「4-bit 崩潰」，更進一步定位到「Qwen L23 與 Gemma L34 的 PAR 尖刺」，用數據解釋均勻階距擴張之病理。
3. **具備多維度評估閉環**：涵蓋語言流暢度（WikiText-2 PPL）、數學推理（GSM8K 雙指標）、程式編寫（HumanEval 沙盒 pass@1）與重複鬼打牆退化監控（Repetition Rate）。
