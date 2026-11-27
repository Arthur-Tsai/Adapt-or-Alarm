# Foresight：用動作條件世界模型的潛表徵做長時程操作的失敗偵測

> **原標題**：Foresight: Failure Detection for Long-Horizon Robotic Manipulation with Action-Conditioned World Model Latents
> **作者**：Haoran Zhang\*, Yifu Lu\*, Boyang Wang, Xuhui Kang, Yen-Ling Kuo, Zezhou Cheng, Mengdi Wang, Odest Chadwicke Jenkins†（\*同等貢獻）
> **單位**：University of Michigan、Princeton University、University of Virginia
> **來源**：arXiv:2606.23085v1 [cs.RO]（2026/06/22）
> **網站**：Foresight.github.io

---

## 一句話總結

**Foresight** 把 **V-JEPA 2-AC**（凍結 ViT-g encoder + 針對每個 benchmark 從頭訓練的動作條件 predictor）對「目前觀測 + 策略即將執行的 action chunk」所預測的**未來潛表徵 z^p**，送進一個小型 **causal Transformer** 產生逐步失敗分數；只用**軌跡層級的成敗標籤**訓練，再用 **functional conformal prediction（FCP）** 從成功回合校準時變閾值。它不需要策略內部特徵，所以同一套框架可以套到 OpenVLA、π0-FAST、π0.5、ACT、SmolVLA、GR00T 等不同策略上；在最長的 BEHAVIOR-1K（平均 8,557 步）上，平衡準確度比最好的 baseline 高 0.14。

---

## 摘要（翻譯）

長時程任務在真實機器人部署中很常見，但這類任務的失敗偵測仍少有人研究。長時程任務的失敗偵測特別困難，因為失敗的起始點往往模糊，而且通常沒有密集的時間標註。我們提出 **Foresight**，一個利用**動作條件世界模型的潛表徵**監看操作軌跡的失敗偵測框架。Foresight 只用最終的任務層級成敗標籤訓練。藉由預測式世界模型嵌入，我們的方法對不同策略提供統一的失敗偵測框架。我們進一步使用 functional conformal prediction（FCP）自適應地校準偵測閾值。

我們在模擬環境 LIBERO-Long、ManiSkill-Long、BEHAVIOR-1K 上用最先進的 VLA 策略評估 Foresight，與最先進的失敗偵測方法比較，並在真實機器人上驗證：ReactorX-200 手臂上三個長時程任務、Franka 手臂上一個任務。結果顯示，動作條件世界模型嵌入能為長時程操作提供可擴展的可靠失敗監控表徵。

![Fig.1 Foresight 總覽](figs/Foresight/fig1.png)

*圖 1：Foresight 三階段。Stage 1：在策略 rollout（影像 I_{1:T}、動作 a_{1:T−1}）上微調動作條件世界模型（WM-AC）。Stage 2：每個時間步，世界模型把目前觀測編碼成隱潛表徵 z^h_t，並用策略預測的 action chunk A_t 預測動作條件的未來潛表徵 z^p_t；這些 token 加上位置編碼送入 causal 序列模型，輸出逐步失敗分數 s_t。Stage 3：用校準集建立時變閾值 δ_t（橘線），分數（藍線）一旦超過 δ_t 即判定失敗。*

---

## 1. 研究動機

- 長時程任務的失敗常在數百、數千步後才變得不可逆；**同一個畫面的意義取決於動作歷史與任務階段**（物體在桌上：抓取前正常、下達抬起指令後代表沒抓到、放置後又是正確的）。
- 所以偵測器不能只看「目前影像是否異常」，而要判斷**觀測到的軌跡是否與機器人動作所隱含的進度一致** → 動作條件世界模型天然適合。
- 既有方法多半針對短時程、孤立的視覺異常，或依賴特定策略的信心訊號（logits、hidden states、不確定性 head）。

---

## 2. 相關研究

- **失敗偵測**：VLM 推理（AHA、Sentinel 的 VLM 部分、Code-as-Monitor、I-FailSense…）；ReDiffuser（RND 信心）；**FAIL-Detect**（序列 OOD + conformal 時變閾值）；**SAFE**（策略內部特徵 + 軌跡層級標籤）；**Gauge**（Cosmos 壓縮影片潛表徵 + conformal，分成功 / 已知失敗 / OOD）；Foundational World Models（預測不確定性）。
- **基礎世界模型**：影片生成式（Cosmos-Predict 2.5）與 JEPA 式（V-JEPA、V-JEPA 2 / 2-AC）。作者選 V-JEPA 2-AC，因為它在潛空間預測「給定動作後場景會如何變化」，正好能表達「觀測是否與策略意圖一致」。

---

## 3. 問題設定

- 長時程任務 = 需要多個子目標（pick、place、open、close…）的任務。
- 策略在重新規劃時刻 t 輸出 action chunk `A_t = (a_{t|t}, …, a_{t+H−1|t})`，執行前 H′ ≤ H 個。
- 只有**軌跡層級**標籤 y ∈ {0 成功, 1 失敗}，沒有失敗發生時間的標註。
- 學一個分數函數 `D_θ({(c_i, A_i)}_{i≤t}) = s_t ∈ [0,1]`，只用到 t 為止的觀測與「下一個要執行的 chunk」；`s_t ≥ δ_t` 即報警。

---

## 4. 方法

### 4.1 世界模型特徵擷取

- Backbone：**V-JEPA 2-AC**，encoder 用預訓練 `vjepa2-ac-vitg.pt`（ViT-Giant，**全程凍結**）；**動作條件 predictor 在每個 benchmark 的 rollout 上從頭訓練**（24 層、寬 1024、16 heads、frame-causal）。
- 觀測 context：8 幀不重疊滑動視窗，256×256、patch 16、tubelet 2 → 每幀 256 個 patch token。
- 兩種潛表徵（都對空間 patch 平均池化成 1408 維）：
  - 隱潛表徵 `z^h_t = Pool(f_φ(c_t))`：目前看到什麼；
  - **預測潛表徵** `z^p_t = Pool(g_ψ(z^h_t, A_t))`：世界模型預期在策略下一個 chunk 之後會看到什麼。
- 時間步 token：`u_t = W z^p_t + p_t`（p_t 為固定 sinusoidal 位置編碼）。主方法**只用 z^p**。
- Predictor 訓練沿用 V-JEPA 2-AC：teacher forcing + 2 步自回歸 rollout 的 L1 loss（在 LayerNorm 後的表徵上）；200 epochs、AdamW、cosine。LIBERO 用 1×H200，其他用 2×H200。

### 4.2 Causal 序列模型打分

- `s_t = D_θ(u_1, …, u_t)`，causal mask 確保只用到現在為止的資訊。
- 三種 detector（共用：輸入 1408、2 層、hidden 256、lr 1e-4、dropout 0.1、300 epochs）：MLP（逐步獨立）、LSTM、**causal Transformer**（pre-norm、4 heads、FFN 1024）。
- 每個時間步繼承整條軌跡的標籤，並加上 **early-detection weighting** 鼓勵在失敗之前或當下就給高分。

### 4.3 Functional Conformal Prediction 閾值

- 在成功的校準 rollout 上：時變平均 `μ_t`、時變離散度 `σ_t`；每條校準軌跡的非一致性分數 `R_i = sup_t (s^(i)_t − μ_t)/σ_t`；取 (1−α) 分位數 q̂。
- 閾值 `δ_t = μ_t + q̂ σ_t`；第一次 `s_t ≥ δ_t` 就報警。
- 在可交換性假設下，**成功 rollout 在任何時刻被誤報的機率 ≤ α**。
- α 從 {0.02, …, 0.90} 掃描，依 3-fold CV 的平衡準確度選定（各方法分別選）。

### 4.4 資料切分

- 3-fold CV；每輪剩下兩折再依 6:1:1 分成 detector 訓練 / 驗證 / 校準。
- **AC predictor 用所有非測試資料**訓練（含訓練、驗證、校準）。

---

## 5. 實驗設定

| Benchmark | 任務數 | 機器人 | 評估策略 | 平均步數 |
|---|---|---|---|---|
| **LIBERO-Long** | 10 | Franka | OpenVLA / π0-FAST（官方 checkpoint） | 253 |
| **ManiSkill-Long**（自建） | 4（每個 ≥ 8 個符號子目標，如疊 6 個方塊） | Franka | π0-FAST（自蒐資料微調） | 1,484 |
| **BEHAVIOR-1K** | 4（含導航） | R1Pro | 修改版 π0.5（2025 BEHAVIOR 冠軍解） | **8,557** |
| **真實機器人** | 4 | ReactorX-200 / Franka | ACT / π0.5 / SmolVLA / GR00T N1.5 | 1,175 |

![Fig.2 真實機器人設置](figs/Foresight/fig2.png)

*圖 2：左為 ReactorX-200 的三個桌面任務；右為 Franka 的撿三個玩具任務。*

- 每個 LIBERO 任務 50 條 rollout；BEHAVIOR-1K 每任務 100 條（刻意蒐集約 50 成功 / 50 失敗）；真實機器人每任務 40–44 條。
- **基線**：FAIL-Detect、SAFE-MLP / SAFE-LSTM、RND（後兩者與 FAIL-Detect 都改用 VLA 內部潛表徵）、Gauge（世界模型影片潛表徵 + conformal，只用成功模型）。
- **指標**：rollout 層級 ROC-AUC（取整條軌跡最大分數）與平衡準確度 BalAcc = ½(TPR + TNR)。

---

## 6. 結果

### 6.1 模擬（Table 2）

| 方法 | LIBERO-Long AUC / BalAcc | ManiSkill-Long AUC / BalAcc | BEHAVIOR-1K AUC / BalAcc |
|---|---|---|---|
| FAIL-Detect | 0.90 / 0.82 | 0.71 / 0.50 | 0.54 / 0.52 |
| SAFE-MLP | 0.52 / 0.50 | 0.61 / 0.53 | 0.50 / 0.50 |
| SAFE-LSTM | **0.91** / 0.88 | 0.82 / 0.74 | 0.72 / 0.64 |
| RND | 0.90 / 0.83 | 0.83 / 0.68 | 0.65 / 0.54 |
| Gauge | 0.88 / 0.81 | 0.80 / 0.77 | 0.61 / 0.60 |
| Foresight-MLP | 0.88 / 0.80 | 0.70 / 0.71 | 0.73 / 0.56 |
| Foresight-LSTM | 0.86 / 0.89 | 0.76 / 0.79 | 0.75 / 0.75 |
| **Foresight-Transformer** | 0.89 / **0.94** | **0.84** / **0.80** | **0.76** / **0.78** |

- 三個 benchmark 的 BalAcc 都最好；兩個長 benchmark 的 AUC 也最好。
- **時程越長優勢越大**：BEHAVIOR-1K 比最好的 baseline（SAFE-LSTM）BalAcc +0.14、AUC +0.04。
- 注意：LIBERO-Long 的 AUC 其實是 SAFE-LSTM（0.91）最高，Foresight 優勢主要在 BalAcc。

### 6.2 真實機器人（Table 3，ROC-AUC）

| 方法 | ReactorX / ACT | ReactorX / π0.5 | ReactorX / SmolVLA | Franka / GR00T N1.5 |
|---|---|---|---|---|
| FAIL-Detect | 0.85 | 0.64 | 0.71 | 0.88 |
| SAFE-MLP | 0.89 | 0.66 | 0.64 | 0.50 |
| SAFE-LSTM | 0.70 | 0.75 | 0.43 | 0.79 |
| RND | 0.86 | 0.78 | **0.82** | 0.64 |
| Foresight-MLP | 0.50 | 0.55 | 0.53 | 0.59 |
| Foresight-LSTM | 0.85 | 0.85 | 0.64 | 0.66 |
| **Foresight-Transformer** | **0.93** | **0.87** | 0.79 | **0.89** |

- 4 個設定中 3 個最好；SmolVLA 輸給 RND。
- **Foresight-MLP 在真實資料接近隨機（0.50–0.59）** → 需要序列模型，不能逐幀獨立分類。

### 6.3 跨策略泛化（Table 4）

| Benchmark | 訓練 | 測試 | AUC | BalAcc |
|---|---|---|---|---|
| LIBERO-Long | π0-FAST | OpenVLA | 0.64 | 0.90 |
| 真實 | π0.5 | ACT | 0.94 | 0.82 |
| 真實 | ACT | π0.5 | **0.56** | **0.52** |
| 真實 | SmolVLA | ACT | 0.92 | 0.73 |
| 真實 | π0.5 | SmolVLA | 0.67 | 0.62 |

- 遷移可行但**不對稱**：π0.5 → ACT 很好，ACT → π0.5 接近隨機。
- 作者解釋：π0.5 的 rollout 包含**自我恢復**行為（例如先抓香蕉再回頭抓獅子），只看過 ACT 式「錯過就失敗」軌跡的偵測器會把恢復誤判為失敗。→ 訓練策略要涵蓋目標策略的行為與失敗模式。

### 6.4 消融

**世界模型 backbone（LIBERO-Long，AUC）**

| 表徵 | MLP | LSTM | Transformer |
|---|---|---|---|
| Cosmos-Predict2.5-2B robot-AC（LoRA） | 0.85 | 0.85 | 0.84 |
| **V-JEPA 2-AC** | **0.88** | **0.86** | **0.89** |

→ JEPA 式潛空間預測優於擴散式影片生成；作者認為失敗偵測需要的是「可預測的部分」（機器人–物體狀態、動作造成的偏差），而不是像素細節。

**隱潛表徵 z^h vs. 預測潛表徵 z^p（AUC）**

| | z^h MLP | z^h LSTM | z^h Transformer | z^p MLP | z^p LSTM | z^p Transformer |
|---|---|---|---|---|---|---|
| LIBERO-Long | 0.77 | 0.83 | 0.85 | **0.88** | **0.86** | **0.89** |
| ManiSkill-Long | 0.74 | 0.78 | 0.81 | 0.70 | 0.76 | **0.83** |

→ 搭配 Transformer 時 z^p 一致較好，但 ManiSkill 的 MLP/LSTM 反而是 z^h 較好，**動作條件的優勢沒有想像中一面倒**。

### 6.5 執行時間（H200）

| 元件 | 參數 | 延遲 |
|---|---|---|
| 世界模型 encoder（ViT-G/16，8 幀） | 1,012M | 122.5 ms |
| 動作條件 predictor | 305M | 60.2 ms |
| Detector（Transformer） | 2.0M | 0.91 ms |
| **Foresight 總計** | **1,317M** | **≈183.6 ms** |
| SAFE-MLP / LSTM（只算 head） | 0.4M / 3.4M | 0.08 / 0.16 ms |
| RND / FAIL-Detect | 211M / 124M | 9.7 / 6.3 ms |

- 世界模型占 >99% 成本；但每個 chunk 邊界才查詢一次（π0-FAST 每 16 個控制步），183 ms 仍在預算內。

![Fig.9 LIBERO-Long 真陽性範例](figs/Foresight/fig9.png)

*圖 9（附錄）：LIBERO-Long Task 5「把書放進 caddy 後格」。機器人中途把書掉了，Foresight 在回合結束前報警（α = 0.02）。*

---

## 7. 結論與限制

**結論**：動作條件世界模型的預測潛表徵 + causal 偵測器 + FCP，只需軌跡層級標籤、不需策略內部狀態，就能在長時程任務上有效偵測失敗，尤其時程越長越有利。

**限制**：
1. 預訓練世界模型的**計算成本與延遲**很高（1.3B 參數、~183 ms），難以裝在機上，也不適合高反應性任務。
2. Conformal 保證依賴「校準分佈 = 部署分佈」。

---

## 個人筆記

- **需要失敗資料**：detector 用成敗標籤監督訓練（Table 6 標示「Uses failures for training? Yes」），這點和 FIPER、FAIL-Detect 不同；要比較時要分清楚。
- **它不是「預測 vs. 實際的殘差」**：Foresight 把預測潛表徵 z^p **本身**當特徵餵給分類器，沒有算 `z^p` 與下一個實際觀測的距離。這和 Adapt-or-Alarm 用「foresight 殘差」當警報訊號是不同機制——可以把 Foresight 當作「學習式讀出」的代表 baseline，而我們的殘差是「免訓練」訊號。
- **預測器是外掛的**：V-JEPA 2-AC 是另外訓練的世界模型，不是策略自己的 foresight。PATCH、FARM 也類似（FARM 例外是讀 VLA-JEPA 內部）。LiLa-WAM 的 foresight decoder 屬於策略內部，這是我們的差異點之一。
- **pooling 掉空間資訊**：z^p 是 256 個 patch 的平均，空間定位完全丟失；這也是 PATCH 強調 patch 級殘差的原因。
- 跨策略不對稱（ACT → π0.5 失敗）提醒：用 LiLa-WAM 單一模型的 rollout 校準的監控器，換模型時可能大幅失準。
- 評估協定可借用：rollout 層級 AUC（取 max）+ FCP 的 BalAcc；FCP 公式 `δ_t = μ_t + q̂ σ_t` 寫得很清楚，可以直接照抄實作。
