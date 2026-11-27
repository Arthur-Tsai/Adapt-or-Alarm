# ActProbe：用於生成式機器人策略早期失敗偵測的動作空間探針

> **原標題**：ActProbe: Action-Space Probe for Early Failure Detection of Generative Robot Policies
> **作者**：Bingjia Huang\*, Xiangyu Li\*, Xiang Wang, Liang Mi, Zixu Hao, Weijun Wang, Hao Wu, Kun Li, Yunxin Liu, Ting Cao‡（\*同等貢獻，‡通訊作者）
> **單位**：清華大學智能產業研究院（AIR）、電子科技大學、南京大學
> **來源**：arXiv:2606.08508v1 [cs.RO]，2026/06/07（正文 13 頁＋附錄，共 24 頁）
> **專案 / 程式碼**：https://air-embodied-brain.github.io/actprobe 、 https://github.com/air-embodied-brain/actprobe

---

## 一句話總結

**只看策略輸出的 action chunk，就能提早預測失敗。**

做法分三步：

1. 每次策略輸出新的 action chunk 時，算兩個純量：
   - **TCE**：相鄰兩個 chunk「重疊部分」的 MSE，用來看策略有沒有一直改計畫
   - **ACM**：當前 chunk 的 L2 範數，用來看動作有多大
2. 把這兩個數字丟進一個約 **24K 參數**、以任務語言為條件的 **LSTM–MLP 探針**，輸出這一步的失敗機率。
3. 機率的歷史最大值超過閾值 τ 就報警。

**優點**：不需白箱存取模型內部，不需重複取樣，也不看觀測影像。

**成果**：F1–時效 Pareto 前緣平均 hypervolume **+12.7%**；未見任務的早期 ROC-AUC 領先 **+9.0%**；RL 微調少用 **2.9 倍**環境互動。

---

## 名詞速查

| 名詞 | 白話說明 |
|---|---|
| **Action chunk** | 策略一次 forward 輸出的「一整段未來動作」（長度 H），不是只輸出一步 |
| **H / s** | H：chunk 長度；s：執行幾步後重新推論。相鄰 chunk 會重疊 H − s 步 |
| **白箱 / 黑箱** | 白箱需要讀模型內部的 hidden states；黑箱只看輸入與輸出 |
| **TCE** | Temporal Consistency Error，前後兩次推論對「同一段未來」的預測差多少 |
| **ACM** | Action Chunk Magnitude，當前 chunk 攤平成向量後的長度 |
| **Seen / Unseen** | 測試任務是否出現在訓練資料中；Unseen 測的是泛化能力 |
| **T-det** | 首次報警時間，以 episode 長度正規化到 0–1，越小越早 |
| **q = 0.25 AUC** | 只用每條 rollout 前 25% 時間內的最高分數算 ROC-AUC，衡量「早期」的區分能力 |
| **Hypervolume** | F1–T-det 曲線往左上「支配」的面積，同時反映準確與及時 |
| **α（顯著水準）** | 允許成功 rollout 被誤報的機率上限，越大越積極報警 |
| **Conformal calibration** | 用成功 rollout 的分數分位數設定閾值，提供誤報率的統計保證 |

---

## 摘要（翻譯）

生成式機器人策略在部署時會無預警失敗：可能在關鍵時刻猶豫、偏離任務，或做出無法挽回的動作。現有的線上失敗偵測器有兩個問題：有些需要**白箱存取**策略內部；有些則依賴**重複取樣與觀測端訊號**，增加執行時開銷。

作者的實證分析發現，**策略輸出的 action chunk 本身就帶有強烈的失敗預測訊號**。

基於這個觀察，作者提出 **ActProbe**，一個輕量、只看動作空間的偵測器。它使用兩個單次 forward 就能取得的訊號：

- 相鄰 action chunk 之間的**時間一致性誤差（TCE）**
- 當前 chunk 的**動作量值（ACM）**

ActProbe 用**任務條件化的 LSTM–MLP** 把這兩個訊號轉成每一步的失敗機率。

實驗結果：

- 能在失敗「肉眼可辨」之前發出警報。
- F1–時效 Pareto 前緣比內部特徵與外部特徵基線平均高 **+12.7% hypervolume**。
- 未見任務的早期偵測 ROC-AUC 領先 **+9.0%**。
- 能遷移到真實機器人的未見抓取任務。
- 在 RL 微調（PPO）中以**少 2.9 倍的環境互動**達到相同成效。

![Fig.1 ActProbe 總覽](figs/ActProbe/fig1.png)

*圖 1：ActProbe 總覽。*

> **看圖重點**
> - **左半（訓練）**：收集多條 rollout，把整條 episode 的成敗標籤（成功 y=0、失敗 y=1）貼到每一個時間步上。從 action chunks 算出 Consistency（TCE）與 Magnitude（ACM），送進 LSTM → MLP；任務語言（如「Pick up the bell pepper」）只在一開始餵給 LSTM。
> - **右半（部署）**：GR00T 執行「把甜椒從微波爐拿到檯面」的任務。
>   - ① **約第 2 秒（Step 9）**：ActProbe（藍線）分數衝到接近 1，因為偵測到動作抖動（jerky motion）。
>   - ② **約第 12 秒（Step 61）**：甜椒掉落，肉眼才看得出失敗（紫色虛線）。
>   - ③ **約第 13 秒（Step 66）**：SAFE-LSTM（橘線）的分數緩慢爬升，直到失敗**之後**才超過閾值。
> - **結論**：ActProbe 比肉眼可辨的失敗**早了約 10 秒**，SAFE 則是事後才報警。

---

## 1. 研究動機

### 1.1 問題背景

- 生成式策略包含：
  - **VLA**：OpenVLA、π0、π0.5、GR00T 等
  - **WAM**（World-Action Model）：同時預測未來畫面與動作
- 這些策略部署時仍會無預警失敗，常見三種表現：
  1. **猶豫**：關鍵時刻來回改變主意
  2. **偏離任務**：慢慢走向錯誤目標
  3. **不可逆動作**：例如把物體弄掉
- 因此需要**失敗偵測器**，而且要**夠早**，才來得及觸發 fallback 或請人類介入。

### 1.2 現有偵測器的兩大類

| 類別 | 代表方法 | 看什麼 | 問題 |
|---|---|---|---|
| **(a) 內部特徵法**（白箱） | SAFE、SAFE-TDQC、Cosine k-NN | 策略的 hidden states | ① 閉源模型拿不到內部狀態<br>② hidden states 同時編碼「場景長相」與「策略行為」，探針容易**記住場景**，因而過擬合已見任務，在未見任務上退化 |
| **(b) 外部特徵法**（黑箱） | STAC、FIPER、LogpZO | 視覺觀測＋輸出動作 | 通常要加上**觀測端特徵**或**重複取樣**，增加執行開銷；而先前研究 [23] 已指出視覺特徵的貢獻其實不大 |

### 1.3 核心問題與答案

> **問**：生成式策略輸出的 action chunk 本身，是否就足以做早期失敗偵測？
>
> **答**：可以。作者因此提出**第一個純動作空間偵測器**：不融合觀測、不重複取樣、不存取內部。

### 1.4 貢獻

1. **探針特徵設計**：證明單次 forward 的兩個動作空間訊號（TCE、ACM）就夠用。這同時避開內部特徵在未見任務上的過擬合，以及觀測或重複取樣方法的執行開銷。
2. **探針模型設計**：輕量的 bridged LSTM–MLP 加上任務嵌入條件，同時學習「瞬間異常」與「長期累積的行為漂移」。
3. **實作與評估**：涵蓋 5 種策略–環境組合；hypervolume +12.7%，未見任務早期 ROC-AUC（q=0.25）+9.0%。
4. **應用**：真實機器人零樣本部署；RL 微調（PPO，LIBERO-Object）少用 2.9 倍互動。

---

## 2. 相關研究

### 2.1 生成式策略與 Action Chunking

- **早期自回歸策略**（RT-1/2、OpenVLA）一次輸出一個動作 token。
- **擴散 / flow 架構**（π0、GR00T、Diffusion Policy）一次 forward 輸出長度為 H 的 action chunk，每 s 步（s ≤ H）重新推論一次。
- 因此**相鄰兩個 chunk 會有 H − s 步重疊**：同一段未來時間被預測了兩次。這正是 TCE 的來源。

```
決策步 t−s:  [a(t−s) ... a(t−1) | a(t) a(t+1) ... a(t+H−s−1)]
                 已執行的 s 步    └──────── 重疊區 H−s 步 ────────┘
決策步 t:                        [a(t) a(t+1) ... a(t+H−s−1) | ... a(t+H−1)]
```

- ActProbe 用**最後一個 chunk** 算 ACM，用**最後兩個 chunk 的重疊段**算 TCE。

### 2.2 內部特徵偵測器（白箱）

- 概念類似 LLM 研究中「模型內部表徵知道自己會不會答對」。
- 簡單的特徵空間統計量（Mahalanobis 距離、k-NN）就有一定效果。
- **SAFE / SAFE-TDQC** 在 hidden states 上訓練 LSTM 或 MLP 探針，是目前白箱方法的 SOTA。
- 缺點：需要白箱存取，而且跨任務遷移能力有限。

### 2.3 外部特徵偵測器（黑箱）

| 方法 | 動作端訊號 | 額外元件 |
|---|---|---|
| STAC | chunk 之間的時間一致性 | VLM 判斷任務進度 |
| FIPER | 重複取樣 B 個 chunk 算熵 | 觀測嵌入的 RND 分數 |
| Diff-DAgger 等 | 擴散去噪的變異量 | 需要多次取樣 |
| LogpZO | 在學到的嵌入上擬合 OOD 密度 | — |
| VLM 驗證器（AHA 等） | — | 用 VLM 直接判斷成敗 |

---

## 3. 方法

### 3.1 動作空間訊號

在決策步 t，策略根據觀測 $o_t$（語言、影像、本體感知）取樣一個 action chunk：

$$a_t \sim \pi(\cdot\mid o_t),\qquad a_t := (a_{t|t},\ a_{t+1|t},\ \dots,\ a_{t+H-1|t})$$

- $a_{t+i|t} \in \mathbb{R}^{D_a}$：在決策步 t 對「物理時間 t+i」的動作預測，$D_a$ 是動作維度。
- 執行前 s 個動作後重新推論。
- 自回歸策略（如 OpenVLA）是 **H = s = 1** 的退化情況。

#### ① 時間一致性誤差（TCE）

比較前一個 chunk $a_{t-s}$ 與當前 chunk $a_t$ 在**重疊時間段**的預測差異：

$$\mathrm{TCE}_t = \frac{1}{(H-s)\,D_a}\sum_{i=0}^{H-s-1}\big\|a_{t+i|t-s} - a_{t+i|t}\big\|_2^2$$

- **白話**：上一次推論說「接下來要這樣走」，這一次推論對同一段時間又給了不同答案；差越多，TCE 越大。
- **意義**：TCE 持續偏大，代表策略**不斷改寫近期計畫**、無法收斂到穩定軌跡，對應「猶豫」或「抖動」。
- **與重複取樣的關係**：STAC、FIPER 刻意對同一觀測取樣多次來誘發不一致；TCE 直接利用相鄰兩次推論的自然重疊，是**不增加計算量的替代品**。
- **自回歸策略**沒有重疊，退化為相鄰單步動作差：$\mathrm{TCE}_t = \|a_t - a_{t-1}\|_2^2 / D_a$。

#### ② 動作 chunk 量值（ACM）

把當前 chunk 攤平成一個長向量，取 L2 範數：

$$\mathrm{ACM}_t = \|a_t\|_2 = \sqrt{\sum_{i=0}^{H-1}\|a_{t+i|t}\|_2^2}$$

- **白話**：策略這一步「打算動多大」。
- **意義**：正常任務進展時動作通常**小而平滑**，失敗前常出現**過大的修正**。
- **理論依據**：運動控制的經典研究（Flash & Hogan 1985 的 minimum-jerk 模型）顯示，有目的的動作會最小化以量值為基礎的平滑度準則。

![Fig.2 動作空間訊號](figs/ActProbe/fig2.png)

*圖 2：動作空間訊號能區分成功與失敗，ActProbe 的偵測範圍涵蓋現有方法。*

> **看圖重點**
> - **左上（ACM）**：成功 episode（藍）的 ACM 在約 0.2–0.3 之間平緩變化；失敗 episode（紅）在第 9 步後**劇烈上下震盪**，一度掉到接近 0，之後又跳回高點。
> - **左下（TCE）**：成功 episode 的 TCE 幾乎貼著 0；失敗 episode 從第 9 步起持續出現尖峰。
> - **綠色虛線**：ActProbe 在第 9 步報警，與兩個訊號開始發散的時間點吻合。
> - **右（Venn 圖，π0.5+RoboCasa）**：每個點是一條失敗 episode。
>   - 「Ours」的圈幾乎包住 RND-OE（FIPER 的觀測嵌入偵測器）與 SAFE-MLP 的交集。
>   - 左下方還有大量**只有 ActProbe 抓到**的點。
>   - 下方空心點是三種方法**都沒抓到**的失敗。
> - **注意**：圖中失敗的 ACM 主要是「**不穩定**」（忽大忽小），而不只是「變大」。比起文字說的「過大修正」，更準確的解讀是 **ACM 的波動**才是訊號。

### 3.2 模型架構：Bridged LSTM–MLP

#### 輸入（每一步只有 3 維）

$$x_t = [\tilde f_t;\ \tau_t],\qquad f_t = (\mathrm{TCE}_t, \mathrm{ACM}_t),\qquad \tau_t = \frac{t}{T-1}$$

- $\tilde f_t$：z-score 標準化後的 TCE、ACM
- $\tau_t$：正規化時間（0 到 1），T 是 episode timeout（以 chunk 步數計）

#### 前向計算

$$(h_t, c_t) = \mathrm{LSTM}(x_t,\ h_{t-1},\ c_{t-1})$$
$$p_t = \sigma\big(\mathrm{MLP}([h_t;\ x_t])\big)$$

#### 兩條路徑的分工

| 路徑 | 看到什麼 | 擅長抓的失敗 |
|---|---|---|
| **LSTM**（$h_t$） | 從 episode 開始到現在的歷史 | **漸進漂移**：TCE / ACM 慢慢變差 |
| **Bridge**（skip connection，把 $x_t$ 直接接到 MLP） | 當下這一步的原始數值 | **突發異常**：某一步突然暴衝 |

只用 LSTM 時，單步尖峰可能被長期記憶「平均掉」；加上 bridge 後，MLP 能同時看到兩者。

#### 詳細規格（附錄 A）

| 元件 | 設定 |
|---|---|
| LSTM | 單層，input 3 → hidden 32，輸出 dropout 0.4 |
| MLP head | Linear(35→16) → ReLU → Linear(16→8) → ReLU → Linear(8→1) → Sigmoid（35 = 32 + 3） |
| 參數量 | 約 **24K** |
| 推論延遲 | 每次呼叫約 **3 ms** |

### 3.3 任務標籤條件化（Task-label conditioning）

- 任務指令 ℓ（例如「Pick up the bell pepper」）用**凍結的 Qwen3-Embedding 0.6B** 離線編碼一次，得到 1024 維向量。
- 投影路徑：
  ```
  1024 維 ─Linear+ReLU→ 16 維瓶頸 ─┬─Linear→ h₀（32 維）
                                    └─Linear→ c₀（32 維）
  ```
  即 $(h_0, c_0) = \mathrm{LangProj}(\ell)$
- **關鍵設計**：語言**只用來初始化 LSTM 的初始狀態**，不在每一步串接到輸入。
  - 每步輸入維持 3 維，模型很小。
  - 迫使探針學「**依任務調整 TCE / ACM 的正常範圍**」（例如倒咖啡本來就動作小，開門本來就動作大），而不是死背任務特定的樣式。

### 3.4 訓練

- **頻率**：以 action chunk 頻率運作，每產生一個新 chunk 就形成一筆輸入。
- **標籤**：把整條 rollout 的成敗**廣播到每個 chunk 步**（失敗 episode 每步 y=1，成功 episode 每步 y=0）。
- **Loss**：對有效（非 padding）步取平均的 BCE

$$\mathcal{L} = -\frac{1}{\sum_i T_i}\sum_i\sum_{t=1}^{T_i}\Big[y_i\log s_{i,t} + (1-y_i)\log(1-s_{i,t})\Big]$$

- **最佳化**：AdamW（lr 1e-3、weight decay 1e-4）、cosine annealing 400 epochs、梯度裁剪 1.0、batch 64；每 5 epochs 檢查 val ROC-AUC，連續 50 epochs 沒進步就 early stop。
- **資料切分**：
  - **Seen 協定**：每個任務內依成敗分層，切 70 / 15 / 15（train / val / test）。
  - **Unseen 協定**：train / val 只來自已見任務，held-out 任務的所有 episode 都當 test。
- 結果取 3 個 seed（0, 1, 2）的平均。

### 3.5 部署：報警規則與閾值校準

1. 每個新 chunk 算出 $p_t$，維護**目前為止的最大值** $\max_{t' \le t} p_{t'}$。
2. 最大值超過 τ 就報警（只升不降，一旦報警就維持）。
3. **τ 怎麼來**：用 **split conformal calibration**，在 n 條 held-out **成功** rollout 的最大分數 $\{S_i\}$ 上取分位數：

$$\tau = q_{\lceil (n+1)(1-\alpha)\rceil / n}\big(\{S_i\}_{i\in\text{val, succ}}\big)$$

- **白話**：把閾值設在「成功 rollout 最高分數」的 (1−α) 分位。在可交換性假設下，**成功 rollout 被誤報的機率不超過 α**。
- 預設 **α = 0.15**；α 越大，閾值越低，報警越積極。
- **與 SAFE 的差異**：SAFE 使用**隨時間變化**的 functional conformal band；ActProbe 只用**一個常數閾值**，更簡單，也更容易跨任務部署。

---

## 4. 實驗

### 4.1 設定

#### Benchmarks：5 種策略–環境組合

| 代號 | 策略 | 環境 | 動作型態 | Seen 任務 | Unseen 任務 |
|---|---|---|---|---|---|
| π0+LIBERO | π0 | LIBERO-10（長時程桌面操作） | Chunk | 10 | 3 |
| OpenVLA+LIBERO | OpenVLA | LIBERO-10 | 自回歸（AR） | 10 | 3 |
| GR00T+RoboCasa_S | GR00T | RoboCasa 單階段 | Chunk | 24 | 7 |
| π0.5+RoboCasa_S | π0.5 | RoboCasa 單階段 | Chunk | 24 | 7 |
| π0.5+RoboCasa_L | π0.5 | RoboCasa 多階段 | Chunk | 5 | —（只測 Seen） |

- RoboCasa_L 的 5 個複合任務：補貨食品櫃、排列蔬菜、浸泡鍋具、微波解凍、泡咖啡。
- 每個任務最多 50 條 rollout，所有方法共用完全相同的資料切分。

#### 基線

| 類型 | 方法 | 說明 |
|---|---|---|
| 白箱 | Cosine k-NN | 非參數方法：當前 hidden state 與訓練記憶庫的 cosine 相似度 |
| 白箱 | SAFE-LSTM / SAFE-MLP | 在 hidden states 上訓練 LSTM / MLP 探針（白箱 SOTA） |
| 白箱 | SAFE-*-TDQC | 輸入與骨幹同 SAFE，監督訊號改用 temporal-difference 校準目標 |
| 黑箱 | LogpZO | 每個任務擬合動作序列密度，log-prob 掉出校準分布就報警 |
| 黑箱 | STAC-Single | 只用原生 chunk 的重疊區不一致性（不重複取樣、不用 VLM）；不適用 OpenVLA |
| 黑箱 | FIPER | 需要重複取樣，只出現在消融實驗 |

#### 指標

- **(a) F1 vs. T-det 曲線 → Hypervolume**
  - α 從 0.02 掃到 0.95，每個 α 得到一組（F1、平均首次報警時間 T-det），連成一條曲線。
  - 以參考點（T-det = 1、F1 = 0）計算曲線支配的面積，即 **hypervolume**；越大代表越準又越早。
- **(b) 早期 ROC-AUC（q = 0.25）**
  - 只看每條 rollout **前 25% 時間**的最高分數，計算區分成敗的 ROC-AUC。
  - 不需設閾值，純粹衡量**訊號品質**。

### 4.2 端到端比較

![Fig.3 F1 vs. 偵測時間](figs/ActProbe/fig3.png)

*圖 3：各基準與協定下的 F1 vs. 平均偵測時間（越靠左上越好）。*

> **看圖重點**
> - **怎麼讀**：橫軸是報警時間（越左越早），縱軸是 F1（越上越準）。每條線由不同 α 的點連成。
> - **綠色粗線 = ActProbe**；紅色系 = 黑箱基線；藍色系 = 白箱（SAFE 家族）。
> - **最明顯的優勢**出現在 GR00T+RoboCasa_S（Seen / Unseen）與 OpenVLA+LIBERO（Seen / Unseen）：綠線在 T-det < 0.2 時 F1 就達到 0.9 以上，其他方法要到 0.4–0.8 才達到較低的 F1。
> - **優勢較小**的是 π0+LIBERO（Seen）與 π0.5+RoboCasa_L：綠線與 SAFE 曲線幾乎重疊。
> - **曲線右端下滑**：α 越大、報警越積極，成功 rollout 也被誤報，F1 因此下降。

**早期偵測 ROC-AUC（q = 0.25，%，3 seeds 平均；粗體 = 各欄最佳）**

| 方法 | π0+LIBERO<br>Seen | <br>Unseen | OpenVLA+LIBERO<br>Seen | <br>Unseen | GR00T+RoboCasa_S<br>Seen | <br>Unseen | π0.5+RoboCasa_S<br>Seen | <br>Unseen | π0.5+RoboCasa_L<br>Seen |
|---|---|---|---|---|---|---|---|---|---|
| Cosine k-NN | 68.9 | 57.2 | 72.1 | 42.0 | 65.5 | 70.3 | 56.3 | 44.4 | 71.1 |
| LogpZO | 73.1 | 58.3 | 57.7 | 52.6 | 68.6 | 65.5 | 70.7 | 67.2 | 73.8 |
| STAC-Single | 65.3 | 65.2 | — | — | 73.6 | 73.8 | 62.3 | 66.0 | 77.7 |
| SAFE-LSTM | 78.2 | 59.2 | 75.7 | 55.9 | 70.9 | 61.3 | **74.9** | 73.1 | 80.9 |
| SAFE-MLP | 77.3 | 58.9 | **80.9** | 67.9 | 74.2 | 61.5 | 73.7 | 71.0 | 74.7 |
| SAFE-LSTM-TDQC | 79.6 | 62.8 | 67.5 | 57.6 | 74.2 | 65.9 | 73.9 | 62.4 | 76.1 |
| SAFE-MLP-TDQC | 76.6 | 60.7 | 65.7 | 52.8 | 71.3 | 64.7 | 74.8 | 70.4 | 73.7 |
| **ActProbe** | **80.1** | **71.4** | 76.3 | **73.8** | **77.4** | **76.3** | 70.0 | **73.8** | **82.7** |

**怎麼解讀**：

- ActProbe 在 9 個 split 中拿下 **7 個第一**。9 個 split 平均 **75.8%**，比最強基線 SAFE-MLP 高 **+4.6%**。
- **Unseen 任務上差距擴大到 +9.0%**，所有 Unseen 欄都是 ActProbe 最佳。
- **白箱方法一到 Unseen 就大幅下滑**，例如：
  - Cosine k-NN（OpenVLA）：72.1 → **42.0**（低於隨機）
  - SAFE-LSTM（π0）：78.2 → 59.2

  這印證了「hidden states 會記住場景、過擬合已見任務」的論點。
- **ActProbe 輸掉的兩欄**都是 Seen：OpenVLA Seen（輸 SAFE-MLP 4.6）與 π0.5+RoboCasa_S Seen（輸 SAFE-LSTM 4.9）。在已見任務、資料有限時，白箱探針仍有優勢；ActProbe 的強項在**泛化**。

### 4.3 消融：TCE 怎麼算？架構需要 LSTM 嗎？

**變數 1：訊號來源**
- **native overlap**：相鄰 chunk 的自然重疊（ActProbe 的做法）
- **K-resample**：對同一觀測重複取樣 K 個 chunk（STAC、FIPER 的做法）

**變數 2：距離度量**
- **MSE**：ActProbe 的做法
- **MMD**：STAC 使用
- **ACE**：FIPER 使用

**π0.5+RoboCasa，q = 0.25 ROC-AUC（%）**

| 變體 | Seen ACE | Seen MMD | Seen MSE | Unseen ACE | Unseen MMD | Unseen MSE |
|---|---|---|---|---|---|---|
| K-resample（不學習，直接用距離當分數） | 58.7 | 56.7 | 61.1 | 60.8 | 52.3 | 68.4 |
| K-resample + MLP | 63.0 | 61.7 | 62.5 | 60.6 | 57.5 | 68.2 |
| overlap + MLP | 60.1 | 64.9 | 64.3 | 60.7 | 62.3 | 70.5 |
| overlap + LSTM | 59.2 | 63.9 | 68.1 | 59.8 | 63.3 | 69.6 |
| **ActProbe**（overlap + bridged LSTM–MLP） | 60.7 | **67.6** | **69.7** | 62.7 | **66.3** | **72.1** |
| FIPER（重現） | 67.0 | — | — | 71.0 | — | — |

**三個結論**：

1. **MSE 最好**：所有變體在 Unseen 上都是 MSE 欄最高。MSE 保留了更多動作空間的狀態資訊，ACE / MMD 這類分布距離反而損失細節。
2. **自然重疊比重複取樣好**：overlap 系列勝過 K-resample 系列，而且**不用額外 forward**。需要重複取樣的 FIPER（67.0 / 71.0）也低於 ActProbe（69.7 / 72.1）。
3. **Bridged LSTM–MLP 最好**：從 overlap+MLP → overlap+LSTM → ActProbe，在 MSE-Seen 上逐步提升，總共 **+5.4%**。LSTM 負責累積證據，bridge 保留對當下 chunk 的敏感度。

> 小提醒：ACE 欄位中 FIPER（67.0）高於 ActProbe 的 ACE 版本（60.7）。但 ActProbe 實際採用的是 MSE，比較時應看 MSE 欄。

### 4.4 跨任務 / 跨策略遷移

#### (a) 跨類別遷移

設定為 GR00T+RoboCasa：每一列是**訓練類別**，每一欄是**未見的測試類別**；斜體對角線為 Seen 協定，粗體為各欄最佳的非對角線格。

| 訓練↓ / 測試→ | PnP | Turn | Open | Coffee | Close |
|---|---|---|---|---|---|
| PnP（取放） | *72.5* | 54.5 | **70.0** | 62.6 | 53.7 |
| Turn（開關家電） | 53.3 | *81.3* | 61.8 | **71.2** | **62.4** |
| Open（開門 / 抽屜） | **65.8** | **72.1** | *82.9* | 58.1 | 58.9 |
| Coffee | 62.4 | 66.0 | 46.7 | *82.3* | 58.5 |
| Close（關門 / 抽屜） | 61.4 | 70.3 | 38.9 | 58.9 | *64.9* |
| *SAFE-MLP（參考）* | 68.5 | 72.5 | 70.4 | 77.4 | 39.6 |

- **行為豐富的類別遷移最好**：PnP、Turn、Open 包辦全部 5 個欄最佳。作者認為這些任務的操作多樣且精細，讓探針見過更多種失敗模式。
- **Coffee、Close 當訓練來源時遷移較差**：例如 Close → Open 只有 38.9，可能因為動作模式較單一。

#### (b) 少量任務就能泛化

![Fig.4 PnP 任務逐步加入](figs/ActProbe/fig4.png)

*圖 4：逐步加入 PnP 訓練任務時，五個未見測試任務的 AUC 變化。*

> **看圖重點**
> - **橫軸**：依序把 PnP 子任務加進訓練集（Stove → Sink → Micro → … → Cab\*），每次 50 episodes，**累加**。
> - **五條線**：五個測試任務，各代表一個類別（PnP:Cab、Turn:OffMic、Open:Double、Coffee:Press、Close:Double）。
> - **紅色 Cab\***：同時也是 PnP 測試任務的目標，所以最後一步不再算 unseen。
> - **左（GR00T）**：前 4 個任務時 AUC 大多在 40–70%；加入 **CSink** 後明顯跳升，Turn 與 Close 達到約 100%。說明關鍵在於看過「**夠多樣**」的任務，而不只是任務數量。
> - **右（π0.5）**：只加入 2 個任務（Stove + Sink）就跳到 85–100%。但 Turn:OffMic（紅）中途掉到約 62%，曲線不完全單調。
> - **整體**：完整 PnP 課程後，GR00T 與 π0.5 的平均 AUC 達 **0.86**。

#### (c) 語言嵌入替換：語言條件真的有用嗎？

設定為 GR00T+RoboCasa。每一列用該類別訓練的模型，在**測試時**把任務嵌入換掉：

| 類別 | SAFE-MLP | 不給語言 | 正確嵌入 | 同類別他任務 | 跨類別 |
|---|---|---|---|---|---|
| PnP | 68.5 | 61.2 | **72.5** | 68.9 | 59.2 |
| Turn | 72.5 | 77.5 | 81.3 | **81.6** | 70.9 |
| Open | 70.4 | 70.6 | **83.0** | 78.2 | 49.1 |
| Coffee | 77.4 | 62.8 | **82.3** | 75.2 | 40.0 |
| Close | 39.6 | 64.4 | 64.9 | **73.3** | 64.9 |

- **正確嵌入 > 不給語言**：所有類別都成立，證明語言條件確實有用。
- **同類別嵌入也夠用**：仍在 4/5 個類別勝過 SAFE-MLP（Close 最多 +33.7%），表示**語意相近**就足夠。
- **給錯語言比不給更糟**：跨類別嵌入在 Open（49.1）、Coffee（40.0）上崩跌，低於不給語言的結果。語言會改變模型對「正常範圍」的判斷，給錯就會誤導。
- **結論**：ActProbe 的泛化**同時依賴動作空間的失敗模式與語言語意**。

#### (d) 零樣本跨策略遷移

把 **GR00T 上訓練的 ActProbe** 直接用在 **π0.5+RoboCasa**，完全不重訓：

| 類別 | PnP | Turn | Open | Coffee | Close | Multi |
|---|---|---|---|---|---|---|
| q=0.25 AUC（%） | 67.1 | 60.9 | 59.5 | 58.1 | 69.8 | 70.2 |

- 全部高於隨機（50%），說明 TCE / ACM 捕捉到的是某種**與策略無關的失敗特徵**。
- 不過數值明顯低於同策略訓練的結果（約 74–83%），跨策略仍有落差。

### 4.5 資料擴展

![Fig.5 資料擴展](figs/ActProbe/fig5.png)

*圖 5：每個任務的訓練 episode 從 50 增加到 200 時的 F1 vs. 偵測時間。*

> **看圖重點**
> - **藍色實線 = ActProbe**，**紅色虛線 = SAFE-MLP**；顏色越深代表訓練資料越多（50 → 200 episodes）。
> - **左（π0+LIBERO）**：ActProbe 從 50 ep（淺藍，F1 約 0.6–0.75）到 200 ep（深藍，F1 約 0.95、T-det < 0.25），**整條曲線大幅往左上移**；SAFE-MLP 四條虛線擠在一起，幾乎沒有進步。
> - **右（GR00T+RoboCasa_S）**：ActProbe 的報警時間集中在 0–0.3；SAFE-MLP 的曲線全部落在 T-det > 0.35，**報警明顯較晚**，加資料也沒有改變。
> - **結論**：ActProbe 的資料效益（scaling）遠勝 SAFE-MLP。

**作者的解釋**：

- **SAFE-MLP**：多出來的資料主要在微調 hidden-state 空間中**既有的決策邊界**，邊際效益低。
- **ActProbe**：每多一條 rollout，就能萃取**更細的動作空間失敗訊號**，前緣持續外推。

因此需要更高精度時，ActProbe 是更有潛力的選擇。

### 4.6 應用

![Fig.6 真實部署與 RL 加速](figs/ActProbe/fig6.png)

*圖 6：(a) 真實機器人設置（Unitree G1-D 人形機器人與桌面工作區）；(b) LIBERO-Object（salad dressing）上 PPO 的訓練成功率 vs. 累積環境步數（3 seeds，陰影為標準差）。*

#### (a) 零樣本 Sim-to-Real

- **設定**：用 GR00T+RoboCasa 訓練的探針，搭配同一個 GR00T 策略，部署到 **Unitree G1-D 雙臂人形機器人**。
  - 模擬器是 Franka 單臂，**具身形態完全不同**。
  - **完全沒用真實資料**做訓練或閾值校準（α = 0.15，閾值全在 RoboCasa 上決定）。
- **任務**：兩個未見過的抓取任務，各 12 次 trial，物體位置每次隨機。
  - Pick Yellow Pear：抓黃梨放進小盤子。
  - Pick Milk Carton：抓牛奶盒放進小盤子。
- **評估方式**：線上只跑策略並記錄 action chunks，事後**離線重播**給各偵測器判斷。
- **「正確」的定義**：成功時沒報警，或失敗時有報警。

| 任務（各 12 次） | ActProbe | STAC-Single | SAFE-MLP |
|---|---|---|---|
| Pick Yellow Pear | **6/12** | 0/12 | 2/12 |
| Pick Milk Carton | **5/12** | 1/12 | 3/12 |

> 註：圖 6(a) 桌上放的是香蕉與盤子，應是示意的工作區配置，與表中兩個任務的物體不同。

#### (b) 加速 RL 微調

- **設定**：在 RLinf 框架中用 **PPO** 微調 GR00T，任務為 LIBERO-Object 的 salad dressing；**稀疏獎勵**，只在任務完成時給一次。
- **三種 rollout 排程**（總環境互動預算相同）：

| 排程 | 行為 | 圖中顏色 |
|---|---|---|
| ① baseline（預設 RLinf） | 提早成功的環境要**閒置**到固定 horizon 才開新局，形成浪費 | 紅 |
| ② + autoreset | 成功後**立刻**開新局 | 藍 |
| ③ + ActProbe | 再加上：ActProbe 判定為高信心失敗就**提前終止**，把省下的步數拿去開新局 | 綠 |

> **看圖重點（圖 6b）**
> - **橫軸**是累積環境步數（對數尺度），**縱軸**是訓練成功率。
> - **綠線（+ActProbe）** 在約 128K 步就衝到約 85–90%；紅線（baseline）同時間還在 50–60%，甚至先下降。
> - **綠色虛線**附近，ActProbe 已達到 baseline 最終的平台成功率；baseline 要到約 2K 步才達到，因此為 **2.9 倍**的差距。
> - 最終成功率三者相近（約 95%），代表**提前截斷不損害最終表現**。

- **為什麼有效**：獎勵只在最後一步給，一條「注定失敗」的 rollout 跑到 timeout 也拿不到任何獎勵。提早截斷幾乎不損失學習訊號，省下的互動可以收集更多有資訊量的新 rollout。
- **線上共同訓練細節（附錄 G）**：
  - 偵測器**每個 PPO step 從頭重訓**（50 epochs），以追上不斷進步的策略；在**背景執行緒**執行，不阻塞 PPO。
  - **訓練資料** = 最近 on-policy episodes 的滑動緩衝區（容量 400）∪ 固定的 **200 條 SFT rollouts**。後者確保策略變強、失敗變少時仍有足夠失敗樣本。
  - **閾值**每步重新校準為「當前成功分數的第 95 百分位 + 0.02」。
  - 前 2 步只做 warmup（只打分、不截斷）；最早在第 10 個 chunk 後才允許截斷。

---

## 5. 附錄補充

### 5.1 加入更多物理特徵反而有害（附錄 C.1）

在 TCE + ACM 之外加入**末端執行器狀態**（位置 x, y, z 與速度 vx, vy, vz）：

| 基準 | Seen q=0.25（原本 → 加 EEF） | Unseen q=0.25（原本 → 加 EEF） |
|---|---|---|
| π0+LIBERO | 79.5 → 79.9 | 74.7 → 74.7 |
| OpenVLA+LIBERO | 76.5 → 73.5 | 73.0 → **62.6** ↓ |
| GR00T+RoboCasa | 76.9 → 77.2 | 73.3 → **68.9** ↓ |

- Seen：差異不大，互有勝負。
- **Unseen：明顯下降**。位置等狀態特徵帶有「場景 / 任務特定」的資訊，與白箱 hidden states 的問題相同，會削弱泛化。
- 這個**負面結果**正是作者最終只保留兩個精簡特徵的原因。

### 5.2 標籤策略：uniform vs. ramp（附錄 C.2）

- **uniform**（最終採用）：失敗 episode 每一步 y = 1。
- **ramp**：y_t = t / T，越接近結束監督越強。

結果兩者相當：ramp 在 Episode AUC 與 q=0.50 上常較好；uniform 在 Seen 的 q=0.25 較穩定。作者選 uniform 是因為比較簡單。

### 5.3 各 α 下的細部指標（附錄 B）

- ActProbe 在幾乎所有 α 下都有**最高的 balanced accuracy**。
- TPR（抓到失敗的比例）上升最快，TNR（成功不誤報的比例）下降不比白箱探針快。
- Unseen 協定下，白箱基線會出現 **TPR 大跌或 TNR 崩潰**；ActProbe 的三條曲線形狀與 Seen 時接近，表現穩定。

---

## 6. 結論

ActProbe 是一個輕量的動作空間探針。它證明 **TCE 與 ACM 兩個精簡訊號**就足以預測生成式機器人策略的失敗。透過任務條件化的 bridged LSTM–MLP 結合「瞬間」與「累積」兩種線索，ActProbe 在五種策略–環境上把 F1–時效 Pareto 前緣平均提升 **+12.7% hypervolume**。

---

## 關鍵數字速查

| 項目 | 數值 |
|---|---|
| 特徵 | TCE、ACM ＋ 正規化時間，每步共 3 維 |
| 模型大小 / 延遲 | 約 24K 參數 / 每次約 3 ms |
| 語言編碼器 | 凍結的 Qwen3-Embedding 0.6B（1024 維） |
| 預設 α | 0.15 |
| Hypervolume 增益 | +12.7%（平均） |
| 早期 AUC（q=0.25） | 平均 75.8%，比 SAFE-MLP 高 4.6%（Unseen 高 9.0%） |
| PnP 課程跨類別 AUC | 0.86 |
| 零樣本跨策略 AUC | 58.1%–70.2% |
| 真實機器人 | 6/12、5/12（基線最多 3/12） |
| RL 加速 | 環境互動少 2.9 倍 |

---

## 個人筆記

### 與其他論文的關係

- **與 FIPER（見 06 筆記）**：FIPER 用「觀測 RND ＋ 重複取樣 B 個 chunk 算熵」；ActProbe 主張**不用觀測、不重複取樣**，只用單次 forward 的重疊 MSE，並在消融中勝過重現的 FIPER。代價是 ActProbe **需要失敗資料**來訓練探針（BCE 需要成敗標籤），FIPER 則完全不需要失敗資料。
- **與 RobustVLA**：RobustVLA 發現「動作是最脆弱的模態」，ActProbe 則顯示「動作也是最好的失敗訊號來源」。兩者可以串起來看：動作擾動 → TCE / ACM 異常 → 早期偵測。
- **與 WAM 系列（LaWAM / LiLa-WAM）**：這些都是 flow matching ＋ action chunk 的策略，ActProbe 可以黑箱直接外掛。值得測試 WAM 的「預測未來」是否讓 TCE 更穩定，使失敗更難或更容易被偵測。

### 批判性觀察（可作為報告討論或延伸實驗）

1. **正規化時間 τ_t 可能洩漏答案**：成功 episode 通常提早結束，失敗 episode 常跑到 timeout，所以「時間越晚」本身就與失敗相關。running max 加上 τ 輸入，可能讓模型部分學到「撐越久越可能失敗」。q = 0.25 的設定有緩解作用，但論文**沒有做移除 τ 的消融**。
2. **ACM 是絕對量**：ACM 的大小取決於動作表示（delta 或 absolute、關節空間或末端空間），跨具身時尺度不同。這可能是需要 z-score 與語言條件的原因，也可能限制了跨策略遷移（只有 58–70%）。
3. **ACM 的敘事與圖不完全一致**：論文強調「過大修正」，但圖 2 的失敗 ACM 是**忽大忽小、甚至掉到接近 0**（可能是停住、卡住）。如果改用 ACM 的變化量（ΔACM）或滑動變異數，可能是更直接的特徵。
4. **uniform 標籤含噪**：失敗 episode 的早期步驟可能行為完全正常，卻被標為失敗。ramp 結果與 uniform 相當，表示還有改進空間，例如只標註失敗前 k 步，或用 TD 式目標。
5. **Seen 任務不一定最強**：OpenVLA Seen、π0.5 RoboCasa_S Seen 都輸給 SAFE。ActProbe 的主要價值在 **Unseen 泛化**。
6. **實機實驗規模小、準確率不高**：每個任務只有 12 次，最好 6/12，**絕對準確率約 50%**。雖然勝過基線，但距離實用還有段距離；而且是**離線重播**，沒有真的在線上觸發介入。
7. **RL 加速只驗證了單一任務與單一策略**（salad dressing＋GR00T），而且偵測器每步都要重訓，這部分的計算成本沒有完整報告。
8. **沒有分析失敗類型**：TCE 對應「猶豫 / 抖動」，ACM 對應「動作異常」，但論文沒有拆解哪類失敗由哪個特徵抓到，也沒有討論**動作空間看不出來的失敗**，例如動作平滑但抓錯物體的語意性失敗（Venn 圖中「三者都沒抓到」的那些點）。
