# LiLa-WAM：Lightweight Latent Reasoning World-Action Model

> **原標題**：LiLa-WAM: Lightweight Latent Reasoning World-Action Model for Robotic Manipulation
> **作者**：Fan Yang, Yuting Su, Xiaobo Wang, Yuncheng You, Fugui Fan, Yuting Wu, Minghui Wu, Chenxu Zhao, Jiahong Ning, Peiguang Jing
> **單位**：天津大學、深圳理工大學、明略科技（Mininglamp）、自然資源部信息中心、深信服科技（Sangfor）
> **來源**：arXiv:2608.03701v1 [cs.RO]（2026/08/04）
> **程式碼**：github.com/teee000/LiLa-WAM

---

## 名詞對照表

| 英文原文 | 意思 |
|---|---|
| **World-Action Model (WAM)** | 同時建模「未來狀態」與「動作」的策略，而不只是觀測→動作的反應式映射 |
| **pixel-space / latent-space WAM** | 在像素空間生成未來影像 / 影片的 WAM，vs. 在潛表徵空間預測未來的 WAM |
| **compact latent reasoning space** | 本文的核心：一小組 token 構成的潛空間，同時被 future-state prediction 與 action generation 塑造 |
| **Foresight-Aware Action Expert** (`v_θ`) | 12 層 DiT，把 action、proprioception、任務、視覺 token 放在**同一條 stream**，同時輸出 action velocity 與 foresight tokens |
| **single stream** | 所有 token 在同一個序列裡做雙向 self-attention，而不是分成多個模組或多個 stream |
| **reasoning tokens / compact latent** (`Z_v`) | adapter 壓縮後的 `N_q` 個視覺 token；在輸出端成為預測的未來潛表徵 |
| **foresight tokens** (`ẑ_{t+Δ}`) | 最後一層 DiT 在 observation-side 位置的輸出，代表 Δ 步後未來狀態的精簡潛表徵 |
| **query-based adapter** (`𝒜`) | 用 `N_q` 個 learnable queries 透過 self/cross-attention 把 DINOv3 patch 特徵壓成固定數量 token |
| **multi-level feature fusion** | 把 DINOv3 多個 block（第 17、21 層）的 patch 特徵在 channel 維串接再投影 |
| **Q-Former-style decoder** (`D`) | 把 foresight tokens 解碼回 DINOv3 patch-feature 空間的輕量 decoder；**只在訓練時使用** |
| **foresight loss** (`L_ff`) | decoder 輸出與真實未來觀測 DINOv3 patch 特徵之間的 per-token cosine loss |
| **look-ahead interval** (`Δ`) | 預測多遠的未來；本文 Δ = chunk 長度 = 32 |
| **Visual Transition Token (VTT)** (`u_τ`, `c_τ`) | 不用語言的任務表徵：示範「最後一幀嵌入 − 第一幀嵌入」的平均，每個任務一個固定向量 |
| **flow matching** / **velocity** (`v̂_s`) | 動作生成方式：預測從雜訊到動作的速度場；推論時 10 步 Euler |
| **action perturbation probe** | 在去噪過程中替換或加噪 action tokens，看預測的未來特徵是否改變 |
| **attention mask analysis** | 遮掉 visual→action 的 attention 路徑，看成功率變化 |
| **Clean / Randomized**（RoboTwin 2.0） | 乾淨場景 / 有 domain randomization（雜物、光照、材質、桌高）的場景 |

---

## 一句話總結

**LiLa-WAM** 證明 WAM 不需要大型 VLM 或影片生成 backbone：只用**凍結 DINOv3（第 17、21 層）+ 一條 12 層 DiT action expert**（共 0.5B、可訓練 0.2B），把 reasoning tokens、VTT、proprioception、noisy action tokens 放在**同一條 stream**，同時輸出動作速度場與**未來狀態的精簡潛表徵**。Foresight 只在**訓練時**透過 decoder 在 DINOv3 特徵空間監督，推論時丟棄 decoder、零額外成本。任務用 **VTT**（視覺轉移方向）取代語言。**單張 24 GB GPU 端到端訓練**（50 任務約 110 GPU-hr），RoboTwin 2.0 50 任務 Clean **90.48%**、LIBERO 平均 **97.1%**、真實機器人 4 任務 **82%**。

---

## 摘要（翻譯）

World-action modeling 已成為機器人控制的有前景範式，因為它讓模型不只是對觀測做反應，還能預期場景將如何演變。然而，現有 WAM 往往帶來大量計算開銷：pixel-space 方法常把大量容量花在與控制不一定直接相關的視覺細節上；部分 latent-space 方法則需要多階段訓練來建構推理空間。由此產生的訓練成本，使這些方法難以在有限的計算預算下訓練。

本文提出 **LiLa-WAM**，一個在 compact latent space 中推理未來、且可在**單張 24 GB GPU 上端到端訓練**的輕量 world-action model。其核心設計是一個由 **future-state prediction 與 action generation 共同塑造**的 compact latent reasoning space，使模型保持輕量，同時與控制良好對齊。在任務指定方面，我們進一步提出 **Visual Transition Token (VTT)**：一種不依賴語言的任務表徵，把每個任務編碼成視覺特徵空間中的一個方向。在 RoboTwin 2.0、LIBERO 與真實機器人任務上的實驗證明了 LiLa-WAM 的效果，在單 GPU 訓練下於 50 個 RoboTwin 任務達到 90.48% 的成功率。

![Fig.1 Success rate vs. model size](figs/LiLaWAM/fig1.png)

*圖 1：RoboTwin 2.0（50 任務）與 LIBERO 上平均成功率對模型大小（log scale）。LiLa-WAM 以遠少於多數方法的參數達到具競爭力的表現。*

---

## 1. 研究動機

### 1.1 WAM 為什麼有吸引力

- VLA 多半是**反應式**的：直接把目前觀測映射成動作，「場景在動作下會怎麼變」沒有被建模，也不清楚光靠示範能否自然湧現這種預見能力。
- WAM 把 predictive state modeling 與 action generation 統一，讓策略能**預期**場景在介入下的演變。

### 1.2 現有 WAM 為什麼貴

| 類型 | 做法 | 成本來源 |
|---|---|---|
| **Pixel-space** | 生成未來影像 / 影片 | 容量花在紋理、光照、背景等與控制無關的細節；訓練與推論都昂貴、吃記憶體 |
| **Latent-space（多階段）** | 在潛空間預測未來，但元件分開訓練後再整合 | 多階段 pipeline 增加訓練負擔 |

**更根本的原因在 backbone**：
- **VLM backbone**：以 next-token prediction 或圖文對比學習預訓練，偏好高階語意，而非精細操作需要的空間 / 幾何線索；大量參數服務於語言建模。
- **影片生成 backbone**：大部分參數用於建模像素動態，而非控制相關的狀態。

→ 作者的假設：**精簡、細節豐富的純視覺 backbone 可能就足以作為控制的基礎**，任務資訊也可以從視覺特徵而非語言取得。

### 1.3 三個貢獻

1. **LiLa-WAM**：在 compact latent space 中預測未來並生成動作，單張 24 GB GPU 可端到端訓練。
2. **VTT**：不需語言的任務表徵，把任務編碼為視覺特徵空間中的轉移方向；測試時不需文字也不需目標影像。
3. 模擬與真實環境實證，與更大的策略相比仍具競爭力。

---

## 2. 相關研究

### 2.1 Vision-Language-Action Models
- 把網路規模視覺–語言預訓練遷移到控制（OpenVLA、Octo、π0）；diffusion / flow matching 策略（Diffusion Policy、RDT-1B、CogACT）成為主流；輕量化趨勢（TinyVLA、SmolVLA、EVO-1）。
- **差異**：LiLa-WAM 同樣追求輕量，但把 foresight 變成**明確的訓練訊號**，而不是期待它作為副產品湧現。

### 2.2 World-Action Models

| 路線 | 代表 | 問題 |
|---|---|---|
| Pixel-space：**imagine-then-act** | VPP、UniPi、Seer、mimic-video、Vidar、Genie Envisioner | 先生成未來再用 inverse dynamics / 未來條件策略還原動作；預測與控制解耦 → 誤差累積與部署延遲 |
| Pixel-space：**joint video-action** | WorldVLA、UVA、Motus、GigaWorld-Policy、Causal World Modeling | 通常以 WAN 等影片生成 backbone 初始化；學到的外觀細節與控制關係不強，訓練成本遠超單 GPU |
| Latent-space：**WoG** | World Guidance | 先把未來觀測 ground 進 action pipeline，再蒸餾進 VLM（兩階段） |
| Latent-space：**LaWAM** | LaWAM | 從視覺轉移推 latent action，訓練 latent world model 解碼成未來特徵，第二階段再整合進 VLA 提供 latent visual subgoal（兩階段） |
| Latent-space：**Being-H0.7** | Being-H0.7 | 用可存取未來觀測的 posterior 分支塑造潛空間，需額外 alignment loss 防止 feature collapse |
| **LiLa-WAM** | — | 同樣在潛空間預測，但 future prediction 與 action generation 整合在 **single stream、端到端訓練** |

### 2.3 Visual Task Specification
- **Goal-image / subgoal-image conditioning**：測試時需要具體的目標幀。
- **VIP**：預訓練策略理解描繪期望互動的指令圖片。
- **Interleave-VLA**：圖文交錯指令提升 OOD 泛化，但多模態輸入與指令建構更重。
- **VTT**：離線從示範計算轉移方向；部署時不需文字、不需成對指令、不需目標幀，且經驗上會聚焦在任務相關物體。

---

## 3. Problem Formulation

時間 t：影像觀測 `o_t`、本體感覺 `q_t`，預測長度 H 的 action chunk `a_{t:t+H} = (a_t, …, a_{t+H−1})`。

- 標準 VLA：`p(a_{t:t+H} | o_t, q_t, l)`，`l` 為語言指令。
- **LiLa-WAM**：

$$p_\theta\big(a_{t:t+H},\ \hat z_{t+\Delta}\ \big|\ o_t,\ q_t,\ c_\tau\big)\tag{1}$$

| 符號 | 意義 |
|---|---|
| `ẑ_{t+Δ}` | look-ahead 間隔 Δ 後的未來狀態**精簡潛表徵** |
| `θ` | 所有可訓練參數 |
| `c_τ` | 取代語言指令的視覺任務提示（VTT） |

- 未來**不是**用原始觀測或像素重建表示，而是 **action expert 自己產生的 compact latent**，所以式 (1) 不需要任何大型生成 backbone。
- 按綜述（11_WAM_Review）的分類，這屬於 **Joint WAM → Unified Stream → Implicit Future Prediction**（同 FLARE）。

---

## 4. 方法

![Fig.2 LiLa-WAM overview](figs/LiLaWAM/fig2.png)

*圖 2：LiLa-WAM 總覽。Foresight-Aware Action Expert 把 reasoning tokens、VTT、proprioceptive tokens 與 noisy action tokens 放在 single stream 中，共同產生 action velocity 與 foresight tokens；foresight tokens 只在訓練時於 DINOv3 特徵空間被監督（cosine loss），推論時丟棄 decoder。*

### 單次前向的完整流程

```
訓練
 o_t ──► 凍結 DINOv3-ViT-L/16 ──► 取 block 17、21 的 patch 特徵 ──► channel concat + Linear ──► Ṽ(o_t) ∈ R^{N_p×D}
                                                                                          │
                                         64 learnable queries Q ──► Adapter 𝒜（4 層 self/cross-attn）──► Z_v ∈ R^{64×768}
 q_t ──► Z_q        VTT u_τ ──► MLP ──► c_τ        noisy actions x_s ──► Z_a ∈ R^{H×768}
                                                                                          │
                   序列 [Z_a ; Z_q ; c_τ ; Z_v] ──► 12 層 DiT（雙向 self-attention，無 mask）
                                                     ├─ action 位置 ──► Linear ──► v̂_s ──► L_fm
                                                     └─ observation-side 位置 ──► ẑ_{t+Δ}
                                                                                   │
                                        Q-Former-style decoder D ──► 與 DINOv3(o_{t+Δ}) patch 特徵算 cosine ──► L_ff
推論
 同上，但不算 D 與 L_ff；從雜訊出發，10 步 Euler 積分 v̂_s 得到 action chunk
```

### 4.1 Foresight-Aware Action Expert：設計動機

- 目標：**輕量但具預見能力**的 world-action modeling。
- Pixel-space 方法把容量花在外觀；latent-space 方法多階段訓練、預測元件與策略事後才耦合。
- 預訓練目標與控制需求不匹配（見 1.2）→ 改用 **DINOv3**：自監督 dense 預訓練，patch 特徵富含精細視覺細節。
- **所有可訓練容量集中在一條輕量 stream**，讓 future-state prediction 與 action generation 共享並共同塑造同一個 compact latent space。

### 4.2 視覺編碼：multi-level fusion + query-based adapter

$$Z_v = \mathcal A\big(Q,\ \tilde{\mathcal V}(o_t)\big)\in\mathbb R^{N_q\times D}\tag{2}$$

- **Multi-level feature fusion**：深度估計、細粒度辨識的研究顯示不同層編碼不同粒度的互補資訊 → 把凍結 encoder `V` 多個 block 的 patch 特徵在 channel 維串接，再用 linear layer 投影回 expert 寬度 D，讓每個 patch 同時有低階空間細節與高階語意。
- **Query-based adapter** `𝒜`：交錯堆疊 self-attention 與 cross-attention，把融合特徵壓成 `N_q` 個 token。
- **`N_q` 固定、與輸入解析度無關** → 潛空間大小與 patch 數脫鉤，限制了下游所有 attention 的成本。

### 4.3 Action expert 的 single-stream 序列

每個 flow-matching 步的輸入：

$$\big[\,Z_a;\ Z_q;\ c_\tau;\ Z_v\,\big]\tag{3}$$

| Token 群 | 內容 | 形狀 |
|---|---|---|
| `Z_a` | noised action chunk `x_s` 的嵌入 | H × D |
| `Z_q` | proprioceptive state `q_t` 的嵌入 | — |
| `c_τ` | VTT 任務 token | 1 × D |
| `Z_v` | 壓縮後的 visual latent（reasoning tokens） | `N_q` × D |

- 最後一個 block 之後：
  - **action-token 位置** → linear head 讀出 velocity `v̂_s ∈ R^{H×d_a}`；
  - **observation-side 位置** → 預測的 future latent `ẑ_{t+Δ} ∈ R^{N_q×D}`。
- 雙向 self-attention、**沒有任何 attention mask**，所有 token 群可自由交換資訊（見 6.3）。

### 4.4 Future-state prediction（只在訓練時）

- `ẑ_{t+Δ}` 經輕量 **Q-Former-style decoder `D`** 解碼回凍結 encoder 的 patch-feature 空間，與 `V(o_{t+Δ})` 的 patch 特徵比對。
- 因為 `ẑ_{t+Δ}` 與 action velocity 從**同一條序列**讀出，兩個目標的梯度流入同一個共享表徵 → 促使它保持精簡且與控制相關。
- 不需要 pixel decoder 或任何大型生成模組。
- **推論時**：expert 在單次前向中「隱含地」產生 future-aware latent 與動作，**decoder 丟棄**，沒有額外測試成本。

### 4.5 Visual Transition Token (VTT)

![Fig.3 VTT and t-SNE](figs/LiLaWAM/fig3.png)

*圖 3：(a) VTT = 最後一幀與第一幀嵌入差的平均。(b) RoboTwin 2.0 上 10 個任務（clean + randomized）的每集 visual transition embedding t-SNE，各任務清楚分群。*

- **動機**：語言指令有文字處理開銷；希望任務表徵 language-free、計算便宜、部署時不需目標幀。
- 對任務 τ 的示範集合 `E_τ`，取每集**第一幀與最後一幀**的全域影像嵌入 `g^e_0`、`g^e_T`（同一個凍結 backbone）：

$$u_\tau = \frac{1}{|E_\tau|}\sum_{e\in E_\tau}\big(g^e_T - g^e_0\big)\tag{4}$$

- VTT 把任務編碼成特徵空間中的**單一轉移方向**，即「這個任務會讓場景改變什麼」。
- 經輕量 MLP 投影到 expert 寬度後作為 `c_τ` 注入式 (3)：**每個任務一個固定向量**。
- 部署時：直接選取目標任務對應的 VTT。

### 4.6 Training objective

$$\mathcal L = \mathcal L_{fm} + \lambda_{ff}\,\mathcal L_{ff}\tag{5}$$

**Flow matching**（conditional）：`x_0 ~ N(0, I)`、`x_1` 為真實 action chunk、`s ∈ [0,1]`、`x_s = (1−s)x_0 + s x_1`、目標速度 `v* = x_1 − x_0`：

$$\mathcal L_{fm} = \mathbb E_{x_0, s}\,\big\|\hat v_s - v^\star\big\|^2_2\tag{6}$$

條件集合 `C = {o_t, q_t, c_τ}` 透過式 (3) 的 token 序列進入；velocity 在 `Z_a` 對應的輸出位置讀出。

**Foresight loss** `L_ff`：decoder 輸出與 `V(o_{t+Δ})` 的 patch 特徵之間的 **per-token cosine loss**。

> 論文**沒有說明**：foresight 目標是 DINOv3 哪一層的特徵（最後一層，或與輸入相同的 17/21 層融合）、decoder 的輸出 token 數，以及 VTT 用的「global image embedding」是 CLS token 還是 patch 平均。這些要查程式碼確認。

---

## 5. 實作細節

| 項目 | 設定 |
|---|---|
| Visual encoder | 凍結 **DINOv3-ViT-L/16**，取第 **17、21** 個 block |
| Adapter | **64 queries**、4 層 |
| Action expert | **12 層 DiT**、8 heads、寬 **768** |
| Decoder | 4 層（只在訓練時） |
| Proprioception / action | 輸入 16 維、輸出 **14 維**（雙臂） |
| Action chunk | 長 **32**，執行前 **16** 步 |
| 影像 | 320 × 240（RoboTwin）；LIBERO 256 × 256 |
| Look-ahead | **Δ = 32**（= chunk 長度） |
| 參數 | 共 **0.5B**：可訓練 0.2B、凍結 0.3B |
| 優化器 | AdamW（β = (0.9, 0.99)、wd 0.01）、batch 128、梯度裁剪 1.0 |
| Loss 權重 | **λ_ff = 0.5** |
| Flow 時間取樣 | logit-normal |
| 學習率 | stage-wise cosine：前期峰值 2e-4、後期 5e-5 |
| 訓練成本 | 50 個 RoboTwin 任務聯合訓練約 **110 GPU-hr（RTX 5090）**，全程在 24 GB 內 |
| 推論 | **10 步 Euler**，RTX 4090 上 **85 ms** |

---

## 6. 實驗

### 6.1 Benchmarks

| Benchmark | 設定 |
|---|---|
| **RoboTwin 2.0**（主要） | 50 任務、**單一模型聯合訓練**；每任務 **50 clean + 500 randomized** 示範；單一第三人稱視角 320×240；chunk 32；每任務 50 次 rollout |
| **LIBERO** | 第三人稱 + 手腕視角 256×256；chunk 12；**每個 suite 各訓一個策略**（共 4 個）；每任務 50 次 rollout |
| **消融子集** | 10 個代表性 RoboTwin 任務：adjust_bottle、grab_roller、hanging_mug、move_stapler_pad、open_microwave、press_stapler、scan_object、stack_blocks_two、stamp_seal、turn_switch |

### 6.2 主要結果

**RoboTwin 2.0（50 任務平均）**

| 方法 | 參數 | Clean | Randomized |
|---|---|---|---|
| ABot-M0 | 4B | 81.20 | 80.40 |
| StarVLA | 4B | 88.20 | 88.30 |
| π0 | 3B | 65.92 | 58.40 |
| π0.5 | 3B | 82.74 | 76.76 |
| X-VLA | 0.9B | 72.88 | 72.84 |
| Motus | 8B | 88.66 | 87.02 |
| GigaWorld-Policy | 5B | 86.36 | 85.04 |
| Being-H0.7 | 3B | 90.20 | **89.60** |
| **LiLa-WAM** | **0.5B** | **90.48** | 89.04 |

- 比 8B Motus、5B GigaWorld-Policy 高 1.8、4.1 點（Clean），參數少 16×、10×。
- Clean 略勝 Being-H0.7 0.3 點；Randomized 輸 0.56 點。

**RoboTwin 2.0 逐任務（附錄 Table 8，LiLa-WAM 較弱的任務）**

| 任務 | Clean | Randomized |
|---|---|---|
| Hanging Mug | 56 | 44 |
| Place Dual Shoes | 60 | 54 |
| Open Microwave | 66 | 58 |
| Move Stapler Pad | 66 | 76 |
| Place A2B Left | 68 | 78 |
| Stamp Seal | 72 | 78 |
| Place A2B Right | 76 | 76 |
| Turn Switch | 76 | 82 |

- 50 任務中有 24 個 Clean 達 96% 以上；最弱是 Hanging Mug。
- 和其他方法比較：在 Blocks Ranking Size（92 / 88）、Handover Block、Move Can Pot、Scan Object 上明顯優於所有 baseline；在 Open Microwave、Place Dual Shoes、Place A2B 系列上輸給 Motus 或 GigaWorld-Policy。

**LIBERO**

| 方法 | 參數 | Spatial | Object | Goal | Long | 平均 |
|---|---|---|---|---|---|---|
| OpenVLA | 7B | 84.7 | 88.4 | 79.2 | 53.7 | 76.5 |
| OpenVLA-OFT | 7B | 97.6 | 98.4 | **97.9** | 94.5 | **97.1** |
| StarVLA | 4B | 97.8 | 98.6 | 96.2 | 93.8 | 96.6 |
| π0 | 3B | 96.8 | **98.8** | 95.8 | 85.2 | 94.1 |
| GR00T-N1.6 | 3.3B | 97.7 | 98.5 | 97.5 | 94.4 | 97.0 |
| JEPA-VLA | – | 97.2 | 98.0 | 95.6 | **94.8** | 96.4 |
| SmolVLA | 2B | 93.0 | 94.0 | 91.0 | 77.0 | 88.8 |
| EVO-1 | 0.8B | 92.7 | 97.7 | 96.3 | 92.3 | 94.8 |
| **LiLa-WAM** | **0.5B** | **98.0** | **98.8** | 97.2 | 94.2 | **97.1** |

- 與 OpenVLA-OFT 持平、參數少約 14×；勝 π0 3.0 點；輕量模型中勝 EVO-1、SmolVLA 2.3、8.3 點。
- 注意 LIBERO 每個 suite 各訓一個模型，而 RoboTwin 是 50 任務一個模型。

### 6.3 消融（10 個 RoboTwin 任務平均）

**Foresight、任務條件、backbone（Table 3）**

| Backbone | Foresight | 任務條件 | 參數 | 平均 |
|---|---|---|---|---|
| DINOv3 | ✗ | VTT | 0.5B | 54.4 |
| DINOv3 | ✓ | CLIP-lang | 0.5B | 61.4 |
| Qwen3VL | ✓ | Language | 2.2B | 61.0 |
| **DINOv3** | ✓ | **VTT** | 0.5B | **70.0** |

- **拿掉 `L_ff`** → 退化成反應式 VLA，70.0 → **54.4**（−15.6），是三個因素中影響最大的。
- **VTT → CLIP 語言** → −8.6。
- **換成 Qwen3VL-2B**（大 4 倍以上）→ 61.0；同訓練預算下，更大的預訓練 backbone 不保證更好的控制。

**Adapter queries `N_q`（Table 4）**

| `N_q` | 8 | 32 | **64** | 96 |
|---|---|---|---|---|
| 平均成功率 | 66.2 | 65.2 | **70.0** | 67.6 |
| 訓練記憶體（GB） | 14.7 | 16.0 | 18.0 | 21.3 |

- 8 或 32 可能損失精細操作需要的空間細節；96 略降且更吃記憶體 → 超過足夠的潛空間大小後報酬遞減。

**DINOv3 特徵層（Table 5）**

| 特徵層 | 24 | 23 | 21 | 17 | **17 & 21** |
|---|---|---|---|---|---|
| 平均成功率 | 48.0 | 53.2 | 57.4 | 67.2 | **70.0** |

- 越往**中層**越好：後層強調全域語意、犧牲空間細節；中層保留物體位置與局部幾何。兩層結合互補。

### 6.4 VTT 與 action tokens 在看什麼

![Fig.4 Attention maps of VTT and action tokens](figs/LiLaWAM/fig4.png)

*圖 4：Place Fan、Beat Block Hammer 兩個任務中 VTT 與 action tokens 的 attention map。*

- **Division of labor**：VTT 較聚焦在任務作用的物體（風扇與目標墊、方塊與鎚子）；action tokens 較關注手臂與夾爪，並擴散到操作區域。
- 直覺：任務指定負責「**操作什麼**」，動作生成負責「**手怎麼動**」。

![Fig.5 Per-layer attention maps](figs/LiLaWAM/fig5.png)

*圖 5：Place Fan 任務中 12 個 DiT block 的逐層 attention（action-token 的圖對所有去噪步平均）。VTT 同時注意要抓的風扇與目的地的墊子；action tokens 更集中在正在操作的風扇（紅框）。*

### 6.5 Action conditioning in the action expert

**Action perturbation probe**

![Fig.6 Action perturbation probe](figs/LiLaWAM/fig6.png)

*圖 6：在不同去噪時間步 s 對 action tokens (1) 加高斯雜訊或 (2) 換成另一條軌跡的動作序列。以 decoder 重建的未來特徵為讀出，報告與原始預測的 cosine similarity（1 = 不受影響）。*

- 早期去噪（action tokens 仍以雜訊為主）：兩種擾動影響都小。
- **s ≈ 0.5 之後，replace 讓相似度明顯下降**，s = 1 時約 **0.85**；加雜訊只有輕微下降。
- 解讀：預測的未來特徵**不只由視覺 context 決定**，而是編碼了 **action-conditioned future dynamics**。晚期較敏感是合理的：去噪越後面，action tokens 越具體，模型越承諾於某條軌跡，換掉它就造成不一致的未來。
- visual-token 對 action tokens 的 attention 一直很低 → 敏感性不是來自少數強連結，而是透過 self-attention 的**分散式資訊混合**。

**Attention mask analysis（Table 6）**

| 設定 | 被遮的 Query–KV | 平均成功率 |
|---|---|---|
| Bidirectional attention（預設） | – | 70.0 |
| Visual-to-action attention mask | Q: `Z_v`，K/V: `Z_a` | 64.8 |

- 遮掉 visual → action 的路徑後掉 5.2 點，即使該 attention 權重本身很低 → action→visual 的資訊流對 dynamics-aware prediction 很重要。

**Attention dynamics across denoising steps**

![Fig.7 Attention dynamics](figs/LiLaWAM/fig7.png)

*圖 7：Press Stapler 任務 10 個 flow-matching 去噪步中，token 群組之間的平均 attention（所有 DiT block 平均）。*

三個趨勢：
1. **VTT 始終把大部分 attention 給 reasoning tokens** → 任務表徵在整個去噪過程中都與視覺 context 互動。
2. **Action tokens 早期強烈注意 reasoning tokens**，之後逐漸減少 → 可能反映從「蒐集 context」轉為「精修動作」。
3. **Reasoning tokens 對 action tokens 的 attention 一直很低**。

### 6.6 真實機器人

![Fig.8 Real-robot tasks](figs/LiLaWAM/fig8.png)

*圖 8：四個真實任務：Push the green button、Put the red block on the box、Put the banana on the pink plate、Put the basketball in the hoop。*

**設定**（含附錄 A）
- **AgileX PiPer** 6-DoF 手臂 + 平行夾爪；動作空間為**絕對關節位置**，夾爪連續控制。
- RealSense D435 第三人稱、類頭部視角；RGB 256 × 256；30 Hz；chunk 32。
- 每任務 60 筆示範，隨機化物體擺放，每方法 50 次 rollout。
- **Asynchronous inference**：一個執行緒維護待執行動作佇列，剩 8 個動作時觸發另一執行緒推論，完成後刷新佇列 → 機器人執行不中斷。
- 對照只有「**w/o L_ff**」（同資料、同前後處理），用來隔離 foresight 監督的效果；**沒有與其他方法比較**。

| 方法 | Button | Block | Banana | Basketball | 平均 |
|---|---|---|---|---|---|
| w/o `L_ff` | 72 | 84 | 92 | 48 | 74.0 |
| **LiLa-WAM** | **86** | **90** | **96** | **56** | **82.0** |

- 四個任務都提升 4–14 點，Button 提升最多；Basketball 最難。

### 6.7 附錄：VTT 的結構

![Fig.10 LIBERO-goal VTT t-SNE](figs/LiLaWAM/fig10.png)

*圖 10：LIBERO-goal 每集 visual transition embedding 的 t-SNE。共享物體或場景的語意相近任務（例如 put the wine bottle on top of the cabinet 與 put the wine bottle on the rack）群集較接近 → 嵌入同時捕捉任務相關的轉移資訊與任務相似度。*

- 附錄圖 9：真實機器人 14 個任務示範集的 VTT t-SNE。

---

## 7. 結論與限制

**結論（作者）**：LiLa-WAM 在一個由 future-state prediction 與 action generation 共同塑造的 compact latent space 中推理未來，可在單 GPU 上端到端訓練；VTT 把任務編碼為視覺特徵空間的方向。RoboTwin 2.0、LIBERO 與真實機器人實驗，以及消融與可視化分析，支持了方法的有效性。

**限制**：論文**沒有**限制或未來工作章節。以下由筆記者整理：

1. **VTT 是每個任務一個固定向量**，本質上是連續版的 task ID：
   - 無法零樣本指定**未見過的任務**；
   - 無法表達同一任務內的參數（例如同一任務名下「放左邊 / 放右邊」）；
   - 需要每個任務都有示範才能算出 VTT。
2. **Foresight 推論時不用**：模型在推論時無法提供「我預期會看到什麼」，也就無法檢查想像與現實是否一致。這是性能 / 成本上的選擇，但也放棄了 foresight 的監控價值。
3. **評估範圍**：
   - RoboTwin 2.0 的 Randomized 示範（每任務 500 筆）**本身就在訓練資料裡**，所以 Randomized 成績是**分佈內**表現，不是泛化測試。
   - 沒有在 LIBERO-Plus、RoboTwin 2.0-Plus 這類擾動 benchmark 上測試穩健性。
   - 真實機器人只比較了「有 / 無 `L_ff`」，沒有與其他方法比較；任務都是單步驟的短時程任務。
4. **消融只用 10 個任務**、沒有報告多 seed 的變異。
5. 部分實作細節沒寫清楚（foresight 目標層、VTT 的 global embedding 定義等）。

---

## 8. 可進一步研究的方向

### 8.1 作者提到的
- 論文沒有明列未來工作。真實機器人結果段落只提到「較困難任務的表現仍有改進空間」。

### 8.2 筆記者推論：方法本身

1. **推論時把 foresight 用起來**
   - Decoder 推論時被丟棄，但它仍能把 `ẑ_{t+Δ}` 解碼成 DINOv3 patch 特徵。Δ 步後與實際觀測比較，就得到免費的 **prediction–observation residual**。
   - 研究方向：用它做失敗預警、OOD 偵測或線上適應的自監督訊號（見個人筆記）。
   - 另一個方向：像 LaWAM 那樣讓預測的未來**在推論時**明確參與動作生成，比較「只當訓練正則」與「推論時使用」的差異（綜述的 Fast-WAM、Future Prediction as Training-Only Supervision 都在問這個問題）。

2. **可泛化的任務表徵**
   - VTT 是 per-task 平均向量。可以改成**由少量示範或單一目標影像即時計算**，或學一個從語言映射到 VTT 空間的小模型，讓新任務零樣本可用。
   - 也可以用 per-episode transition（而非任務平均）表達同一任務內的變化。

3. **為什麼 VTT 勝過 CLIP 語言？**
   - 一種可能是 VTT 與 DINOv3 視覺空間天然對齊，CLIP 文字嵌入則否；另一種可能是 VTT 隱含了「最終狀態」資訊，比語言更具體。值得用「目標影像嵌入」、「只用最後一幀」等變體拆解。

4. **Foresight horizon 與 loss 設計**
   - Δ 固定為 32 = chunk 長度，但只執行前 16 步。可以測多個 Δ、多步預測，或讓 Δ 與執行長度一致。
   - Foresight 目標是凍結 DINOv3 特徵；可以比較 V-JEPA 2、SigLIP 等不同目標空間，或在 patch 上加權（任務相關區域加重）。

5. **Action conditioning 的強度**
   - Probe 顯示換動作後相似度只降到約 0.85，代表預測的未來**大部分**仍由視覺 context 決定。若要把 foresight 用在 counterfactual 或規劃（「如果我這樣做會怎樣」），可能需要更強的動作條件化，例如 action-conditioned 的訓練目標（隨機替換動作並要求預測改變）。

### 8.3 筆記者推論：評估層面

6. **穩健性評測**：在 LIBERO-Plus、RoboTwin 2.0-Plus 或自建擾動（相機、光照、背景、物體）上測試。綜述中「Do WAMs Generalize Better than VLAs?」發現 WAM 對相機視角特別弱，LiLa-WAM 用單一第三人稱視角，很可能也有同樣問題。
7. **更公平的效率比較**：報告同硬體上的推論延遲與訓練 GPU-hr，與 SmolVLA、EVO-1 等輕量模型直接比較。
8. **長時程與多步任務**：真實機器人只有單步驟任務；LIBERO-Long 94.2 尚可，但缺少更長、需要記憶的任務評估。

---

## 個人筆記（與 Adapt-or-Alarm 的關聯）

- **這是專題的主力模型**。關鍵事實（摘自 research_topics / research_assessment 的 repo 查證）：
  - 官方只釋出 **RoboTwin 2.0（50 任務）checkpoint**，沒有 LIBERO checkpoint。
  - Repo 中 `FutureFeatureDecoder` 推論時預設關閉（`use_future_feat=False`）；打開後手動呼叫 `model.future_feat_decoder(cond_tokens)` 應能拿到預測的未來特徵。**要先確認 checkpoint 內有 decoder 權重**，這是第一週的停損點。
- **Foresight residual 的定義直接建立在 4.4 節**：`r_t^p = 1 − cos(D(ẑ_{t−Δ})^p, V(o_t)^p)`。注意 Δ = 32，但每次只執行 16 步，所以殘差要等**兩個 chunk** 後才拿得到；或改用「下一個 chunk 開始時」對齊的版本（需要 decoder 能預測 Δ = 16）。
- **任務相關權重的來源**：6.4 節顯示 action tokens 聚焦在手臂、夾爪與正在操作的物體，VTT 聚焦在任務物體與目的地。這兩種 attention 都可以當作 patch 的任務相關權重 `w^p`；可以把 VTT attention 和 action attention 當作兩個消融變體比較。
- **TTT 的可更新參數**：adapter 的 64 個 queries（Q-Former）是最自然的輕量 adapter，與 T³VF「只更新 query tokens」的做法一致。
- **Randomized ≠ 良性偏移**：Randomized 示範在訓練資料裡（每任務 500 筆），所以**不能**當作良性偏移的測試場景（research_assessment 第二輪已修正這點）。良性偏移要另外注入（光照、背景、相機微移）。
- **天然失敗的來源**：Table 8 中 Clean 成功率 56–76% 的任務（Hanging Mug、Place Dual Shoes、Open Microwave、Move Stapler Pad、Place A2B Left/Right、Stamp Seal、Turn Switch）適合用來蒐集成功 / 失敗 rollout，不需額外擾動。
- **Action perturbation probe 的意義**：證明預測的未來是 action-conditioned 的，所以殘差能反映「動作的後果不如預期」，而不只是「畫面變了」。但 0.85 的相似度也提醒：視覺 context 主導了預測，良性的視覺偏移可能讓殘差大幅上升，這正是 Frozen-Monitor 會誤報的原因。
- 「單張 24 GB GPU 可訓練」與 Workstation 的 4090 / 3090 規格相符；推論 85 ms（4090）也在可接受範圍。
