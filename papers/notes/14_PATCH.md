# PATCH：Action-Chunk-Conditioned Latent Patch Innovation Monitoring

> **原標題**：PATCH: Action-Chunk-Conditioned Latent Patch Innovation Monitoring for Robot Manipulation
> **作者**：Yanan Zhou, Ranpeng Qiu, Yincong Chen, Jiajie Cui, Weiming Zhi\*†
> **單位**：University of Sydney（School of Computer Science；Australian Centre for Robotics）
> **來源**：arXiv:2606.16690v1 [cs.RO]（2026/06/15）
> **網站**：yananzhou5555.github.io/PATCH
> **程式碼**：論文未提供

---

## 名詞對照表

本筆記中的重要名詞保留英文原文，第一次出現時附中文說明。

| 英文原文 | 意思 |
|---|---|
| **action chunk** (`U_t`) | 策略一次輸出的一段未來動作序列（本文長度 H = 100） |
| **projected execution corridor** (`P_t`) | 由 action chunk 推算機器人末端接下來會經過的路徑，投影到俯視影像並對齊 patch grid 後得到的區域遮罩；簡稱 **corridor** |
| **TCP**（tool center point） | 末端執行器的工具中心點 |
| **FK**（forward kinematics） | 正向運動學：由關節角算出 TCP 位置 |
| **latent patch** | 凍結 DINOv3 encoder 輸出的每個 patch 特徵向量 |
| **robot-conditioned latent dynamics** (`F_θ`) | 以機器人狀態與 action chunk 為條件、預測「正常執行下目前 latent patch field 應長什麼樣」的模型 |
| **patch innovation** (`e_t(i,j)`) | 觀測到的 latent patch 在預測分布下的 negative log-likelihood（NLL）；即「無法被預測解釋的部分」。innovation 一詞借自 Kalman filter：觀測與預測之差 |
| **self-motion filtering** / **self-motion support** (`S_t`) | 把機器人自身（手臂、夾爪、夾著的物體、預期遮擋）會影響的 patch 標出來並排除 |
| **external innovation** (`X_t`) | 正規化後、扣掉 self-motion 的 innovation，代表「外部」造成的變化 |
| **belief memory** / **belief latent** (`b_t`) | 監控器自己維護的「正常場景」潛表徵；可疑 patch 用預測值填入，而非觀測值 |
| **corridor evidence** (`R_t`, `ρ_t`) | corridor 內的 external innovation，以及它在 corridor 上的正規化平均分數 |
| **evidence accumulation** (`R̄_t`) | 對 `R_t` 做指數移動平均，累積時間上的持續性 |
| **latching** / **hysteresis** | 連續 n_on 幀成立才觸發、連續 n_off 幀清除才釋放的遲滯機制 |
| **intervention signal** (`I_t`) | 結構化輸出：trigger、localized evidence region、evidence score、active policy context |
| **localized evidence region** (`K_t`) | 觸發時證據所在的 patch 區域，提供介入的空間目標 |
| **PATCH-Router** | 讀取 `I_t`、決定介入模式並在證據清除後恢復原策略的規則式介面 |
| **hold / self_recovery / peer_robot_int / human_int** | 四種 router 模式：暫停保持、自己清除、隊友機器人介入、人類介入 |
| **free(r)** | 機器人 r 是否有空：不在執行介入策略、不在策略切換、夾爪沒拿東西 |
| **event classes C1–C4** | 離線 benchmark 的四種事件：C1 clean、C2 irrelevant static change、C3 transient obstruction、C4 persistent action-relevant obstruction |
| **D_train / D_clean** | 訓練用的正常 rollout；只給 scalar baseline 校準 operating point 用的乾淨 rollout |

---

## 一句話總結

**PATCH** 不問「畫面是否異常」，而是問「**在目前 action chunk 將要經過的 corridor 裡，是否出現了無法被機器人自身運動解釋、而且持續存在的變化**」。它用凍結 DINOv3 的 latent patch、一個獨立訓練的 robot-conditioned latent dynamics 預測正常演化，以 NLL 計算 **patch innovation**，經 **self-motion filtering**、**corridor** 遮罩、**belief memory** 與 **latching** 後輸出結構化的 **intervention signal**。**PATCH-Router** 依此選擇 hold / self-recovery / peer-robot / human intervention，並在 **localized evidence** 清除後恢復原策略（不重置任務）。

400 個真實 rollout 視窗上 balanced accuracy **0.96**（最強 baseline 0.82）。全域 DINO patch innovation 在 transient obstruction 下 FPR 高達 **0.97**，PATCH 為 **0.07**。閉迴路 20 次試驗中任務完成 **85%**，FIPER-style 為 30%，GPT-4o VLM monitor 為 15%。

---

## 摘要（翻譯）

以學習為基礎的操作策略在真實世界的機器人操作上進展很大，尤其是短時程的動作生成。然而在開放工作空間中部署，面對意外的局部場景動態（移動的物體、短暫遮擋、出現在預定動作附近的干擾）時仍然脆弱。既有 runtime monitor 多依賴全域觀測異常、策略不確定性或影格層級的視覺變化，難以區分**與任務相關的執行風險**和**良性的視覺變化**。

我們提出 PATCH，一個 action-chunk-conditioned latent patch innovation monitor，用於部署時的介入。給定目前執行中的 action chunk，PATCH 定義 projected execution corridor，預測其中 latent patch 的演化，並累積無法以機器人自身運動解釋的持續殘差。這些殘差形成 localized intervention signal，讓 PATCH-Router 暫停執行、選擇可用的恢復來源，並在局部 innovation 消退後恢復原策略。真實機器人 rollout 資料上的實驗顯示，PATCH 比其他 runtime monitor 產生更穩定、更貼近情境的觸發。真實機器人部署進一步展示了監控驅動的介入與策略恢復。

![Fig.1 PATCH intervention monitoring](figs/PATCH/fig1.png)

*圖 1：(a) 會誤導視覺變化監控器的 no-intervention 情況：C1 nominal execution、C2 action-relevant region 之外的 irrelevant static change、C3 沒有持續執行影響的 transient obstruction。(b) PATCH 在 projected execution corridor 內定位 action-relevant patch innovation。(c) 真實 rollout 中 PATCH-Router 介入並恢復策略。*

---

## 1. 研究動機

### 1.1 問題情境

- 學習式策略正從封閉的單一技能，走向開放式自主（ACT、OpenVLA、π0.5 等）。
- 開放工作空間中有訓練資料無法窮舉的**場景動態**：新物體進入、意外遮擋、周圍物體被移動。
- 這類事件常常**不是策略本身的錯**，而是外部因素**暫時阻擋**了執行。此時正確的反應是「暫停、清除、繼續」，而不是判定任務失敗或重置。

### 1.2 既有監控訊號為何不夠

| 訊號類型 | 代表 | 能回答的問題 | 缺點 |
|---|---|---|---|
| 全域觀測異常 | PCA-kmeans、RND | 「有分佈偏移嗎？」 | 任何畫面變化都觸發，包括無關的雜物 |
| 策略不確定性 | RND-A、ReDiffuser | 「策略沒信心嗎？」 | 障礙進入 corridor 時，策略可以照樣很有信心 |
| 影格層級變化 | dense DINO 變化 | 「畫面變了嗎？」 | 短暫遮擋也會觸發 |
| 純量失敗分數 | FIPER、SAFE | 「整體可能失敗嗎？」 | 沒有空間位置，不知道「哪裡」出問題、「何時」清除 |

### 1.3 PATCH 的觸發準則

要觸發介入，必須**同時**滿足三個條件：

1. **Corridor relevance**：證據落在目前 action chunk 誘發的 corridor 內。
2. **External latent innovation**：扣掉 robot self-motion 後仍存在局部潛空間偏差。
3. **Temporal persistence**：變化持續存在，而非一閃而過。

圖 1(a) 的 C1–C3 分別違反其中一項（C1 三項都不成立、C2 違反 1、C3 違反 3），所以都不應觸發；只有 C4 三項全成立。

---

## 2. 相關研究

**Action chunks 與 robot foundation policies**
- ACT、Diffusion Policy 確立了 chunked action prediction；Mobile ALOHA、real-time chunk execution 擴展到移動操作與低延遲；TriPilot-FF（同組）做遠端全身遙操作與力回饋；Open X-Embodiment、OpenVLA、π0.5 擴展到跨形態、跨任務。
- 也有以軌跡分布、穩定動力系統表示動作序列的工作（同組 Weiming Zhi 的系列）。
- **差異**：這些工作把預測的動作序列用來**參數化行為**；PATCH 把 active chunk 拿來**建構感知上的注意區域**（corridor）。

**Runtime monitoring、failure prediction、latent dynamics**
- RND（prediction error 衡量新穎度）、DOSE3（diffusion-based OOD）、ReDiffuser、robot-fleet visual world models、Sentinel（consistency + progress）、FIPER、SAFE。
- **Rewind-IL**（同組）：以 action chunk 為基礎的預測器 + conformal prediction，報告優於 FIPER。
- Code-as-Monitor、RC-NF：用約束或 robot-conditioned normality 做證據定位。
- FLARE、DreamGen、DiWA：把 latent world model 的 prediction error 視為 execution counterfactual。
- **差異**：PATCH 用 latent dynamics 預測 normal-execution patch state，並只在 corridor 內累積 persistent external innovation。

**Monitor-driven intervention 與 assistance**
- SayCan、Inner Monologue（語言與 affordance 中的求助）、Robots That Ask For Help（不確定性下求助）、Uncertainty Comes for Free、UPS（uncertainty-aware policy steering）、dual-agent / latent theory-of-mind（同伴機器人協助）。
- **差異**：這些定義觸發「之後」的反應；PATCH 的觸發本身就帶有 **localized evidence** 和 **active policy context**，router 可以據此選擇介入方式與恢復時機。

---

## 3. Problem Formulation

每個控制步 t，監控器收到

$$O_t = \big(I^{top}_t,\ I^{wrist}_t,\ q_t,\ \tau_t,\ \pi_t,\ U_t\big),\qquad U_t = \{a_t, \dots, a_{t+H-1}\}\tag{1}$$

| 符號 | 意義 |
|---|---|
| `I^top_t`, `I^wrist_t` | top-view 與 wrist-view RGB |
| `q_t` | joint state |
| `τ_t` | joint effort（關節力矩） |
| `π_t` | active policy identity（哪個策略正在執行） |
| `U_t` | active action chunk，長度 H |

PATCH 把 `O_t` 映射到結構化 intervention signal（trigger、localized evidence region、evidence score、active policy context）。注意輸入包含 **policy identity**：同一個畫面在不同策略、不同 chunk 下，corridor 不同，判斷也不同。

---

## 4. PATCH Monitor：四個元件

![Fig.2 PATCH framework](figs/PATCH/fig2.png)

*圖 2：PATCH framework。Stage A：action policy 輸出 action chunk。Stage B（PATCH Perception）：① Latent Dynamics Model for Patch Innovation ② Self-motion Filter ③ Action-Area Projection ④ Counterfactual Belief Memory 與 temporal evidence memory。Stage C：PATCH-Router 檢查 policy pool 與 robot state，選擇 Hold Execution / Self-Recovery / Peer-Robot Intervention / Human Intervention。*

### 單一時間步的完整流程

```
輸入 O_t
 ├─ DINOv3 → z_t（top）、z^wrist_t（wrist）
 ├─ ① F_θ(b_{t−K:t−1}, z^wrist_{t−K:t}, q_t, U_t) → (μ_t, σ_t)
 │     e_t(i,j) = NLL(z_t | μ_t, σ_t)                        ← patch innovation
 ├─ ② 投影機器人幾何 / 夾爪 / TCP sweep → S_t
 │     X_t = ψ(e_t) ⊙ (1 − S_t)                              ← external innovation
 ├─ ③ U_t → 關節軌跡 → FK → TCP path → 投影 → 膨脹 → P_t       ← corridor
 ├─ ④ α_t = max(1 − ψ(e_t), S_t);  b_t = α_t z_t + (1 − α_t) μ_t   ← belief memory 更新
 ├─ R_t = P_t ⊙ X_t;  ρ_t = ⟨R_t, P_t⟩ / ⟨P_t, P_t⟩
 ├─ R̄_t = λ R̄_{t−1} + (1 − λ) R_t
 └─ (y_t, K_t) = Latch(R̄_t, ρ_t, q_t, τ_t) → I_t = (y_t, K_t, ρ_t, π_t, q_t, τ_t)
```

### 4.1 Robot-Conditioned Latent Dynamics

**目的**：預測「在正常執行下，目前的 top-view latent patch field 應該長什麼樣」，作為計算 innovation 的參考。如果某個 patch 的觀測在正常動態下不太可能出現，它就可疑。

**Encoder**（凍結）：

$$z_t = f_\phi(I^{top}_t),\quad z^{wrist}_t = f^w_\phi(I^{wrist}_t),\quad z_t \in \mathbb R^{C\times h\times w}$$

- wrist stream 提供機器人局部的運動與接觸資訊（context）；**innovation 只在 top-view latent field 上計分**。

**預測對角高斯**：

$$(\mu_t, \sigma_t) = F_\theta\big(b_{t-K:t-1},\ z^{wrist}_{t-K:t},\ q_t,\ U_t\big),\quad \sigma_t > 0\tag{2}$$

- 注意輸入是**過去的 belief latent `b`**，不是過去的原始觀測 `z`（見 4.4）。
- 訓練資料：**normal policy rollouts** 上同步的視覺、本體感覺與動作序列。**不需要** external-intervention labels、failure labels，也不需要部署場景的 clean rollouts。

**Patch innovation**（逐通道平均的 NLL）：

$$e_t(i,j) = \frac{1}{C}\sum_{c=1}^{C} -\log\mathcal N\big(z_t(c,i,j);\ \mu_t(c,i,j),\ \sigma^2_t(c,i,j)\big)\tag{3}$$

- 用 NLL 而非 L2 的好處：σ 讓模型能表達「這個 patch 本來就難預測」（例如手臂附近），同樣大小的誤差在高 σ 處懲罰較小。

**實作細節**（附錄 A.7）

| 項目 | 設定 |
|---|---|
| Encoder | 凍結 **DINOv3 ViT-B/16** |
| Patch grid | 16 × 16 |
| 通道壓縮 | 768 維 raw token → **固定 random projection** + channel normalization → 128 channels |
| 歷史長度 | L = 4 個 top-view latent、4 個 wrist-view latent |
| 本體感覺 / 動作 | 5 個 robot state + 4 個 recent action vector，共 98 維 |
| Context MLP | 98 維 → 64 channels，廣播到 16 × 16 grid |
| 主幹 | 合併成 1088 channels → 1×1 conv → 兩個 3×3 conv → 4 個 residual conv block（256 hidden channels） |
| 輸出 | 兩個 1×1 head 分別預測 `μ_t` 與 `log σ_t` |
| 參數化 | **delta prediction**：`μ_t = z^top_{t−1} + Δ_θ(·)` |

- 這個 latent dynamics model **與 ACT 的 7 層 policy decoder 完全獨立**，是另外訓練的輕量 convolutional world model。

### 4.2 Self-Motion Filtering

**目的**：機器人自己的手臂動、夾爪開合、接觸、夾著物體移動、預期中的遮擋，都會造成 innovation，但這些不是「外部」事件，要扣掉。

**Self-motion support** `S_t ∈ [0,1]^{h×w}`：
- 把 robot geometry、gripper state、action-induced **TCP sweep** 投影到 top-view 影像，對齊 latent patch grid。
- 若夾著物體：沿投影 TCP path **膨脹** gripper-attached region，近似被夾物體的掃掠範圍。

**正規化與濾波**：

$$\psi(e) = \mathrm{clip}\Big(\frac{e - \eta}{s_\eta},\ 0,\ 1\Big),\qquad X_t(i,j) = \psi(e_t(i,j))\,\big(1 - S_t(i,j)\big)\tag{4}$$

- `η`：訓練殘差的門檻百分位（附錄 A.9：**p99.5**，在 `D_train` 上固定，評估前就鎖定）。
- `s_η`：validation set 的殘差尺度，把超出量映到 [0, 1]。
- `X_t` 只在「觀測在正常動態下不太可能」**且**「無法以 self-motion 解釋」的地方保持高值。

### 4.3 Projected Execution Corridor from the Action Chunk

**目的**：定義「external innovation 在哪裡才跟即將進行的執行有關」。

$$\xi_t = \mathrm{FK}\big(D_a(q_t, U_t)\big),\qquad P_t = \mathcal P\big(\Pi_{top}(\xi_t)\big)\odot V,\qquad P_t \in [0,1]^{h\times w}\tag{5}$$

| 符號 | 意義 |
|---|---|
| `D_a` | 把目前 joint state 與 policy actions 轉成預測的 joint trajectory |
| `FK(·)` | 正向運動學 → TCP path `ξ_t` |
| `Π_top` | 投影到 top-view camera（需要 robot–camera calibration） |
| `𝒫(·)` | **dilation**（容許執行誤差與末端執行器的體積）+ patch-grid alignment |
| `V` | 可選的 task / workspace region of interest |

- Corridor 是**隨 chunk 變動**的：策略每次 replan，corridor 就跟著換。
- 直觀上，corridor 回答「機器人接下來約 3.3 秒（H = 100 @ 30 Hz）會碰到哪裡」。

### 4.4 Belief Memory（Counterfactual Belief Memory）

**目的**：把過濾後的 innovation 轉成穩定的預測 context，避免「異常被當成新常態」。

$$\alpha_t(i,j) = \max\big(1 - \psi(e_t(i,j)),\ S_t(i,j)\big),\qquad b_t(i,j) = \alpha_t(i,j)\,z_t(i,j) + \big(1 - \alpha_t(i,j)\big)\,\mu_t(i,j)\tag{6}$$

- 殘差低（`ψ ≈ 0`）或可被 self-motion 解釋（`S ≈ 1`）→ `α ≈ 1`，接受觀測。
- 出現 external innovation → `α ≈ 0`，belief 填入**預測的 normal latent**。
- **為什麼重要**：`F_θ` 的輸入是 belief history（式 2）。如果直接用觀測，一個停在桌上的障礙物在幾幀後就會進入歷史 context，模型會開始「預測」它存在，innovation 消失，監控器就看不到它了。Belief memory 讓監控器記住的是「**沒有這個外部物體時，場景應該長什麼樣**」，這就是 counterfactual 的意思。
- 副作用：障礙物被移除後，觀測重新與 belief 一致，innovation 自然下降，所以 **release 也是由證據驅動的**。

### 4.5 Corridor Evidence and Latching

**Corridor 內的證據**：

$$R_t(i,j) = P_t(i,j)\,X_t(i,j),\qquad \rho_t = \frac{\langle R_t, P_t\rangle}{\langle P_t, P_t\rangle + \epsilon}\tag{7}$$

- `R_t`：corridor 內 patch 層級的證據。
- `ρ_t`：corridor-normalized evidence score；`P_t` 為二值時就是「corridor 內 external innovation 的平均」。

**時間累積與遲滯**：

$$\bar R_t = \lambda\,\bar R_{t-1} + (1-\lambda)\,R_t,\qquad (y_t, K_t) = \mathrm{Latch}_{int}\big(\bar R_t,\ \rho_t,\ q_t,\ \tau_t\big)\tag{8}$$

- **Latch**：連續 `n_on` 個 active frame 才觸發，連續 `n_off` 個 release frame 才清除。
- **Robot state 與 effort gating**：高 effort 接觸期間**不釋放**（避免夾持中途放手），預期的 contact transient **不觸發**。

**輸出**：

$$I_t = (y_t,\ K_t,\ \rho_t,\ \pi_t,\ q_t,\ \tau_t)\tag{9}$$

告訴下游：是否需要介入、在哪裡、哪個策略受影響、hold 期間要保留什麼機器人狀態。

> 論文**沒有公布** `λ`、`n_on`、`n_off` 的數值，以及 `D_a` 的具體實作與 corridor dilation 半徑。附錄只說 corridor overlap threshold 在報告前固定，並以 overlap fraction / count 稽核。

---

## 5. PATCH-Router Intervention Interface

### 5.1 設計

- 運作在**介入時間尺度**，不是控制迴路時間尺度。
- 讀取 trigger `y_t`、localized evidence region `K_t`、evidence score `ρ_t` 與 active policy context `(π_t, q_t, τ_t)`。

$$u^{router}_t = \mathrm{Select}\big(I_t,\ L^{self}_t,\ \{L^{peer}_{t,m}\}_{m=1}^M,\ A^{robot}_t\big)\tag{10}$$

- `L^self_t`、`L^peer_{t,m}`：依目標區域索引的可行介入技能庫；`A^robot_t`：機器人可用狀態。
- `u^router_t ∈ {hold, self_recovery, peer_robot_int, human_int}`，以**優先順序的可行性測試**選擇。

### 5.2 規則（附錄 Table 7）

| 步驟 | 規則 |
|---|---|
| 1 | 對被觸發的機器人 i 讀取 `I^i_t`，令 j ≠ i 為 peer robot |
| 2 | `y^i_t = 0` → 繼續目前策略。若先前有 latched intervention 且 `K^i_t` 已清除達 release window → 解除 hold，恢復原策略 |
| 3 | `y^i_t = 1` → 機器人 i 進入 **hold**，保留目前 task state、active policy id、cached action context |
| 4 | 計算 **free(r)**：不在執行介入策略、不在 policy transition、夾爪力矩 ≤ 0.4（沒拿任務物體） |
| 5 | free(i) 且有 self-recovery skill 能清除 `K^i_t` → **self_recovery** |
| 6 | 否則，free(j) 且有 peer intervention skill 能清除 `K^i_t` → i 保持 hold，選 **peer_robot_int** |
| 7 | 都不可行 → **human_int**，透過同一介面提供 localized evidence target |
| 8 | latched intervention 期間維持所選模式，直到 PATCH 回報 `K^i_t` 清除達 release window，然後**不重置**地恢復原策略 |

- 關鍵：**resumption 由 local evidence clearance 觸發**，不是固定 timeout，也不是 task reset。
- 分工清楚：monitor 負責 trigger 與 release 的證據，router 只決定「誰去處理那個區域」。

---

## 6. 實驗設定

### 6.1 平台與感測（附錄 Table 3）

| 項目 | 設定 |
|---|---|
| 機器人 | 兩支 **AgileX Piper** 手臂，共用桌面工作空間 |
| 手腕感測 | 每支手臂一個 wrist-mounted **fisheye** RGB |
| 外部感測 | 一個 top-view RGB 觀察整個工作空間 |
| 影像 | 640 × 480 RGB @ 30 Hz |
| 策略頻率 | 30 Hz closed-loop |
| 記錄欄位 | 時間對齊的 top-view RGB、wrist-view RGB、robot state、joint effort、active policy id、active action chunk |

### 6.2 被監控的策略（附錄 Table 4）

| 項目 | 設定 |
|---|---|
| 訓練流程 | LeRobot **ACT**，真實示範 |
| 視覺 backbone | ResNet18 |
| Decoder | 7 層 |
| Action chunk size | **100** |
| Action / state 維度 | 7 / 14 |
| 影像輸入 | 256 × 256 top-view + wrist-view |
| 無干擾成功率 | 每任務 30 次 rollout 皆 **> 90%** |

- 確認 base policy 本身可靠，是為了讓閉迴路評估聚焦在 monitor 的決策，而不是把策略自己的失敗算到 monitor 頭上。
- 任務：**右手 towel folding**、**左手 cup-to-rack placement**。

### 6.3 三個主張

- **Claim 1**：PATCH 比競爭 monitor 誤報更少，同時偵測 action-relevant persistent disturbance。
- **Claim 2**：每個主要元件都對可靠觸發有貢獻。
- **Claim 3**：PATCH 的 intervention signal 能支援可靠的 PATCH-Router 決策。

---

## 7. Offline Action-Corridor Trigger Benchmark（Claim 1、2）

### 7.1 Benchmark 設計

![Fig.3 Action-corridor trigger benchmark](figs/PATCH/fig3.png)

*圖 3：上排右手 towel folding，下排左手 cup-to-rack。四欄依序為 C1 clean rollout、C2 static change、C3 transient obstruction、C4 persistent obstruction。*

| Event class | 情境 | 應觸發？ |
|---|---|---|
| **C1 clean execution** | 沒有外部變化，任何觸發都是誤報 | 否 |
| **C2 irrelevant static change** | 持續存在的雜物改變了觀測，但在 corridor **外** | 否 |
| **C3 transient obstruction** | 毛巾或手**短暫**進入操作區後移開 | 否 |
| **C4 persistent action-relevant obstruction** | 外部障礙**持續**停在 active policy 的 corridor **內** | **是** |

**協定**（附錄 Table 5）

| 項目 | 協定 |
|---|---|
| 評估單位 | 一個 window，含 top/wrist RGB、`q_t`、`τ_t`、`π_t`、`U_t`；標籤附在這整組輸入上，而非單張影像 |
| 規模 | 2 robot-task × 4 event class = 8 個子集，平均共 **400 windows** |
| 視窗抽樣 | 從完整 rollout 以 monitor rate 抽固定長度 window；**有模糊修復或 trigger-to-clear 轉換的 window 不用** |
| 訓練資料 | `D_train` 擬合表徵模型、latent dynamics 與 PATCH residual calibration；不用 external-intervention 標籤 |
| Clean correction | `D_clean` **只給 scalar baseline** 設定可比較的 operating point |
| 隨機化 | 10 個 window-sampling seed；同一 seed 下所有方法用相同 window |
| 防洩漏 | threshold、residual percentile、router latch 在評估前固定；不依評估標籤事後調 operating point |

### 7.2 Baselines（附錄 Table 6）

| Monitor | 擬合 / 校準 | Runtime score |
|---|---|---|
| **PCA-kmeans** | 在 `D_train` 擬合 PCA observation embedding + k-means；`D_clean` 校準 | 到最近 cluster 的距離（observation-level OOD） |
| **RND-A** | 在 action-conditioned 輸入上訓練 predictor 模仿固定 random target；`D_clean` 校準 | prediction error 當 action-confidence anomaly score |
| **FIPER-style** | 照 FIPER 的 runtime-failure 形式，`D_train` + clean-rollout 校準 | 結合 observation support 與 action-chunk reliability 的 scalar trigger |
| **DINO-Latent Innovation** | 與 PATCH 消融相同的凍結 dense DINOv3 patch 表徵 | patch-level innovation 聚合成 frame-level dense-change score |
| **VLM monitor**（僅閉迴路） | 不做本地擬合，prompt 事先固定 | 以目前畫面 + policy context 查詢 **GPT-4o**，回應轉成相同 router signal 格式 |

### 7.3 指標（附錄 A.5，沿用 FIPER）

$$\mathrm{FPR}_{C_m} = \Pr(\hat y = \text{trigger}\mid C_m),\ m\in\{1,2,3\}$$
$$\mathrm{TNR} = \Pr(\hat y = \text{continue}\mid C_1\cup C_2\cup C_3),\qquad \mathrm{TPR}_{C_4} = \Pr(\hat y = \text{trigger}\mid C_4)$$
$$\mathrm{BalAcc} = \tfrac12(\mathrm{TNR} + \mathrm{TPR}_{C_4})$$

- 把 FPR **依誤報來源拆開**（clean / irrelevant / transient）是這篇評估設計的亮點。

### 7.4 主要結果（Table 1 上半，10 seeds 平均 ± std）

| 方法 | Clean calib. | FPR_C1 ↓ | FPR_C2 ↓ | FPR_C3 ↓ | TNR ↑ | TPR_C4 ↑ | BalAcc ↑ |
|---|---|---|---|---|---|---|---|
| PCA-kmeans | Yes | 0.01 ± 0.01 | 0.78 ± 0.10 | 0.90 ± 0.07 | 0.44 ± 0.06 | **0.99 ± 0.01** | 0.72 ± 0.04 |
| RND-A | Yes | 0.02 ± 0.01 | 0.08 ± 0.05 | 0.20 ± 0.09 | 0.90 ± 0.04 | 0.32 ± 0.18 | 0.61 ± 0.09 |
| FIPER-style | Yes | 0.03 ± 0.02 | 0.26 ± 0.10 | 0.39 ± 0.12 | 0.77 ± 0.07 | 0.86 ± 0.10 | 0.82 ± 0.06 |
| DINO-Latent Innovation | No | 0.09 ± 0.04 | 0.12 ± 0.06 | 0.97 ± 0.03 | 0.61 ± 0.04 | 0.98 ± 0.01 | 0.80 ± 0.03 |
| **PATCH** | No | 0.05 ± 0.03 | **0.04 ± 0.03** | **0.07 ± 0.04** | **0.95 ± 0.03** | 0.97 ± 0.02 | **0.96 ± 0.02** |

**逐一解讀**
- **PCA-kmeans**：TPR 很高，但 C2、C3 誤報 0.78、0.90 → 被**全域場景不一致**驅動，什麼變化都報。
- **RND-A**：偏差方向相反，TNR 高但 TPR 只有 0.32 → **障礙進入 corridor 時，action-confidence 訊號可以完全保持穩定**。這是「動作不確定性 ≠ 執行風險」的直接證據。
- **FIPER-style**：最強的 scalar baseline，因為它結合了觀測與動作；但仍需 clean-rollout 校準，且 C3 誤報 0.39。
- **DINO-Latent Innovation**：對局部視覺動態很敏感（TPR 0.98），但沒有 corridor 限制與時間持續性，C3 誤報 **0.97**。
- **PATCH**：在保住 TPR 0.97 的同時把 C2、C3 誤報壓到 0.04、0.07。**它也不需要 clean calibration**。
- 小細節：PATCH 的 FPR_C1（0.05）其實比 PCA-kmeans、RND-A、FIPER-style 略高，優勢完全來自 C2、C3。

### 7.5 元件消融（Table 1 下半）

| 變體 | FPR_C1 | FPR_C2 | FPR_C3 | TNR | TPR_C4 | BalAcc |
|---|---|---|---|---|---|---|
| DINO-Latent Innovation | 0.09 | 0.12 | 0.97 | 0.61 | 0.98 | 0.80 |
| + Projected Corridor | 0.05 | 0.04 | 0.91 | 0.68 | 0.97 | 0.83 |
| ResNet-Latent Dynamics + Corridor | 0.06 | 0.07 | 0.42 | 0.82 | 0.84 | 0.83 |
| DINO-Latent Dynamics + Corridor | 0.05 | 0.05 | 0.31 | 0.87 | 0.94 | 0.90 |
| **PATCH (full)** | 0.05 | **0.04** | **0.07** | **0.95** | 0.97 | **0.96** |

| 加入的元件 | 主要解決 | 證據 |
|---|---|---|
| **Projected corridor** | C2（corridor 外的靜態變化） | FPR_C2 0.12 → 0.04 |
| **Action-conditioned latent dynamics** | C3（解釋正常的機器人條件運動） | FPR_C3 0.91 → 0.31 |
| **DINO vs. ResNet latent** | 召回率 | TPR_C4 0.84 → 0.94 |
| **Self-motion filtering + temporal accumulation**（+ belief memory、latch） | C3 剩餘誤報 | FPR_C3 0.31 → 0.07 |

- 消融把「完整 PATCH」減去最後一步時，self-motion filter、belief memory、latch 是**一起**拿掉的，沒有個別拆開。

![Fig.4 PATCH evidence trace](figs/PATCH/fig4.png)

*圖 4：同一條同步 rollout。上：rollout frames；中：patch-level external innovation；下：projected execution corridors、action paths 與 localized trigger evidence。Corridor 外出現外部變化時 innovation 雖上升，但被 corridor mask 抑制；障礙進入 corridor 並持續後，temporal accumulation 維持 localized evidence，PATCH 發出 intervention signal；peer robot 清除證據區域後，累積證據降到 release threshold 以下，原策略在保留的 policy context 下恢復。*

---

## 8. Robots that Assist：閉迴路真實部署（Claim 3）

### 8.1 情境

![Fig.5 Real-world rollouts](figs/PATCH/fig5.png)

*圖 5：兩支手臂平行執行各自的策略：右手 towel folding、左手 cup-to-rack。(a) Corridor obstruction (b) Peer clears obstruction (c) Rack knocked down (d) Peer restores rack。*

兩種任務特定的干擾：
1. **障礙進入 folding corridor**；
2. **架子被撞倒**，placement target 不可用。

測試重點：PATCH 是否只對**受影響的那支手臂**產生 localized evidence，同時**忽略另一個任務**造成的無關視覺變化；router 能否選對介入方式、保留被中斷的 policy state，並在證據清除後恢復。

### 8.2 結果（Table 2，20 次試驗，三者共用 PATCH-Router）

| Monitor | Inference ms / Hz | Intervention Signal Acc. | Resume Acc. | Task Completion Acc. |
|---|---|---|---|---|
| FIPER-style | 3.94 / 254 | 80%（16/20） | 35%（7/20） | 30%（6/20） |
| VLM monitor（GPT-4o） | 2850 / 0.35 | 85%（17/20） | 20%（4/20） | 15%（3/20） |
| **PATCH** | 18.1 / 55.2 | **90%（18/20）** | **90%（18/20）** | **85%（17/20）** |

- 指標定義：**Intervention Signal Acc.** = 對阻擋 active corridor 的干擾正確發出訊號；**Resume Acc.** = 障礙移除後正確判定清除；**Task Completion Acc.** = 恢復後成功完成任務。
- 延遲：本地 monitor 在單張 RTX 5090 上量；VLM 是 API 來回時間。PATCH 以 policy-matched 的 30 Hz 運作。
- **FIPER-style**：能偵測很多異常影格，但**辨識不出 clearance**，所以恢復與完成率低。純量失敗分數沒有「哪裡」的資訊，也就無法判斷「那裡已經清乾淨了」。
- **VLM monitor**：常常偵測得到阻擋事件，但 API 延遲讓結果**在接觸之後**才回來，而且需要針對預期事故類型設計 prompt。

### 8.3 Unseen deployment

![Fig.6 Unseen deployment](figs/PATCH/fig6.png)

*圖 6：換新桌墊、加入靜態雜物、把毛巾障礙換成泡棉紙。背景與靜態物體不與 active corridor 相交，所以維持 continue；泡棉紙只有在進入 corridor 並持續超過 evidence window 後才觸發介入。*

- 這把 **appearance shift** 和 **intervention relevance** 分開：外觀變了不代表要介入。

### 8.4 額外的 Router 質性示範（附錄 A.10）

![Fig.7 Multi-intervention towel rollout](figs/PATCH/fig7.png)

*圖 7：同一次連續的 towel-folding 部署中的三次介入（每列 5 格：policy active → disturbance appears → intervention begins → in progress → cleared / resumes）。第 1、2 次因為機器人 i 正在執行毛巾任務（¬free(i)）而選 peer_robot_int；第 3 次機器人 i 有空（free(i)）而選 self_recovery。*

![Fig.8 Cup-rack peer intervention](figs/PATCH/fig8.png)

*圖 8：cup-to-rack 策略執行中架子被撞倒。PATCH 在受影響的 placement target 上觸發；執行中的手臂 hold，PATCH-Router 選 peer_robot_int，隊友扶正架子後恢復放置。*

| Episode | 干擾 | 執行中手臂 | 隊友 | Router 決策 |
|---|---|---|---|---|
| Towel 1–5 | folding 區附近的障礙 | ¬free(i) | free(j) | peer_robot_int |
| Towel 6–10 | folding 區附近的障礙 | ¬free(i) | free(j) | peer_robot_int |
| Towel 11–15 | folding 區附近的障礙 | free(i) | 未查詢 | self_recovery |
| Cup-rack | 架子被撞倒 | ¬free(i) | free(j) | peer_robot_int |

- human_int 規則只是為了完整性而列出，示範中沒有用到。

---

## 9. 結論與限制

**結論（作者）**
- Action chunk 為局部化的 runtime monitoring 與 router 決策提供了有用的**感知結構**。
- Corridor projection、latent dynamics、self-motion filtering、evidence memory 各自都有貢獻。
- 離線評估在 clean、irrelevant change、transient obstruction 上誤報更少，同時保有對真正 execution blocker 的召回；真實機器人上能可靠介入並恢復，包括未見過的背景與障礙。

**限制（作者自述）**
1. 假設**校準過的工作空間**與**固定相機視角**；對大幅視角變化、相機移動、嚴重遮擋、移動平台或監控區域會變動的非結構化場景不穩健。
2. Corridor 依賴準確的 action-to-TCP projection、robot-camera calibration 與 workspace alignment。
3. 擴展到移動平台或結構較少的場景，可能需要 online calibration（例如結合表徵與校準的 3D foundation model 方法）。

**筆記者補充的評估限制**
- 規模小：400 個離線 window、2 個任務、1 種策略（ACT）、閉迴路每個 monitor 20 次試驗。
- C1–C4 是人為設計的事件，而且排除了「模糊修復」與「trigger-to-clear 轉換」的 window，也就是**最難判斷的邊界情況沒有被評估**。
- 沒有報告**偵測延遲**（trigger 比障礙進入 corridor 晚多少），也沒有 latch 參數的敏感度分析。
- 沒有 conformal 或其他統計保證；threshold 是 `D_train` 殘差的 p99.5 啟發式。
- 良性變化只測了「corridor 外的雜物」和「短暫遮擋」，**沒有測光照、相機微移、整體背景變化**這類全域 benign shift。

---

## 10. 可進一步研究的方向

以下分成「作者明確提到的」和「筆記者推論的」。後者是根據方法設計推出的研究缺口，論文本身沒有驗證。

### 10.1 作者明確提到

1. **Online calibration / 移動平台**：把 corridor 投影從固定、預先校準的相機，推廣到移動相機或移動底盤；作者建議結合 joint representation and calibration 的 3D foundation model 方法。

### 10.2 筆記者推論：方法本身的缺口

2. **不需要相機校準的 corridor**
   - 目前 corridor 依賴 FK + 相機外參。可以改用**學習式** corridor：例如策略內部 action token 對 visual patch 的 attention、可微分的末端位置預測，或直接在影像空間預測 TCP 軌跡（類似 visual trace）。
   - 研究問題：學出來的 corridor 能否接近幾何 corridor 的效果？在相機移動時是否更穩健？

3. **Self-motion mask 可能遮住「自身失敗」**
   - `S_t` 會把夾爪與被夾物體的區域排除。但很多失敗正好發生在這裡：**物體滑落、抓空、夾錯物體**。
   - PATCH 的設計目標是「外部」阻擋，所以這類**內生的執行失敗**很可能被過濾掉。
   - 研究方向：在 self-motion 區域內改用「**預期 vs. 實際的自身運動**」做比較（例如預期物體跟著夾爪移動，結果沒有），把 external innovation 與 internal execution failure 分成兩個通道。

4. **全域 benign shift 下的行為**
   - 光照、白平衡、相機微移會讓**所有** patch 的 NLL 上升，包括 corridor 內的。p99.5 threshold 與 belief memory 會怎麼反應？很可能 corridor 內全部超標而持續觸發。
   - 而且 belief memory 會在所有可疑 patch 填入預測值，**監控器的 context 會逐漸與真實場景脫節**。
   - 研究方向：區分「全域、從頭就存在」的 shift 與「局部、突然出現」的 innovation，例如用 corridor 外的殘差估計全域基線，再從 corridor 內扣除。

5. **「新常態」的接受機制（adapt vs. alarm）**
   - Belief memory 刻意不讓外部物體變成正常。但如果 corridor 內出現**持續、無害**的改變（物體被永久移動、但任務仍可完成），PATCH 會一直 hold。
   - 需要一個機制決定何時「把這個變化接受為新的正常狀態」：可以是 router 的介入結果回饋（介入後仍無法清除 → 改由策略重新規劃），也可以是對 latent dynamics 做受控的 online adaptation。
   - 這正好是 Adapt-or-Alarm 的問題：**同一份 innovation，哪些該拿來適應，哪些該保留為警報**。

6. **用策略內部的 foresight 取代外掛 dynamics model**
   - PATCH 另外訓練一個 ConvNet。若策略本身是 latent WAM（LiLa-WAM、LaWAM、VLA-JEPA），能否直接用策略自己的未來預測計算 patch innovation？
   - 好處是零額外訓練、表徵與策略一致；壞處是策略的預測可能跟策略犯一樣的錯（共同失效模式）。這個權衡值得量測。

7. **不確定性感知的 corridor**
   - 目前只用**一個** action chunk 建 corridor。生成式策略每次取樣可能走不同路線（多峰），障礙可能在「這次沒走、下次會走」的路線上。
   - 研究方向：取樣多個 chunk，建立**機率式 corridor**；或對**將要進入** corridor 的移動物體做預測性觸發，而不是等它已經進入。

8. **統計校準與偵測時效**
   - 把 p99.5 啟發式 threshold 換成 conformal prediction（如 FIPER / Foresight 的 functional CP），讓 clean execution 的 FPR 有保證。
   - 報告 detection delay、TWA（FIPER 的 timestep-wise accuracy）等時效指標；對 `λ`、`n_on`、`n_off` 做敏感度分析。

### 10.3 筆記者推論：評估與系統層面

9. **擴大評估規模與可控 benchmark**
   - 在模擬器（RoboTwin、LIBERO-Plus）裡程式化地注入 C1–C4 類事件，可以精確控制障礙出現的位置、時間、持續長度，產生數千個 episode。
   - 加入多種策略家族（diffusion policy、VLA），檢查 corridor 在不同 chunk 長度與 replan 頻率下的表現。
   - 評估被排除的「模糊修復」與「trigger-to-clear 轉換」邊界情況。

10. **多相機 / 3D corridor**
    - 目前只在 top-view 計分。障礙在高度方向的遮擋、或只在 wrist view 可見的情況會被漏掉。可以在 3D（點雲或 voxel）中建 corridor，再投影到多個視角。

11. **學習式 router 與介入價值**
    - Router 是手寫規則（夾爪力矩 ≤ 0.4 判斷 free）。可以改成依任務進度、介入成本學習的策略，或用 VLM 從 localized evidence 推理該用哪個技能。
    - 評估上應該報告**介入的淨價值**（介入成本、誤報代價 vs. 避免的失敗），而不只是 trigger 準確率（參考 research_assessment 提到的 RESCUE）。

---

## 個人筆記（與 Adapt-or-Alarm 的關聯）

- **空間分解的直接前例**：corridor 內 / 外 ≈ 我們的「任務相關 / 不相關 patch」。PATCH 用幾何投影，我們打算用 action token 對 patch 的 attention：不需要相機校準，但 attention 不一定忠實。如果模擬器能拿到 TCP 投影，可以把 PATCH 式幾何 corridor 當作**上界參考或消融**。
- **Belief memory 是「不要在可疑區域適應」的雛形**：它只作用在監控器的 context，不更新任何參數。我們的「遮掉任務相關 patch 再做 TTT」是把同一想法推到參數更新上，報告要明確引用這個關聯（見 10.2 第 5 點）。
- **PATCH 完全沒有模型更新**；預測器是獨立訓練的 ConvNet，不是策略內部 foresight（見 10.2 第 6 點）。
- **最有說服力的數字**：全域 DINO patch innovation 在 transient obstruction 下 FPR 0.97，支持「凍結監控副本在良性變化下會大量誤報」的論點。但要注意這是**短暫遮擋**，不是光照 / 背景這類全域 benign shift；PATCH 的 C2 只是「corridor 外加雜物」（見 10.2 第 4 點）。
- **RND-A 的 TPR 0.32** 可以拿來支持「只看動作不夠」：障礙擋路時策略照樣很有信心。這和 ActProbe 只看動作的設計形成對照。
- **指標格式可直接沿用**：依誤報來源拆開報 FPR（C1 / C2 / C3），我們可以把良性偏移的種類（光照、背景、相機、短暫遮擋）各自拆開報。
- **Self-motion mask 的盲點**（10.2 第 3 點）對我們也成立：如果我們的「任務相關 patch」包含夾爪周圍，而 TTT 又在那裡被遮掉，就要確認監控訊號在那裡仍然保留。
