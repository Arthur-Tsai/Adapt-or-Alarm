# VANE：Reliable Test-Time Training via Future Visual Representation Prediction

> **原標題**：VANE: Reliable Test-Time Training for Vision-Language-Action Models via Future Visual Representation Prediction
> **作者**：Hongjin Ji\*, Guoyang Xia\*, Luoyang Sun\*, Fangxiang Feng, Lei Ren†‡（\*同等貢獻；†project leader；‡通訊作者）
> **單位**：香港中文大學（深圳）、北京郵電大學、中國科學院自動化研究所、中國科學院大學、理想汽車（Li Auto）
> **來源**：arXiv:2608.09448v2 [cs.RO]（2026/08/12）
> **程式碼**：論文未提供

---

## 名詞對照表

| 英文原文 | 意思 |
|---|---|
| **Test-Time Training (TTT)** | 部署時用自監督目標在無標籤測試資料上更新少量參數 |
| **reliable TTT** | 本文定義：候選更新被**選擇性**引入，且壓制 task interference 或錯誤線上優化造成的退步 |
| **latent prompt** | 一組可學習的 token（本文每個 16 × 1024），插入策略作為可調的條件；TTT 時只更新它 |
| **TTT-VLA** | 本文的直接前作：聯合訓練動作預測與 state grounding，部署時只調 latent prompt |
| **proxy task / proxy objective** | 部署時可計算的自監督代理任務，用來產生 TTT 的梯度 |
| **state grounding (SG)** | TTT-VLA 的 proxy：從影像預測目前的機器人狀態 |
| **target observability** | proxy 要求之一：目標在部署時不需專家動作、獎勵或成功標籤就能取得 |
| **policy relevance** | proxy 要求之二：優化它要能提供與策略有關、暴露互動造成之變化的訊號 |
| **Mixture of Latent Prompts (MoLP)** | 8 個共享 latent prompt 組成的 **prompt bank**，由 context router 選 top-2 加權組合 |
| **context router** | 依目前 vision–language context `c_t` 計算 prompt 選擇機率的線性層；TTT 時凍結 |
| **load-balancing loss** (`L_lb`) | 讓各 prompt 被均衡使用的 MoE 標準正則 |
| **World-Predictive Interface (WPI)** | 本文的 proxy：從目前觀測、prompt 與 action context 預測 **k = 8 步後**的凍結 V-JEPA 2 visual tokens |
| **QwenPi / QwenWPI** | QwenPi：StarVLA-α 框架下以 Qwen 為基礎的 flow-matching VLA（用 state grounding）；QwenWPI：把 state grounding 分支換成 WPI |
| **SG-LP / FP-LP** | state-grounded single latent prompt / future-predictive single latent prompt |
| **Latent-Action DiT** | WPI 的網路：序列為 `[prompt ∣ present visual latent ∣ action tokens]` |
| **delayed target** | WPI 的目標要等 `o_{t+k}` 出現才有，不能立即計算 loss |
| **closed-loop coupling** | 若立即部署候選 prompt，它會改變動作，進而改變之後用來評估它的未來觀測 |
| **AGV-TTT**（Attention-Gated and Validation-Driven TTT） | 本文的部署協定：attention 事件觸發提議、未來證據決定是否 commit |
| **endogenous event detection** | 用策略內部的 cross-layer attention 變化偵測互動轉折（接觸、抓取、抬起） |
| **shadow update / shadow copy** (`P_cand`) | 在 prompt bank 的副本上做更新，live prompt (`P_old`) 照常控制機器人 |
| **focused loss** (`L_focus`) | 只在 attention 最高的 32 個 visual token 上計算的未來預測誤差 |
| **future validation** | 用接下來 `H_v` 個未來配對，比較 `P_old` 與 `P_cand` 的預測誤差 |
| **paired randomness** | 驗證時兩個 prompt 使用完全相同的輸入、focus 權重、高斯噪聲與 flow time |
| **atomic commit / rollback** | 通過驗證則一次提交整個 prompt bank 與 optimizer state；否則全部丟棄 |
| **Accept-All** | 消融：保留事件觸發與 shadow 提議，但不驗證、全部接受 |
| **Offline / Online TTT** | 在預先蒐集的 buffer 上調好再固定評估 / 每有一個有效配對就立刻更新並部署 |
| **VM / VA** | SimplerEnv Google Robot 的 Visual Matching / Variant Aggregation 兩種評估設定 |

---

## 一句話總結

**VANE** 想讓 VLA 的 latent-prompt TTT **可靠**：(1) **MoLP** 用 context router 從 8 個共享 latent prompt 中選 top-2，避免不同任務的修正方向互相干擾；(2) **WPI** 把 proxy 從「預測目前狀態」改成「**預測 8 步後的凍結 V-JEPA 2 visual tokens**」，讓 TTT 學的是動作造成的未來後果；(3) **AGV-TTT** 只在策略內部 attention 劇烈重分佈時，在 **shadow copy** 上提議一次更新，等接下來 4 個未來配對證明「focused loss 變好、global loss 沒變差、多數配對支持」才 **atomic commit**，否則 rollback。SimplerEnv WidowX 從對應 TTT baseline 的 68.0% 提升到 **71.2%**，backward 次數少 **98.7%**；但在 Google Robot 上，元件的優劣排序改變，增益不一致。

---

## 摘要（翻譯）

Test-time training (TTT) 提供了一種從無標籤部署串流輕量地適應 VLA 策略的方法，但在閉迴路操作中仍難以可靠使用。共享的適應空間可能混合互不相容的任務修正，而線上更新可能在其後果揭曉之前就改變後續動作。我們提出 VLA 策略的可靠 TTT 框架 **VANE**。VANE 以目前的 vision–language context 為條件做 prompt 適應，並從已執行動作的**未來視覺後果**中學習。候選更新與 live policy 隔離，在後續觀測上評估，只有在獲得未來證據支持時才提交，使適應具選擇性且可逆。在 SimplerEnv WidowX 上，VANE 比對應的 TTT baseline 平均成功率高 3.2 個百分點。Google Robot 上的結果進一步顯示，部署時的增益仍依任務與機器人形態而定。這些結果共同展示了一種受約束、以證據為基礎的互動中 VLA 適應方法。

![Fig.1 Overview of VANE](figs/VANE/fig1.png)

*圖 1：(a) MoLP 從共享 prompt bank 組合依 context 而定的 latent prompt，不需要 task identifier；上方數字為固定 checkpoint 下 No TTT 64.1、shared prompt 63.3、per-task prompts 66.1、task-local stream 68.5。(b) 上方比較兩種 deployment-observable proxy：state grounding 提供立即可得的同時刻目標，WPI 用延遲觀測提供跨時間、action-conditioned 的監督；下方是 WPI 的實作。(c) AGV-TTT 用 cross-layer attention redistribution 提議 shadow update，經配對的 future validation 後才 commit：「Attention decides when to propose; future evidence decides whether to commit.」*

---

## 1. 研究動機

### 1.1 為什麼要 TTT

- 即使機器人形態固定，把 VLA 適應到新任務或新視覺環境仍昂貴：需要帶動作標籤的示範、反覆微調與調參；任務越多，越容易變成一堆各自調過的策略，而不是一個可維護的系統。
- 部署本身會自然產生**無標籤的視覺觀測串流**。理想的適應機制應該：利用這種隨手可得的監督、保留共享 backbone、能表示任務相依的修正，並**防止有害更新直接進入閉迴路控制器**。
- **TTT-VLA**（2606.03127）已證明 latent prompt 能把自監督 proxy 接到凍結 VLA 上、只在部署時更新 prompt。但它沒回答：更新在**異質任務**與**閉迴路互動**下是否可靠？

### 1.2 作者在 QwenPi 上觀察到的不可靠

- Latent-prompt TTT 在不同任務、不同視覺條件下結果不一致：對某個設定有益的更新可能讓另一個變差；未經驗證的線上更新可能降低已部署策略的表現。

### 1.3 三個設計挑戰

| 挑戰 | 觀察 | 對應設計 |
|---|---|---|
| **1. Prompt 適應強烈依任務而定** | 固定 checkpoint 下 No TTT 64.1%；四任務共用一個 prompt 聯合優化降到 63.3%；各任務獨立 prompt 66.1%。單一 prompt 會糾纏異質甚至衝突的修正方向；完全獨立又丟掉可重用的結構 | **MoLP**：保留共享、又讓 context 組合不同修正 |
| **2. Proxy objective 決定 prompt-only TTT 的用處** | Proxy 要同時滿足 target observability 與 policy relevance。State grounding 可觀測，但目標低維、依形態而定、與當前影像同步，可以不理解場景如何演變就被優化 | **WPI**：用凍結影片表徵 encoder 把延遲的 RGB 觀測變成語意結構化的未來目標 |
| **3. 預測式 proxy 改變了線上優化問題** | State grounding 的目標當下就有；WPI 的目標要等 `o_{t+k}`，且每個配對都要編碼、比較 token 級表徵。更重要的是，**立即部署候選 prompt 會改變產生其驗證資料的動作** | **AGV-TTT**：shadow 提議 + 未來驗證後才 commit |

- VANE 這個名字取自 weather vane（風向標）：隨環境變化而轉向，但始終錨定在穩定的結構上。

### 1.4 貢獻

1. 系統性診斷 QwenPi 上的 latent-prompt TTT，證明異質任務需要依 context 而定的修正；提出 **MoLP**。
2. 提出 proxy 的兩個要求（target observability、policy relevance），以**未來視覺表徵預測**實作為 **WPI**，得到 QwenWPI。
3. 揭露預測式 TTT 的兩個挑戰（delayed targets、closed-loop coupling），提出 **AGV-TTT**：把策略內部 attention 轉折轉成隔離的 shadow 提議，在配對的未來觀測上驗證後 atomic commit 或 rollback。

---

## 2. 相關研究

### 2.1 VLA 與 predictive interfaces
- 通才 VLA：RT-2、OpenVLA、RT-1、Open X-Embodiment、Octo；flow-matching 動作生成：π0、**StarVLA-α**。
- 本文的受控 backbone 是 **QwenPi**（依 StarVLA-α 實作）。QwenWPI 保留相同的 VLM 與 action-policy 模組，只換 proxy interface，以隔離未來視覺潛表徵預測的效果。
- 預測式表徵學習：**V-JEPA 2**（在潛空間預測未來影片表徵）、FutureVLA、Causal World Modeling（把未來動態納入預訓練或聯合學習）。QwenWPI 則把凍結的 visual target encoder 與策略 backbone 固定，**只把未來視覺表徵當作部署時的 prompt-only 優化目標**。

### 2.2 LLM / VLM / VLA 的 TTT
- 視覺：TTT（Sun 2020，自監督輔助任務）、Tent（熵最小化）、CoTTA、EATA。
- 基礎模型：LLM 在檢索到的鄰近文本上 TTT；VLM 的 test-time prompt tuning（跨增強視圖一致且自信的預測）。這些是**靜態預測**，更新不會決定下一個觀測。
- VLA 的閉迴路挑戰：更新會改變之後的動作，也就改變之後可用的適應資料。
  - **TTT-VLA**：聯合訓練動作預測與 state grounding，部署時只調 latent prompt。
  - **T³VF**（同期）：預測與實際的未來影像配對 + action-variance filtering，適應 visual-foresight 策略。
  - **Test-time RL**：需要明確的測試時獎勵。
- **VANE 的差異**：保留 latent-prompt 適應，但加上 context routing、future-latent 監督，以及 shadow update 在閉迴路部署前的未來驗證。

---

## 3. 方法

### 3.1 Overview

策略在 latent prompt `p_t` 條件下預測 action chunk：

$$\hat A_t = \pi_\Theta(o_t, \ell;\ p_t),\qquad \hat A_t\in\mathbb R^{16\times7}\tag{1}$$

三個元件是**依序**的管線，而非三個獨立模組：

| 元件 | 回答的問題 |
|---|---|
| **MoLP** | **調什麼**（what to adapt） |
| **WPI** | **用什麼訊號調**（adaptation signal） |
| **AGV-TTT** | **何時提議、是否部署**（when to propose, whether to deploy） |

**訓練（機器人資料）**：policy、prompt bank、router 聯合學習

$$\mathcal L_{train} = \mathcal L_{act} + \lambda_{wpi}\,\mathcal L_{wpi} + \lambda_{lb}\,\mathcal L_{lb}\tag{2}$$

實作中 `λ_wpi = 0.1`、`λ_lb = 0.01`。

**部署**：**只有 latent-prompt bank 可更新**；policy backbone、router、預測模組全部凍結 → 受約束、可驗證、可逆。

### 部署時的完整流程（Algorithm 1）

```
初始化 live prompt / optimizer (P, m)；沒有 pending candidate
for 每個控制步 t:
    if 有 pending candidate 且有新的 WPI 配對 (o_{t−k}, o_t):
        用 paired randomness 分別以 P_old、P_cand 計算 focus / global 預測誤差
        if 已收集 H_v = 4 個驗證配對:
            若式 (8) 成立 → atomic commit (P_cand, optimizer state)；否則保留 P_old
            清除 candidate
    用 live prompt 生成 a_t，同時擷取 attention
    if 偵測到 attention event 且沒有 pending candidate:
        凍結 attention 推得的 focus 規格（top-32 tokens 與權重）
        在 shadow copy 上對 L_focus 做一步 AdamW
        還原 live state，把 candidate 標記為 pending
    執行已經生成好的 a_t
```

### 3.2 Context-Routed Mixture of Latent Prompts (MoLP)

- 單一 latent prompt 把異質任務修正塞進同一塊參數；完全獨立 prompt 又丟掉跨任務結構 → 維護一個 **global prompt bank** `P = {P_i}_{i=1}^E`，學習稀疏、依 context 的組合：

$$q_t = \mathrm{softmax}(W_r c_t + b_r),\quad S_t = \mathrm{TopK}(q_t, K),\quad p_t = \sum_{i\in S_t}\frac{q_{t,i}}{\sum_{j\in S_t} q_{t,j}}\,P_i\tag{3}$$

| 項目 | 設定 |
|---|---|
| `c_t` | 最終投影 VLM 表徵的**最後一個有效 token**，同時摘要目前影像與指令 |
| Bank 大小 | **E = 8**，形狀 [8, 16, 1024]，每個由 N(0, 0.02²) 獨立初始化 |
| 路由 | **top-2**（K = 2） |
| 分區 | bank **不**依任務或形態分區，讓相關任務重用 prompt 元件 |
| 路由頻率 | 每個新控制觀測重新計算，並在產生該 chunk 的所有 flow-matching 迭代中固定 |
| 正則 | `L_lb = E · Σ_i f_i q̄_i`（`f_i`：路由到 prompt i 的比例，`q̄_i`：平均路由機率） |
| TTT 時 | router 凍結，只優化 prompt bank `P` |

- 好處：適應空間精簡，行為依 vision–language context 而定，**不需要外部提供 task identifier**。

### 3.3 World-Predictive Interface (WPI)

- **設計取捨**：proxy 要在 target observability 與 policy relevance 之間平衡。State grounding 立即可得，但只是同時刻、依形態而定的監督，可以不建模互動結果就被優化。WPI 用之後的觀測保留「無標籤可得」的性質，並要求可調 prompt 從目前觀測與 action context **預測未來的凍結視覺表徵**。
- 凍結 **V-JEPA 2** encoder `f_ω` 擷取現在與延遲的 visual tokens：`Z_t = f_ω(o_t)`、`Z_{t+k} = f_ω(o_{t+k})`，**k = 8**。
- **Latent-Action DiT** 的 query：

$$Q^{(0)}_\tau = \big[\,p_t\ \big|\ E_z(Z_t)\ \big|\ E_a(A_\tau, \tau)\,\big]\tag{4}$$

- Visual-latent tokens 與 action tokens 透過**共享 self-attention**交換資訊 → 預測以策略的動作相關 context 為條件，而不只是目前影像。
- 由 `Z_t` 初始化的 slot 直接解碼成延遲表徵 `Ẑ_{t+k}`：

$$\mathcal L_{wpi} = \frac{1}{NC}\big\|\hat Z_{t+k} - \mathrm{sg}(Z_{t+k})\big\|^2_F\tag{5}$$

  （N、C 為 visual token 數與寬度；所有 token 與通道的平方誤差平均）
- 訓練時與動作生成聯合優化；部署時延遲觀測提供目標，梯度**只流向 prompt bank**。
- 作者強調：QwenWPI **不是**獨立的世界模型，也不取代動作策略；「world-predictive」只是指一種類似世界模型、預測未來視覺表徵的監督介面。

**架構細節（附錄 B）**
- **Visibility mask**：沿用 TTT-VLA 的策略，**訓練時遮掉 action query → prompt key 的直接連結**，推論與 prompt-only TTT 時再打開。目的：避免 action branch 在訓練時過早依賴 latent prompt，同時讓適應後的 prompt 能在部署時調變凍結的 action branch。
- Prompt / visual 與 action tokens 用**分開的 feed-forward 分支**、共享 attention。
- Action 目標：`A_1 ∈ R^{16×7}`、`A_0 ~ N(0, I)`、`u ~ Beta(1.5, 1.0)`、`τ = (η − u)/η`（η = 0.999）、`A_τ = (1−τ)A_0 + τA_1`；預測常數速度 `A_1 − A_0`。

### 3.4 Attention-Gated and Validation-Driven TTT (AGV-TTT)

**核心觀察**：Online TTT 把每個有效配對都當成同樣適合更新。但 attention 視覺化顯示清楚的時間結構：例行運動時 attention 相對穩定；**接觸、抓取閉合、抬起**時出現明顯的跨層重分佈。

**(a) Endogenous event detection（何時提議）**
- Live prompt 照常推論 `a_t`，同時蒐集兩個 attention 通道：(i) **action-to-VLM** cross-attention；(ii) **action-to-predictive-latent** attention。
- 對通道 c、去噪步 u、DiT 層 l 的正規化 attention 分布 `a^c_{t,u,l}`：

$$\Delta^c_t = \frac{1}{|U||L|}\sum_{u,l}\tfrac12\big\|a^c_{t,u,l} - a^c_{t-1,u,l}\big\|_1\tag{6}$$

- 穩健正規化（附錄 C）：`r^c_t = (Δ^c_t − median(H^c_t)) / max(1.4826·MAD(H^c_t), ε)`，`H^c_t` 為 rolling history。
- 任一通道**同時**超過絕對閾值與穩健閾值即觸發；有 warm-up、cooldown、以及「同時只允許一個 pending candidate」的保護。
- 偵測在 `a_t` 生成**之後**進行，所以由此產生的提議不會回頭影響觸發它的動作。

**(b) Attention-focused shadow proposal**
- 用 predictive-latent attention 選出高 attention 的 visual token 集合 `K_t`（**top-32**），權重 `F_{t,n}`；token 誤差 `e_{t,n}`：

$$\mathcal L_{focus,t} = \sum_{n\in K_t} F_{t,n}\,e_{t,n},\qquad P_{cand} = \mathrm{Update}(P_{old};\ \mathcal L_{focus,t})\tag{7}$$

- Focus 權重：在選定的後段 DiT 層（single-prompt WPI 取最後 4 層、WPI + MoLP 取最後 8 層）與 flow step 上，逐層正規化後平均（附錄式 13）。
- 選出的 token 與權重 **detach 並凍結**，整個提議–驗證週期重用。
- 更新在 **shadow copy** 上執行：一步 AdamW（lr 1e-7、β = (0.9, 0.999)、wd 0.01）；live prompt 與 optimizer state **立即還原**，候選在驗證前無法影響控制。

**(c) Future validation 與 atomic deployment（是否 commit）**
- 接下來 `H_v = 4` 個有效 WPI 配對上，舊 / 候選 prompt 用**相同的輸入、focus 權重、高斯 action noise、flow time** 評估（每個分支前重設 CPU / CUDA 亂數狀態，之後還原）；因為沒有專家動作，兩者使用相同的 zero action anchor，只比較未來潛表徵的預測誤差。
- 相對改善：`R_x = (L̄^old_x − L̄^cand_x) / max(|L̄^old_x|, ε)`，x ∈ {focus, global}。
- 接受條件：

$$R_{focus} > 0,\qquad R_{global}\ \ge\ 0,\qquad \sum_{j=1}^{H_v}\mathbb 1\big[R^{(j)}_{focus} > 0\big] > \frac{H_v}{2}\tag{8}$$

  即：event-focused 表徵變好、全域沒有退步、而且在多數後續配對上都有益。
- 接受 → 整個 prompt bank **連同 optimizer state** atomic commit；否則兩者都丟棄。（AdamW 對整個 [8, 16, 1024] bank 維護動量，所以 snapshot / commit / rollback 都要包含完整 bank 與 optimizer state。）
- 前 `H_v − 1` 個驗證影格的動作**一律用舊 prompt**；最後一次驗證在該影格動作生成前完成。
- Commit 前還會做 finite-loss、參數、步數檢查；無法在 episode 內完成驗證的候選直接丟棄。

**State-grounded AGV 變體**（用來測試 proposal–validation–commit 抽象能否遷移到其他 proxy）：只用 action-to-VLM attention、state-grounding proxy、3 個配對的多數決，接受 margin 1e-6（WPI 版為 0）。

---

## 4. 診斷與機制分析

> 作者明確區分：這一節的觀察是**動機與背景**，不作為方法有效性的直接證據。

### 4.1 Task-dependent prompt interference（Table 1）

固定 checkpoint 的 state-grounded **single-prompt Offline TTT**，在不同任務子集上調 prompt，再評估全部四個任務，報告相對 No TTT 的變化：

| 調適子集 | Stack | Carrot | Spoon | Eggplant | 平均 |
|---|---|---|---|---|---|
| Task-specific prompts（各任務各一） | +2.5 | +3.1 | 0.0 | +2.6 | +2.0 |
| Carrot + Eggplant | +5.2 | +10.4 | +1.1 | 0.0 | **+4.1** |
| Carrot + Spoon | −1.1 | +4.2 | +2.1 | +1.0 | +1.5 |
| Spoon + Eggplant | +4.1 | +4.2 | −2.1 | −1.1 | +1.3 |
| Stack + Carrot | −2.1 | +1.0 | +1.1 | +1.0 | +0.2 |
| Stack + Eggplant | +4.1 | +11.5 | **−6.2** | +1.0 | +2.6 |
| Stack + Spoon | +4.1 | +8.3 | 0.0 | +3.1 | +3.9 |
| Carrot + Spoon + Eggplant | −2.1 | **+16.7** | −2.1 | +3.1 | **+4.1** |
| Stack + Carrot + Eggplant | +2.0 | +5.2 | 0.0 | +3.1 | +2.6 |
| Stack + Carrot + Spoon | +3.1 | +2.1 | +4.2 | +2.1 | +2.8 |
| Stack + Spoon + Eggplant | +2.0 | −1.1 | 0.0 | +1.0 | +0.5 |
| **All four tasks** | −0.6 | +2.1 | **−5.7** | +1.0 | **−0.8** |

- Prompt 適應在任務間**不均勻遷移**；四任務共用的 prompt 同時輸給 No TTT 與 task-specific。
- 某些子集讓部分任務大幅提升、同時讓其他任務退步 → 符合「異質 context 共用一個 prompt 時的任務相依干擾」。

### 4.2 Action-to-VLM attention 在互動轉折時的變化

![Fig.2 Policy-internal cross-layer attention changes](figs/VANE/fig2.png)

*圖 2：(a) Stack Blocks rollout 的 RGB（上）與 action-query → VLM image-patch attention（下），共用同一個 episode 層級的色階。(b) 36 層 DiT 的 action-to-VLM attention 時間重分佈。(c) 層平均的 attention-change 曲線。接觸 / 閉合及之後的 post-grasp 轉換附近出現明顯重分佈。*

- 這個 event score 衡量的是**整個 attention 分布的重分佈**，而不是最大響應的語意位置。
- 作者自己強調：這是**單一 rollout 的示意**，**不是**量化的事件偵測 benchmark，沒有 precision / recall。所以 attention 變化只當作「何時考慮提議」的無標籤內部線索；提議是否有益是另一個問題，由 4.2.4 的驗證消融回答。

### 4.3 Visual-representation distribution shift（Table 2）

- 參考集：RT-1 與 Bridge 各 500 幀共 1,000 幀；每個測試 suite 也取 1,000 幀；都過非適應的 QwenPi，把最後一層 Qwen3-VL image tokens 平均成 2,560 維。
- 前處理只在參考集上擬合；比較原始標準化空間（2,560 維）與保留 95% 變異的 PCA 空間（681 維）。
- 計算 biased RBF-MMD（bandwidth 用參考集的 median pairwise distance）；以**整個 episode** 為單位 bootstrap 500 次。

| 測試 suite | PCA-95（681 維） | Raw standardized（2,560 維） |
|---|---|---|
| WidowX | 0.330 [0.326, 0.338] | 0.348 [0.343, 0.358] |
| Google Robot | 0.262 [0.259, 0.269] | 0.262 [0.260, 0.271] |

- WidowX 離 RT-1/Bridge 參考分布較遠。作者只把它當**分布背景**：MMD 不衡量動作語意、形態動力學或閉迴路難度，也**不用來預測 TTT 增益**。

---

## 5. 實驗

### 5.1 設定

| 項目 | 設定 |
|---|---|
| Backbone | **QwenPi**（全部變體相同 backbone 與訓練配方） |
| 訓練資料 | Bridge + RT-1，等機率取樣 |
| Checkpoint | 結果平均 **50K、60K、70K、80K** 四個連續 checkpoint；**不用評估成功率選 checkpoint** |
| Benchmark | SimplerEnv **WidowX**：Stack Green Cube on Yellow Cube、Put Carrot on Plate、Put Spoon on Table Cloth、Put Eggplant in Basket |
| | SimplerEnv **Google Robot**：Pick Coke Can、Move Near、Open/Close Drawer、Put in Drawer；**VM** 與 **VA** |
| 執行 | 重疊的 action chunk 以 benchmark 的 adaptive temporal ensemble 合併，每步只執行第一個動作 |
| 公平性 | 各變體列舉相同的初始條件，但**沒有**強制 common-random-number rollout |

**TTT 協定**

| 協定 | 說明 | 優化設定 |
|---|---|---|
| **No TTT** | prompt 不變 | — |
| **Offline TTT** | 在預先蒐集的無標籤 suite buffer 上調 prompt，之後固定評估（沿用 TTT-VLA） | AdamW lr 1e-5、batch 64；WidowX 500 步、Google 1000 步 |
| **Online TTT** | 每有一個有效 self-supervised 配對就立即更新並部署 | batch 1、每配對一步 AdamW、lr 1e-7 |
| **AGV-TTT** | attention 事件提議、未來驗證後才部署 | 每次提議一步 shadow AdamW、lr 1e-7 |

- 公開比較表中的 TTT 除非另外註明，都是 **Offline TTT**。

### 5.2 與既有策略比較

**WidowX（Table 3）**

| 方法 | Carrot | Eggplant | Spoon | Cube | Overall |
|---|---|---|---|---|---|
| RT-1-X | 4.2 | 0.0 | 0.0 | 0.0 | 1.1 |
| OpenVLA | 0.0 | 4.1 | 0.0 | 0.0 | 1.0 |
| SpatialVLA | 20.8 | 70.8 | 20.8 | 25.0 | 34.4 |
| Magma | 29.2 | 91.7 | 37.5 | 20.8 | 44.8 |
| Octo-Base / Small | 8.3 / 9.7 | 43.1 / 56.9 | 12.5 / 47.2 | 0.0 / 4.2 | 16.0 / 29.5 |
| RoboVLMs | 20.8 | 79.2 | 45.8 | 4.2 | 37.5 |
| InstructVLA | 40.3 | 94.4 | 43.1 | 9.7 | 46.9 |
| π0 | 36.1 | 81.9 | 45.8 | 26.4 | 47.6 |
| CogACT | 37.5 | 91.7 | 58.3 | 20.8 | 52.1 |
| ThinkAct | 37.5 | 70.8 | 58.3 | 8.7 | 43.8 |
| TTT-VLA（π0.5 + SG-LP + TTT） | **74.5** | 76.0 | 71.0 | **48.0** | 67.4 |
| QwenPi + SG-LP + TTT | 58.0 | 95.6 | 83.9 | 18.2 | 63.9 |
| QwenPi + MoLP + AGV-TTT | 64.6 | **97.1** | **84.9** | 28.4 | 68.8 |
| QwenWPI + FP-LP + TTT | 63.1 | 90.2 | 73.9 | 44.9 | 68.0 |
| **QwenWPI + MoLP + AGV-TTT（VANE）** | 68.8 | 94.5 | 77.3 | 44.3 | **71.2** |

- QwenPi 家族：63.9 → 68.8；QwenWPI 家族：68.0 → **71.2**，也比 TTT-VLA 公布的 67.4 高 3.8 點。
- 作者提醒：每對比較同時改了 prompt 結構與更新協定；跨系統比較還改了 backbone 與訓練資料 → 元件歸因見 5.3。

**Google Robot，與 TTT-VLA 對齊的三任務（Table 4）**

| 方法 | Coke VM | Coke VA | Move VM | Move VA | Drawer VM | Drawer VA | Overall |
|---|---|---|---|---|---|---|---|
| π0-FAST（微調） | 75.3 | 77.6 | 67.5 | 68.2 | 42.9 | 31.3 | 60.5 |
| TTT-VLA | 85.0 | 79.3 | 71.7 | 55.2 | 60.6 | 45.8 | 66.3 |
| QwenPi + SG-LP + TTT | 87.6 | 78.7 | 79.3 | 66.9 | **68.2** | 49.3 | 71.7 |
| **QwenPi + MoLP + AGV-TTT** | **94.8** | **85.8** | **87.5** | **71.9** | 65.3 | 55.1 | **76.7** |
| QwenWPI + FP-LP + TTT | 84.3 | 82.4 | 81.6 | 68.8 | 64.8 | **59.8** | 73.6 |
| QwenWPI + MoLP + AGV-TTT | 89.1 | 83.7 | 83.3 | 67.5 | 55.2 | 55.4 | 72.4 |

- QwenPi 家族 71.7 → 76.7；但 **QwenWPI 家族 73.6 → 72.4（下降）** → 未來預測式 prompting 在這個子集上並非一致較好。
- 最強的是 **state-grounded** 的 QwenPi + MoLP + AGV-TTT，比 TTT-VLA 高 10.4 點，但跨系統差異無法隔離 backbone、資料、適應的影響 → 作者把 Google 當作**邊界與適用範圍測試**。

**Google Robot，完整四任務（Table 5）**

| 方法 | Put in Drawer VM | Put in Drawer VA | Overall（8 項平均） |
|---|---|---|---|
| QwenPi + SG-LP + TTT | **72.0** | 63.4 | 70.7 |
| QwenPi + MoLP + AGV-TTT | 60.2 | 52.9 | **71.7** |
| QwenWPI + FP-LP + TTT | 19.0 | 56.0 | 64.6 |
| QwenWPI + MoLP + AGV-TTT | 58.8 | **70.4** | 70.4 |

- 加入 Put in Drawer 後，QwenWPI 家族 64.6 → 70.4，主要來自 Put in Drawer VM 19.0 → 58.8 → **end-to-end 增益依任務組成而定**。

### 5.3 Controlled evaluation：元件歸因

**WidowX（Table 6，四 checkpoint 平均）**

| Proxy | Prompt | No TTT | Offline | Online | AGV |
|---|---|---|---|---|---|
| State | Single | 64.3 | 63.9 | 64.7 | 65.9 |
| State | MoLP | 67.5 | 68.1 | 67.8 | 68.8 |
| WPI | Single | 67.5 | 68.0 | 67.5 | 69.0 |
| WPI | MoLP | 70.7 | 69.4 | 70.3 | **71.2** |

**Google Robot（Table 7，四任務）**

| Proxy | Prompt | No TTT | Offline | Online | AGV |
|---|---|---|---|---|---|
| State | Single | 73.6 | 70.7 | 74.0 | **74.0** |
| State | MoLP | 72.3 | 71.7 | 71.6 | 71.7 |
| WPI | Single | 64.2 | 64.6 | 64.7 | 65.3 |
| WPI | MoLP | 70.1 | 70.2 | 70.5 | 70.4 |

| 因素 | WidowX | Google Robot |
|---|---|---|
| **MoLP vs. Single** | 每個配對都更好：State +2.9～+4.2、WPI +1.4～+3.2；**No TTT 欄就已經更好** → 部分增益來自訓練時的 prompt 結構 | 只在 WPI 列一致改善；State 列**沒有**改善 |
| **WPI vs. State** | 8 個配對全勝；No TTT 差距已有 +3.2（Single、MoLP 都是）→ 絕對優勢大多在 TTT 前就存在；有 TTT 時差距 1.3–4.1 | **8 個配對全輸** |
| **AGV vs. 其他協定** | 每一列最好，也是**唯一四列都優於 No TTT** 的協定；相對 No TTT +1.6 / +1.3 / +1.5 / **+0.5**；相對 Online +1.2 / +1.0 / +1.5 / +0.9 | 不一致：兩個 WPI 列與 State–Single 小幅改善，**State–MoLP 變差** |

- 作者結論：WPI 在 WidowX 上是較強的 proxy-conditioned policy interface，但**這些比較本身並不能證明 WPI 讓 TTT 帶來更多的增量**——相對各自 No TTT 的改善依協定而定。

### 5.4 Is future validation necessary?（Table 8，single-prompt QwenWPI，WidowX）

| 協定 | Event gate | Future validation | 成功率 |
|---|---|---|---|
| Online TTT | – | – | 67.5 |
| Event + Accept-All | ✓ | – | 67.3 |
| **AGV-TTT** | ✓ | ✓ | **69.0** |

- Accept-All 保留同樣的 attention 偵測與 shadow 提議，但不驗證、全部接受 → 67.3，**略低於** Online TTT。
- 未來驗證帶來 **+1.7** → 增益**不是**來自事件觸發的稀疏化，而是來自驗證濾掉不利的候選。

### 5.5 Optimization efficiency（Table 9，single-prompt QwenWPI，每個 checkpoint 評估平均）

| 協定 | Backward 次數 | Validation forward 次數 | 成功率 |
|---|---|---|---|
| Online TTT | 45,824 | – | 67.5 |
| AGV-TTT | 612 | 4,831 | 69.0 |

- AGV 只在 **1.3%** 的可用影格觸發 backward，backward 減少 **98.7%**（約 75×）。
- **只有 19.4% 的提議被接受**，多數 shadow 提議從未進入部署的策略。
- 作者只報告優化次數，**不換算成 wall-clock 加速**（因為多了 4,831 次驗證 forward）。

---

## 6. 結論與限制

**結論（作者）**
- VANE 結合 context-routed MoLP、未來視覺表徵預測，以及 attention-gated、validation-driven 的更新。Attention 重分佈找出值得提議 shadow update 的互動轉折，後續觀測決定候選要 commit 還是 rollback。
- WidowX 上，學到的 WPI–MoLP 介面把非適應策略從 64.3% 提升到 70.7%，AGV-TTT 再提升到 71.2%；AGV 是唯一在四種 proxy–prompt 組合上都改善 checkpoint 平均表現的協定，且 backward 減少 98.7%。
- Google Robot 的結果顯示適應增益依任務與形態而定，界定了這些增益的普遍性。

**限制（作者在文中承認的）**
1. Google Robot 上元件排序改變；WPI 不如 state grounding；AGV 不一定有益。
2. Attention 事件只用單一 rollout 示意，沒有偵測器的 precision / recall 評估。
3. 方法之間沒有強制 common random numbers。
4. MMD 分析只是描述性背景，不能解釋或預測 TTT 增益。

**筆記者補充的限制**
- **只有模擬**（SimplerEnv），沒有真實機器人。
- **TTT 的增量很小**：相對 No TTT 只有 +0.5～+1.6；「比 baseline 高 3.2 點」大部分來自 MoLP 與 WPI 在**訓練時**造成的差異。
- 沒有報告標準差或信賴區間（四個 checkpoint 平均，但沒有變異）。
- 驗證準則只看**預測誤差**，從不檢查任務是否成功或策略行為是否變好。
- 測試情境是 SimplerEnv 的 sim-to-real 視覺差距，**沒有**刻意注入的分佈偏移（光照、相機、干擾物），也沒有失敗情境的分析。
- **TTT 是 episode 內還是跨 episode 累積**，論文沒有明確說明（附錄只說「無法在 episode 內完成驗證的候選會被丟棄」）。

---

## 7. 可進一步研究的方向

### 7.1 作者提到的
- 論文沒有獨立的未來工作章節；結論只指出 Google Robot 的結果「界定了增益的普遍性」，隱含需要研究**何時、在哪些任務 / 形態上** TTT 有益。

### 7.2 筆記者推論：方法本身

1. **驗證準則與「失敗吸收」**
   - 驗證只要求「預測誤差變小」。如果失敗本身讓預測誤差變大（例如物體掉落、抓空），把 prompt 調成能預測這些失敗後果的更新**會通過驗證**——模型學會把失敗當作正常動態。
   - 研究方向：在驗證中加入**任務層級訊號**（進度估計、失敗偵測器），或在疑似失敗的時段**禁止提議**；量測 AGV-TTT 之後，同一個 WPI 殘差拿來偵測失敗的能力是否下降。

2. **Focus 區域的選擇**
   - Focused loss 只取 attention 最高的 32 個 token，也就是**任務相關區域**。這讓適應集中在互動最重要的地方，但同時也是失敗最可能發生的地方。
   - 研究方向：比較「focus 高 attention」、「focus 低 attention（背景）」、「全域」三種 loss，分別量測成功率與監控能力。

3. **事件偵測的量化與替代方案**
   - Attention 事件只有單一 rollout 示意。需要量化它與真實互動轉折的對齊程度（precision / recall），並與其他觸發器比較：SALT 的特徵變化閘門、預測誤差本身、動作變異數（T³VF）。
   - Attention 事件只在接觸、抓取時觸發，對**全域、緩慢的偏移**（光照漸變、相機微移）可能永遠不觸發 → 這類偏移需要另一種觸發器。

4. **驗證的統計強度**
   - `H_v = 4` 的多數決很小，候選與舊 prompt 的差異又很小（lr 1e-7 一步），驗證可能主要在比較雜訊。可以研究序貫檢定（sequential testing）或 conformal 式的接受準則，並報告驗證的誤接受 / 誤拒絕率。

5. **為什麼 WPI 在 Google Robot 上較差？**
   - 可能原因：k = 8 的預測距離不適合 Google Robot 的控制頻率；V-JEPA 2 表徵對某些任務（Put in Drawer VM 只有 19.0）不夠好；或 Google 的視覺偏移較小，未來預測的優勢不明顯。值得做 horizon、目標 encoder 的消融。

6. **擴展到其他適應參數**
   - 只更新 prompt bank 很安全，但能力有限。可以比較 LoRA、adapter、SALT 式的奇異值縮放，看 shadow + 驗證機制能否讓更大的更新空間也保持可靠。

### 7.3 筆記者推論：評估層面

7. **真實機器人與刻意注入的分佈偏移**：在光照、背景、相機、干擾物等可控偏移下評估，並分開報告「偏移下的增益」與「無偏移時是否退步」。
8. **Episode 內 vs. 跨 episode**：明確區分適應是否跨 episode 累積，並測試長時間部署下 prompt 是否漂移。
9. **增益的統計顯著性**：+0.5～+1.6 的差距需要信賴區間或配對檢定才能判斷是否真實。

---

## 個人筆記（與 Adapt-or-Alarm 的關聯）

- **「用 foresight 殘差做 TTT」不新**：VANE 用預測 vs. 實際的未來 V-JEPA 2 token 誤差當 TTT loss，**token 級**、k = 8，與我們的殘差定義幾乎一樣。T³VF、Juno 也都做了。這一點在 research_assessment 已列為要放棄的主張。
- **最直接的對照組**：VANE 的 focused loss **只取 attention 最高的 32 個 token**，也就是只在任務相關區域更新；我們的設計剛好相反（在任務相關區域**不**更新，以保留失敗訊號）。兩者並列，最能說明「動力學準確度 vs. 可監控性」的取捨（見 7.2 第 1、2 點）。
- **VANE 完全沒有失敗偵測**。它的 shadow 驗證只確認「預測誤差變小」，所以**不會擋下吸收失敗的更新，反而可能鼓勵它**——這正是假設 H1 想量測的現象。
- **可以直接借用的工程設計**：shadow update、`H_v` 個未來配對驗證、paired randomness、atomic commit / rollback（含 optimizer state）。我們的 Frozen-Monitor baseline 與「`P_old` 仍在線上」的概念相近：可以把 `P_old` 的殘差當作凍結監控訊號。
- **增益要說清楚**：引用時寫「相對 No TTT +0.5～+1.6」，不要只寫「+3.2」；這和 T³VF 自稱 incremental 的情況一樣，支持「現有 foresight-TTT 增益有限」的論述。
- **觸發器的互補性**：VANE 的 attention 事件在接觸 / 抓取時觸發，SALT 的特徵變化閘門在全域視覺變化時觸發（乾淨回合誤觸發 26.5%）。我們的路由可以考慮兩者：全域、持續的變化 → 適應候選；局部、與互動同時發生的變化 → 警報候選。
