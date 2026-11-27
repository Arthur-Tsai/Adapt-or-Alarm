# FIPER：生成式機器人策略的執行時失敗預測

> **原標題**：Failure Prediction at Runtime for Generative Robot Policies
> **作者**：Ralf Römer\*, Adrian Kobras\*, Luca Worbis, Angela P. Schoellig（\*同等貢獻）
> **單位**：慕尼黑工業大學（TUM）Learning Systems and Robotics Lab、MIRMI、Robotics Institute Germany、Munich Center for Machine Learning
> **來源**：**NeurIPS 2025**；arXiv:2510.09459v2 [cs.RO]
> **網站**：tum-lsy.github.io/fiper_website

---

## 一句話總結

**FIPER** 不需要任何失敗資料，只用少量成功 rollout 校準，就能在執行時預測生成式模仿學習策略的失敗：同時監看 **(i) 觀測是否連續 OOD**（在策略的觀測嵌入空間做 Random Network Distillation，RND-OE）與 **(ii) 生成動作的不確定性是否持續偏高**（新提出的 action-chunk entropy，ACE），兩者都以 conformal prediction 校準閾值，並在滑動視窗內累加；**兩個都超標（AND）才報警**。

---

## 摘要（翻譯）

以擴散、flow matching 等生成式模型做的模仿學習（IL），讓機器人能完成複雜的長時程任務。然而，來自未見環境的分佈偏移或累積的動作誤差，仍可能導致不可預測、不安全的行為與任務失敗。因此，**執行時的早期失敗預測**對於在以人為中心與安全關鍵的環境中部署機器人至關重要。

本文提出 **FIPER**，一個通用的生成式 IL 策略執行時失敗預測框架，**不需要失敗資料**。FIPER 找出兩個即將失敗的關鍵指標：(i) 在策略嵌入空間中透過 random network distillation 偵測到的 **分佈外（OOD）觀測**；(ii) 以新穎的 **action-chunk entropy** 分數衡量的 **生成動作高不確定性**。兩個失敗預測分數都用一小組成功 rollout 透過 **conformal prediction** 校準。當兩個指標在短時間視窗內彙總後 **都超過閾值** 時才觸發失敗警報。

作者在五個涵蓋多種失敗模式的模擬與真實環境中評估 FIPER。結果顯示 FIPER 能更好地區分 **真正的失敗** 與 **良性的 OOD 情境**，且比現有方法預測得更準、更早。

![Fig.1 FIPER 總覽](figs/FIPER/fig1.png)

*圖 1：FIPER 不使用任何失敗資料即可在執行時預測生成式策略的失敗。它偵測兩個訊號：(i) 透過策略觀測嵌入空間中的 RND 偵測連續 OOD 觀測（RND-OE）；(ii) 透過 action-chunk entropy（ACE）偵測生成動作的持續高不確定性。兩個分數都以少量成功回合校準、在滑動視窗中彙總；兩個子模組都發出警告時，FIPER 才判定失敗。*

---

## 1. 研究動機

- 生成式 IL 策略即使用大規模資料訓練仍不完美：非預期的視覺/狀態偏移與動作預測誤差累積，會導致失敗。
- 失敗預測 **不能當成一般分類問題**：
  1. 通常無法刻意產生失敗範例（會危及機器人與環境）；
  2. 封閉迴路中可能的失敗模式太多，標註資料不可行。
- 現有方法的缺點：
  - **純 OOD 偵測器**：對任何新情境都報警，即使策略其實能泛化應付。
  - **VLM 監控**：只能在錯誤「已經發生後」報警，沒有預見性。
  - **只看觀測的方法**（FAIL-Detect 的 logpZO）：未來行為是由策略動作決定的，只看輸入會漏掉動作分佈中的早期警訊。
- **核心洞見**：真正的失敗同時伴隨 **(i) 觀測持續偏離成功 rollout 的樣式** 與 **(ii) 策略產生的隨機動作長時間高度不確定**。

---

## 2. 相關研究

- **生成式 IL 策略**：Diffusion Policy、flow matching 策略、跨具身大規模訓練的 VLA；但都繼承 IL 的根本性質——超出訓練分佈就不可預測。
- **不確定性量化與 OOD 偵測**：需要 OOD 資料的方法、ensembles、MC dropout、RND（原為 RL 探索設計，被證明優於 ensembles 與 MC dropout）、autoencoder 重建誤差等。
- **IL 策略失敗偵測**：
  - **STAC / Sentinel**（Agia et al.）：累積的時間一致性分數（相鄰兩個動作分佈重疊部分的差異）+ VLM 偵測進度失敗；
  - Liu et al.：在視覺世界模型嵌入上訓練失敗偵測器（需失敗範例）；
  - **ReDiffuser**：RND 估計決策可靠度，但只適用於狀態型策略；
  - **FAIL-Detect（logpZO）**：用 flow matching 擬合觀測嵌入分佈並量化似然。
  - 這些方法都只看輸入 **或** 輸出；**FIPER 同時看兩者**，以區分真失敗與策略能應付的良性 OOD。

---

## 3. 問題設定

- 以 MDP 建模，有限時程 T；生成式 IL 策略 `π(A|O)` 在每個策略時間步 t = 0, h, 2h, … 根據觀測歷史 `O_t` 產生長度 H 的 action chunk `A_t ~ π(·|O_t)`，執行前 h 個後重新規劃（涵蓋 Diffusion Policy、ACT、VLA）。
- 目標：設計失敗預測器 `F(τ_{:t}) ∈ {0, 1}`，輸入到目前為止的軌跡 `τ_{:t} = (O_0, A_0, …, O_t, A_t)`，盡可能準確且提早判定此 rollout 最終會失敗。

---

## 4. 方法

### 4.1 用 RND 偵測 OOD 觀測（RND-OE）

![Fig.2 RND-OE](figs/FIPER/fig2.png)

*圖 2：RND-OE 在策略的觀測嵌入空間中，以 random network distillation 辨識容易導致失敗的 OOD 情境。*

- RND：凍結的隨機初始化 **target 網路 g(·)** 與可訓練的 **predictor 網路 f_θ(·)**；predictor 在 ID 成功資料上學著模仿 target：

$$\mathcal L(\theta) = \mathbb E_{(O_t,A_t)\sim\mathcal D_{ID}}\big[s_{RND}(O_t)\big],\qquad s_{RND}(O_t) = \|f_\theta(O_t) - g(O_t)\|_2$$

  見過的觀測兩者輸出接近，新穎資料則發散。
- **重用並凍結策略本身的觀測 encoder h(·)**：(1) 在策略的嵌入空間偵測異常，比原始觀測更能反映失敗；(2) 有預訓練特徵，少量資料就能訓練 RND。predictor 設計得比 target 略大。
- 策略通常能應付短暫輕微的 OOD，但 **連續多個 OOD 觀測** 容易引發不可恢復的累積誤差 → 在大小 `w_O` 的 **滑動視窗** 內累加：

$$\eta_O(\tau_{:t}) = \sum_{k=0}^{\min(w_O-1,\,t/h)} s_{RND}(O_{t-kh}),\qquad F_O(\tau_{:t}) = \mathbb 1\big(\eta_O(\tau_{:t}) > \gamma_{O,t}\big)$$

### 4.2 用 Action-Chunk Entropy 偵測動作高不確定性（ACE）

![Fig.3 熵 vs. 變異](figs/FIPER/fig3.png)

*圖 3：(a)–(c) 在多峰示範的模仿學習中，動作的不確定性反映在 **熵** 而非 **變異**。(d) ACE 能處理依觀測而定的動作多峰性；STAC 則常把策略「選擇行為模式」的時間點誤判為高不確定。*

- IL 資料常有 **動作多峰性**（先拿 A/B/C、從側邊或上方抓、從左或右繞過障礙），成功回合中同一觀測也可能產生 L2 距離很遠的動作 → **變異不代表不確定**。
- 但多峰性通常是 **離散的**：每個生成的動作應清楚對應某一個模式 → 用 **熵** 衡量模式的「銳利度」。
- 擴散/flow 策略的似然未知，且 chunk 維度隨 H 指數成長 → 每個策略時間步取樣 **B 個 action chunk**，對每個預測時間步分別估計熵後加總：

$$s_{ACE}(A_t) = \sum_{i=0}^{H-1}\hat{\mathcal E}\big(a^{(1)}_{t+i|t},\ \dots,\ a^{(B)}_{t+i|t}\big)$$

  `Ê(·)` 採 **逐維度分箱（binning）** 估計熵，比其他方法更省算、穩健、好調。
- 同樣做滑動視窗累加 `η_A`，並定義 `F_A = 1(η_A > γ_{A,t})`。

### 4.3 觀測 AND 動作：FIPER

- 不是所有 OOD 都會導致失敗；成功回合中也可能有暫時的（aleatoric）高動作不確定性 → **兩者都超標才判失敗**：

$$F(\tau_{:t}) = F_O(\tau_{:t}) \wedge F_A(\tau_{:t})$$

- **閾值校準**：用 M 個 i.i.d. 成功 rollout 做 **functional data 的 conformal prediction**。分數在回合中變化大（t=0 時通常最小），所以閾值設計為 **時變**：把校準集拆兩半，分別算時變平均 `μ_{O,t}` 與帶寬 `b_{O,t}(δ)`，閾值 `γ_{O,t} = μ_{O,t} + b_{O,t}`（單邊 CP band）。
- **命題 1**：給定 δ ∈ (0,1)，新的成功 ID rollout 在任何時間步被誤判為失敗的機率 ≤ δ。（保證的是「把成功認成成功」，因為沒有假設可取得失敗資料。）
- 另外兩種閾值：**CP constant**（各回合最大分數的 1−δ 分位數，命題同樣成立）與 **time-varying**（每個時間步分數的 1−δ 分位數，命題不成立）。
- 實務上 RND 訓練集與校準集用同一批成功 rollout 也運作良好。

---

## 5. 實驗設定

![Fig.7 模擬任務](figs/FIPER/fig7.png)

*圖 7（附錄）：模擬任務的成功與失敗警報範例。*

![Fig.8 真實任務](figs/FIPER/fig8.png)

*圖 8（附錄）：真實任務 Pretzel 與 PushChair 的成功與失敗警報範例。*

| 環境 | 說明 | OOD 設定 |
|---|---|---|
| **Sorting** | Franka 把兩個方塊推到對應顏色的盒子 | 改變方塊尺寸與目標盒位置 |
| **Stacking** | Franka 疊三個方塊（6 種排列，多峰） | 改變方塊大小與目標位置 |
| **PushT** | 把 T 形物體推到目標姿態 | Sentinel 資料，T 的形狀/尺寸變化 |
| **Pretzel**（真實） | Franka 把繩子摺成 pretzel 形 | 改變繩子初始形狀並繞軸旋轉 |
| **PushChair**（真實） | 移動操作機器人推椅子 | Sentinel 資料，椅子初始姿態變化 |

- 策略：PushT/Pretzel/PushChair 用擴散 + temporal U-Net；Sorting/Stacking 用 flow matching + ACT transformer；影像 encoder ResNet-18。ACE 在末端執行器的笛卡兒位置空間計算。RND-OE：predictor 6 層、target 4 層 MLP。
- **基線**：PCA-kmeans、logpZO（FAIL-Detect）、STAC、RND-A（改編自 ReDiffuser）。
- **指標**：
  - 平衡準確度 `Acc = ½(TPR + TNR)`；
  - 正規化偵測時間 `DT`（只對正確標成失敗的回合計算；TPR 或 TNR < 0.4 時 DT 加括號）；
  - **新指標 Timestep-wise Accuracy（TWA）**：真陽性不給 1 而給 `1 − DT`，獎勵越早的正確預測。
- **協定**：模擬用 M = 50、真實用 M = 10 個成功回合；結果在 1−δ ∈ {0.90, …, 0.99} 間平均；視窗大小與閾值型態當作各方法的超參數，取全環境最高 TWA 者。

---

## 6. 結果與討論

### 6.1 提出的分數能區分「失敗」與「OOD」

![Fig.4 分數分佈](figs/FIPER/fig4.png)

*圖 4：把 rollout 依「成功/失敗」與「ID/OOD」分成四組。穩健的失敗預測需要區分 **Success OOD** 與 **Fail ID**。RND-OE 與 ACE 在兩者間有明顯差距。*

- 預期順序：Success ID ≤ Success OOD < Fail ID ≤ Fail OOD。
- RND-OE 的 Success OOD 與 Fail ID 平均差距大於 PCA-kmeans、logpZO；ACE 也大於 RND-A、STAC。
- 但動作型分數的 Fail−Success 差距普遍較小 → 從策略 **輸出** 偵測失敗比從 **輸入** 難。

### 6.2 FIPER 預測得更準、更早（五環境平均）

| 方法 | TWA ↑ | Acc ↑ | DT ↓ |
|---|---|---|---|
| PCA-kmeans | 0.57 | 0.61 | (0.09) |
| logpZO | 0.60 | 0.69 | 0.35 |
| RND-A | 0.56 | 0.62 | 0.34 |
| STAC | 0.57 | 0.68 | 0.42 |
| RND-OE（本文） | 0.59 | 0.67 | **0.18** |
| ACE（本文） | 0.63 | 0.74 | 0.25 |
| **FIPER（本文）** | **0.65** | **0.78** | 0.30 |

- FIPER 取得最高 TWA 0.65 與準確度 0.78，DT 0.30 也低於基線；整體 **TPR 0.92**。
- 真實任務亮點：PushChair FIPER TWA 0.83 / Acc 0.96；Pretzel Acc 0.85。
- 單獨使用 RND-OE 或 ACE 可以更快，但 TWA 與準確度較低。
- ACE 在高度多峰的 Sorting、Stacking、Pretzel 上遠勝 STAC。
- PCA-kmeans 幾乎無法區分 OOD 與失敗（TNR 僅 0.24）。

### 6.3 滑動視窗彙總很關鍵

![Fig.5 vs 累積分數](figs/FIPER/fig5.png)

*圖 5：滑動視窗 vs. 累積所有過去時間步（STAC 的做法）。累積法偵測非常晚，主要是因為失敗回合本來就比較長。*

![Fig.6 vs 單步分數](figs/FIPER/fig6.png)

*圖 6：滑動視窗 vs. 只看當下時間步（logpZO 的做法）。滑動視窗對孤立的 OOD 時間步更穩健，大幅減少誤報（TNR 更高），DT 只略增。*

### 6.4 失敗同時展現在觀測與動作（消融）

| 邏輯 | 閾值 | TWA ↑ | Acc ↑ | DT ↓ | TPR ↑ | TNR ↑ |
|---|---|---|---|---|---|---|
| AND | CP band | 0.62 | 0.78 | 0.47 | 0.72 | 0.84 |
| AND | CP constant | 0.61 | 0.73 | 0.45 | 0.59 | 0.87 |
| AND | time-varying | **0.65** | **0.78** | 0.30 | 0.91 | 0.65 |
| OR | CP band | 0.54 | 0.58 | (0.08) | 0.98 | 0.18 |
| OR | CP constant | 0.59 | 0.68 | 0.20 | 0.93 | 0.43 |
| OR | time-varying | 0.51 | 0.53 | (0.02) | 1.00 | 0.05 |

- **AND** 的 TWA 與準確度較高，主要來自更高的 TNR；即使保守仍能預測 **91% 的失敗** → 支持「失敗 = OOD 觀測 + 高熵動作同時發生」。
- **OR** 適合追求極低 DT 與高 TPR 的情境（失敗會直接危及人或昂貴物品），建議搭配較保守的 CP constant 閾值。
- CP band / CP constant 依命題 1 有很高 TNR；time-varying 讓 FIPER 拿到最高 TWA。

---

## 7. 結論與限制

**結論**：生成式擴散/flow 策略的真實失敗，伴隨連續 OOD 觀測與高不確定的條件動作分佈。FIPER 在多樣環境中能區分 OOD 與失敗，並比現有方法更準、更早預測失敗；不假設特定失敗模式、不需要失敗資料。

**限制**：
1. 仍需收集少量成功 rollout 並訓練一個獨立於策略的 RND-OE 模型。
2. 動作空間非常高維時（如人形機器人）執行時運算可能變大（ACE 需取樣 B 個 chunk）。
3. 只考慮單任務、視覺型 IL 策略；推廣到大型 VLA、其他輸入模態或生成式策略的 RL 是未來方向。

---

## 個人筆記

- **與 ActProbe 對照**（見 05 筆記）：
  | | FIPER | ActProbe |
  |---|---|---|
  | 需要失敗資料？ | **不需要**（只用成功回合校準） | 需要（BCE 監督） |
  | 用觀測？ | 是（RND-OE） | 否 |
  | 需重抽樣？ | 是（每步 B 個 chunk 算 ACE） | 否（只用相鄰 chunk 重疊） |
  | 白箱？ | 需策略的觀測 encoder | 完全黑箱 |
  | 理論保證 | conformal 誤報上界 | conformal 單一閾值 |
- 兩篇都把「action chunk 的一致性/不確定性」當成關鍵失敗訊號，可視為同一條研究線的不同取捨。
- TWA 是個好用的指標，若做失敗偵測相關專題可直接採用。
