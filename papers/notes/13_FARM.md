# FARM：從凍結機器人世界模型的內部預測狀態讀出失敗訊號

> **原標題**：FARM: Reading Failure Signals from the Internal Predictive States of a Frozen Robotic World Model
> **作者**：Haoran Pei, Mingrui Luo, Senbao Wang, Haoran Lv, Jie Guo, Sheng Zhong, Ruixi Ci
> **單位**：中國科學院自動化研究所；哈爾濱工業大學
> **來源**：arXiv:2609.11445v1 [cs.RO]（2026/09/10）
> **程式碼**：github.com/HaoranPei-casia/FARM

---

## 一句話總結

**FARM**（Failure-Aware Readout from World Models）問的是：**凍結的預訓練機器人世界模型，內部的預測狀態是否已經包含可以直接解碼的失敗資訊？** 它從 **VLA-JEPA** predictor 第 12 個 block（normalization 之前）取出 768×1024 的 **WM state**，只訓練一個 **33,985 參數**的讀出器（共享投影 → attention pooling → 32 維 → sigmoid），再以 `q_t = max_{τ≤t} s_τ` 做 causal 軌跡風險。7 個 source 任務的 5-fold OOF 達 **85.68 / 88.59** pooled AUROC/AUPRC，在 10 任務 benchmark 的 Seen 設定勝過 15 個 baseline，偵測器本身只多 **0.2256 ms**。

---

## 摘要（翻譯）

可靠的機器人部署需要線上失敗監控，但既有監控器主要從代理訊號推導風險，或訓練專用的監控元件。我們問：**凍結的預訓練機器人世界模型的內部預測狀態，是否已經包含可直接解碼的失敗資訊？** FARM 只在凍結的 VLA-JEPA 預測狀態上訓練一個 33,985 參數的監督式讀出器，產生逐步失敗分數與 causal 軌跡風險。在七個 source 任務上做 5-fold out-of-fold 評估，pooled AUROC/AUPRC 達 85.68/88.59；在 10 任務 benchmark 上，FARM 在 15 個對照 baseline 中取得最好的 Seen 表現。在 PIPER X、SO-101、Franka 三個平台、四個真實機器人族群上，用「固定讀出器遷移」與「只調讀出器的適應」測試部署偏移，全程不更新預測主幹。FARM 也能從部分 causal 歷史辨別失敗，而且在凍結狀態已經算好的前提下，平均只增加 0.2256 ms CUDA 延遲。結果支持：凍結的預測式世界模型狀態可以作為 causal、可遷移、低成本的執行監控可重用特徵。

![Fig.1 FARM 架構](figs/FARM/fig1.png)

*圖 1：FARM 讀取 WM state H^WM_t ∈ R^{768×1024}。共享 token 投影、attention pooling 與輕量 MLP 產生 z^F_t ∈ R^32 與逐步失敗分數 s_t；q_t = max_{τ≤t} s_τ 只彙總已觀測的分數，得到 causal 軌跡風險。*

---

## 1. 研究動機

- 長期自主運作需要一個「何時繼續、介入、恢復或重置」的執行訊號；人在迴路（HG-DAgger、ThriftyDAgger、EnsembleDAgger、Sirius）需要持續監督，規模一大就不可行。
- 自動監控常用的**不確定性、新穎度、OOD、動作不一致、進度估計**都**不等於任務失敗**：策略可以很自信、時間上很一致卻毫無進展；視覺新穎也不代表失敗。
- **SAFE** 已證明 VLA 的高層策略特徵含有跨任務的成敗結構。FARM 的互補問題：**世界模型**的預測狀態整合了觀測歷史、動作效果、任務脈絡與狀態演化，是否也有？
- 與既有世界模型監控的差異：既有方法多半**訓練一個監控專用的動力學元件**，或從預測誤差、不確定性、非一致性推導風險；FARM 研究的是「**表徵重用**」——完全不改 backbone，只看凍結狀態能讀出什麼。

---

## 2. 相關研究

- **執行監控與失敗訊號**：Multi-Modal Anomaly Detection、FAIL-Detect、**FIPER**、**Sentinel/STAC**、SuccessVQA、**SAFE**（最接近的前例，但讀的是策略特徵）。
- **Probing / 凍結特徵遷移**：linear probe、R3M、MVP。
- **預測式世界模型**：World Models、PlaNet、DreamerV3、TD-MPC、DINO-WM、LaDi-WM、V-JEPA 2-AC、**VLA-JEPA**（V-JEPA2 world-state encoder + 時間 causal 的潛動作條件 predictor）。
- **世界模型監控**：Model-Based Runtime Monitoring、Foundational World Models、**Foresight**、FoMo-FD、**ContactGuard**。

---

## 3. 方法

### 3.1 問題設定

- 軌跡集 D = {τ_i}，任務 k_i，結果 y_i ∈ {0 成功, 1 失敗}。
- `H^WM_{i,t} = sg[F_φ(x_{i,≤t})]`（凍結、stop-gradient），`s_{i,t} = G_θ(H^WM_{i,t}) ∈ [0,1]`；**θ 是唯一可訓練參數**。

### 3.2 凍結 WM state 擷取

- V-JEPA2 encoder 把觀測歷史變成 world-state tokens，連同任務條件的 latent-action tokens 送進 VLA-JEPA predictor；兩者都凍結。
- 取 **第 12（最後）個 predictor block、normalization 與輸出投影之前**的輸出，移除 action tokens → `H^WM ∈ R^{768×1024}`（768 個 world-state token × 1024 hidden）。

### 3.3 輕量讀出器

$$u_j = \mathrm{GELU}(\mathrm{LN}(W_p h_j + b_p)),\quad \alpha_j = \mathrm{softmax}_j(a^\top u_j),\quad r = \sum_j \alpha_j u_j$$
$$z^F = \mathrm{GELU}(W_f r + b_f),\quad s = \sigma(w_o^\top z^F + b_o)$$

- `W_p ∈ R^{32×1024}` 跨 token 共享（參數量不隨 token 數成長），attention pooling 讓讀出器依執行狀態強調不同 token；attention 只在單一 replan step 內，**不跨時間**。
- 參數：投影 32,800 + LN 64 + attention 32 + hidden 1,056 + head 33 = **33,985**。
- 32 維瓶頸是刻意的：逼讀出器「選擇與組合」既有資訊，而不是從失敗監督重建一個新的預測模型。

### 3.4 監督訓練

- 每個時間步繼承軌跡標籤，**任務平衡**的階層抽樣：先均勻抽任務、再抽軌跡、再抽時間步 → 避免長 rollout 因為步數多而主導。
- AdamW（lr 1e-3、wd 1e-4）、軌跡 batch 4、≤ 80 epochs、patience 10。

### 3.5 Causal 監控

- `q_{i,t} = max(q_{i,t−1}, s_{i,t})`：只需儲存一個純量，保留短暫但強烈的失敗證據。
- 下游如何回應（繼續 / 介入 / 恢復 / 重置）不在本文範圍。

### 3.6 兩種目標領域模式

- **Fixed-readout zero-shot**：source 訓練好的 θ*_S 直接套用，目標資料不參與訓練或模型選擇。
- **Readout-only adaptation**：從 θ*_S 初始化，用有標籤的目標軌跡只更新 33,985 個參數；backbone 與 WM state 介面不變。

---

## 4. 實驗設定

| ID | 任務 | 分組 | 共同時程 T_k |
|---|---|---|---|
| S1 | 把碗放進上層抽屜 | Seen | 83 |
| S2 | 把馬克杯放進微波爐並關上 | Seen | 122 |
| S3 | 兩個杯子放左右盤 | Seen | 105 |
| S4 | 開爐並放上摩卡壺 | Seen | 120 |
| S5 | 黑碗放下層抽屜並關上 | Seen | 105 |
| S6 | 兩樣食物放進籃子 | Seen | 128 |
| S7 | 杯子放盤上、布丁放右邊 | Seen | 112 |
| U1 | 兩個摩卡壺放爐上 | Unseen | 183 |
| U2 | 新的食物組合放進籃子 | Unseen | 125 |
| U3 | 書放進 caddy 後格 | Unseen | 78 |

- 模擬：**500 條 LIBERO 軌跡**（246 成功 / 254 失敗），9 個 LIBERO-10 任務 + 1 個 LIBERO-Goal（替換一個策略幾乎不會失敗的任務），每任務 50 條。
- **為避免「軌跡長度 / 終止時間」成為捷徑**，每個任務只用所有軌跡共有的前 T_k 步。
- 固定切分：每個 source 任務 30 TRAIN + 20 SEEN_EVAL；U1–U3 完全不參與訓練（150 條 strict-Unseen）。表徵分析用 350 條 source 軌跡做軌跡分組的 5-fold OOF。
- **15 個 baseline**：SAFE-MLP / SAFE-LSTM（策略側 1024 維向量）、Mahalanobis、Euclidean/Cosine k-NN、PCA-KMeans、RND、LogpZO、Action Total / Translation / Rotation / Gripper Variance、Cluster Entropy、STAC、STAC-Single。
- **真實機器人**：PIPER X / π\*0.6（497 條外部策略軌跡）、PIPER X / VLA-JEPA（100 條）、SO-101 / 自家 RL 策略（70 條）、Franka / π0-FAST-DROID（SAFE 公開的 13 任務 778 條）。

---

## 5. 結果

### 5.1 凍結 WM state 確實含有失敗資訊（Q1）

| 變體 | Macro AUROC/AUPRC | Pooled AUROC/AUPRC |
|---|---|---|
| 最佳單一統計量（平均時間差分） | 75.15 / 78.63 | 72.49 / 76.33 |
| 7 個統計量的線性模型 | 78.47 / 81.91 | 77.19 / 78.81 |
| Predictor 輸入 | 82.35 / 85.71 | 83.10 / 85.89 |
| Predictor Block 6 | 81.85 / 85.29 | 82.41 / 85.58 |
| **最終 WM state** | **85.30 / 88.38** | **85.68 / 88.59** |

- 七個任務都有一致的 held-out 辨別力（S1 最高 96.16、S5 最低 77.13 AUROC）。
- 贏過粗略統計量控制組 → 優勢**不只來自隱藏狀態的整體統計**；predictor 越後面的層越好。

![Fig.2 訓練任務數的擴展](figs/FARM/fig2.png)

*圖 2：在 446 條軌跡的 FARM-Expanded 上，source 訓練任務從 1 → 3 → 5 → 7 個，Macro AUROC/AUPRC 從 62.55/56.78 升到 85.43/85.67，Pooled 從 61.71/52.42 升到 89.73/88.06；讀出器大小不變。*

### 5.2 多任務失敗偵測（Q2，Table III，AUROC/AUPRC）

| 方法 | Seen Macro | Strict-Unseen Macro | Adapt-35 Macro |
|---|---|---|---|
| **FARM** | **83.62 / 85.55** | 64.88 / 69.04 | **74.23 / 75.40** |
| SAFE-MLP | 78.20 / 80.67 | 57.12 / 64.24 | 69.15 / 74.71 |
| SAFE-LSTM | 72.39 / 78.68 | 54.35 / 62.28 | 47.38 / 57.25 |
| Mahalanobis | 74.69 / 82.05 | 59.51 / 68.28 | – |
| RND | 66.61 / 72.67 | 55.26 / 63.34 | – |
| LogpZO | 64.78 / 66.95 | 50.20 / 60.09 | – |
| Cluster Entropy | 50.10 / 59.49 | 66.46 / 72.32 | – |
| STAC | 50.06 / 56.46 | 57.63 / 65.26 | – |
| **STAC-Single** | 61.23 / 70.13 | **67.12 / 73.35** | – |

- **Seen 四項指標全勝**，比 SAFE-MLP 高 5.42 / 4.88 Macro 點。
- **Strict-Unseen 輸給 STAC-Single**：任務無關的動作一致性分數，在評估任務完全沒被監督過時遷移得更好。
- Adapt-35（每任務 35 條目標軌跡）後，FARM 超過 SAFE 與 zero-shot STAC-Single → 殘餘的任務語意偏移可由輕量讀出器吸收。
- 動作不確定性類（各種 Variance、Cluster Entropy、STAC）在 Seen 幾乎是隨機水準（48–61）。

### 5.3 真實機器人遷移（Q3，Table IV，AUROC/AUPRC）

| 機器人 / 策略 | Expanded ZS | Core ZS | Adapt |
|---|---|---|---|
| PIPER X / π\*0.6（497） | 84.70 / 79.13 | 41.35 / 35.43 | **98.48 / 98.41** |
| PIPER X / VLA-JEPA（100） | 90.91 / 93.20 | 72.73 / 90.11 | **95.73 / 97.80** |
| SO-101 / Eval-RL（70） | 69.85 / 68.46 | 57.80 / 42.76 | **82.88 / 73.06** |
| Franka / π0-FAST-DROID（778） | 55.89 / 55.82 | 51.58 / 54.66 | **75.78 / 74.31** |

![Fig.3 真實機器人](figs/FARM/fig3.png)

*圖 3：PIPER X / π\*0.6 插頭插入、PIPER X / VLA-JEPA 鴨子操作、SO-101 / Eval-RL 抓藍色方塊；FARM-Core 的逐步分數前段低、接近失敗時急升。*

- **Zero-shot 遷移不均勻**：Core 在 π\*0.6 上甚至低於隨機（41.35），換成 Expanded 的 source 訓練族群就到 84.70 → 遷移**取決於 source 讀出器怎麼訓練**，不只取決於表徵。
- 只調讀出器在每個平台都能大幅提升，Franka 最難（75.78）。

### 5.4 Causal 監控與效率（Q4）

![Fig.4 模擬失敗分數軌跡](figs/FARM/fig4.png)

*圖 4：S6（拿錯物體）、S5（長時間卡住、抽屜沒關）、S7（杯子放錯位置）三種失敗模式；分數上升與可見的異常狀態時間對齊。*

![Fig.5 部分歷史辨別力](figs/FARM/fig5.png)

*圖 5：只看前 25% 時程，Pooled AUROC/AUPRC 已達 75.07/80.75；看到 75% 時為 81.63/85.53，只比完整歷史低 1.78/1.27。*

- 偵測器延遲：RTX 5090 上平均 **0.2256 ms**（P99 0.2393 ms），4,432.8 steps/s；**不含**世界模型推論與 WM state 擷取。

---

## 6. 結論與限制

**結論**：失敗資訊不一定要靠專用監控模型引入；凍結 VLA-JEPA 的 WM state 已經提供穩定的多任務成敗辨別力，一個 33,985 參數的讀出器就能取出，並支援跨策略 / 跨平台部署、只調讀出器的適應、部分歷史的 causal 監控。

**限制（作者自述）**：
1. Zero-shot 遷移不均勻，取決於 source 讀出器的建構方式；strict-Unseen 比 Seen 難很多。
2. 需要**存取世界模型內部狀態**，且需要**有標籤的成敗結果**來訓練或適應讀出器。
3. 未來工作：失敗資訊在 predictor 各層的分佈、如何把 FARM 分數接到介入或恢復策略。

---

## 個人筆記

- **和 Foresight 是同一條「學習式讀出」路線**，差別在讀哪裡：Foresight 用外掛的 V-JEPA 2-AC 預測潛表徵並 pooling，FARM 讀 VLA-JEPA **內部**未 pooling 的 token 再做 attention pooling。兩者都**需要成敗標籤**。
- **最有用的負面結果**：strict-Unseen 下 FARM（64.88）輸給免訓練的 STAC-Single（67.12），而且 zero-shot 到 π\*0.6 可以掉到 41 → 監督式讀出器對新任務 / 新策略很脆弱。這支持我們用**免訓練的殘差訊號 + conformal** 的路線，而不是再訓練一個分類器。
- **評估設計值得借用**：
  - 每個任務截到「所有軌跡共有的前 T_k 步」，防止「失敗回合比較長」被當捷徑（FIPER 也提過累積分數會因此偏晚）。
  - 低階統計量控制組（平均、RMS、時間差分…）+ 不同層的對照 → 用來證明訊號「不只是 norm 變大」。我們的 patch 殘差也應該做同樣的控制組。
- 世界模型監控的成本問題它迴避了（只報讀出器 0.23 ms）。若策略本身就是 VLA-JEPA，WM state 是免費的；這和 LiLa-WAM「foresight decoder 本來就在模型裡」的論點一樣。
- 動作類訊號在 Seen 上幾乎隨機，和 ActProbe / FIPER 的結論不完全一致——可能因為 VLA-JEPA 的 DiT-B head 與 LIBERO 設定，值得在報告裡提一下「動作訊號的效果依策略而異」。
