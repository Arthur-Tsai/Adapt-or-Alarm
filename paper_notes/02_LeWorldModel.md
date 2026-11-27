# LeWorldModel：從像素穩定端到端訓練的聯合嵌入預測架構

> **原標題**：LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels
> **作者**：Lucas Maes\*, Quentin Le Lidec\*, Damien Scieur, Yann LeCun, Randall Balestriero（\*同等貢獻）
> **單位**：Mila & Université de Montréal、New York University、Samsung SAIL、Brown University
> **來源**：arXiv:2603.19312v3 [cs.LG]，2026/06/03（Preprint）

---

## 一句話總結

**LeWM** 是第一個能 **只用兩個 loss 項、從原始像素端到端穩定訓練** 的 JEPA 世界模型：`下一步嵌入預測 MSE + SIGReg（讓嵌入服從各向同性高斯）`。不需要 stop-gradient、EMA、預訓練 encoder 或輔助監督；15M 參數、單 GPU 幾小時可訓練，規劃速度比 DINO-WM 快 **48 倍**。

---

## 摘要（翻譯）

聯合嵌入預測架構（Joint Embedding Predictive Architectures, **JEPA**）為在精簡潛空間中學習世界模型提供了誘人的框架，但現有方法仍很脆弱：要靠複雜的多項損失、指數移動平均（EMA）、預訓練 encoder 或輔助監督來避免 **表徵崩塌（representation collapse）**。

本文提出 **LeWorldModel（LeWM）**，是第一個能從原始像素 **穩定端到端訓練** 的 JEPA，只用兩個損失項：**下一步嵌入預測損失**，以及 **強制潛嵌入服從高斯分佈的正則項**。相較唯一現有的端到端替代方案，可調的損失超參數從 **6 個降到 1 個**。

LeWM 只有 **15M 參數**、可在單張 GPU 上幾小時訓練完，規劃速度比基於基礎模型的世界模型快 **最多 48 倍**，同時在多種 2D 與 3D 控制任務上保持競爭力。除了控制之外，作者透過物理量探測（probing）顯示 LeWM 的潛空間編碼了有意義的物理結構；「驚訝度（surprise）」評估也證實模型能可靠偵測物理上不合理的事件。

![Fig.1 LeWM 訓練流程](figs/LeWM/fig1.png)

*圖 1：LeWorldModel 訓練流程。給定影格觀測 `o_{1:T}` 與動作 `a_{1:T}`，encoder 把影格映射成低維潛表徵 `z_{1:T}`；predictor 由當前 `z_t` 與動作 `a_t` 自回歸地預測下一個 `z_{t+1}`。encoder 與 predictor 以 MSE 預測損失聯合優化，不依賴 stop-gradient、EMA 或預訓練表徵。為防止崩塌，SIGReg 正則項強制潛嵌入為高斯分佈以提升特徵多樣性：把嵌入投影到多個隨機方向，對每個一維投影做常態性檢定，彙總後使整體嵌入分佈趨近各向同性高斯。*

---

## 1. 研究動機

- **世界模型（WM）** 學習預測動作的後果，讓 agent 能「在想像中」規劃與自我改進，這在 **離線（offline）** 設定特別有價值。
- **JEPA**（LeCun 提出）不建模環境的每個細節，而是把觀測編碼到精簡低維潛空間，並預測未來觀測的潛表徵。
- **核心難題：崩塌**——模型把所有輸入映射到幾乎相同的表徵，就能輕鬆滿足時間預測目標，導致表徵無用。
- 既有解法多半依賴啟發式正則、多目標損失、外部資訊或預訓練 encoder，常帶來額外的不穩定或大幅增加訓練複雜度。

![Fig.2 各類潛空間世界模型特性比較](figs/LeWM/fig2.png)

*圖 2：潛空間世界模型方法的特性。端到端方法（PLDM）從像素聯合學 encoder 與 predictor，但超參數多且沒有防崩塌保證；基於基礎模型的方法（DINO-WM）凍結預訓練 encoder 避免崩塌，但放棄端到端學習；任務特定方法（Dreamer、TD-MPC）需要獎勵或特權狀態。LeWM 結合三者優點：端到端、任務無關、基於像素、免重建、免獎勵，且只有 1 個有理論防崩塌保證的超參數。*

### 主要貢獻
1. 提出能在 **單張 GPU** 上從原始像素學習潛空間世界模型的端到端 JEPA，目標函數簡單穩定，對架構與超參數選擇都很穩健，並可做 **對數時間** 的超參數搜尋。
2. 只用 **15M 參數** 就在多種 2D/3D 任務達到競爭力的控制表現，超越現有端到端 JEPA，與基礎模型式世界模型相當但成本低得多，規劃快達 **48×**。
3. 透過物理量探測與 **違反預期（violation-of-expectation）** 測試評估潛空間的物理理解。

![Fig.3 規劃時間與固定算力下的表現](figs/LeWM/fig3.png)

*圖 3：左：完整規劃時間（50 次平均），LeWM 用比 DINO-WM 少約 200 倍的 token 編碼觀測，速度約快 50 倍（0.98 s vs. 47 s）。中、右：相同 FLOPs 下，LeWM 在 Push-T（90 vs. 13）與 OGBench-Cube（74 vs. 48）大幅勝過 DINO-WM。*

---

## 2. 相關研究

- **生成式世界模型**（像素空間）：IRIS、DIAMOND、Δ-IRIS、OASIS、DreamerV4（模擬 Minecraft、CS、Crafter）、Genie、HunyuanWorld、WorldGym。多半假設有獎勵訊號；本文聚焦 **無獎勵** 設定。
- **JEPA 系列**：
  - 自監督表徵學習：I-JEPA（影像）、V-JEPA/V-JEPA 2（影片）、Echo-JEPA/Brain-JEPA（醫療）——通常用 **EMA + stop-gradient** 防崩塌，但理論理解有限（不對應一個明確的優化目標）。
  - 動作條件世界模型：有些用預訓練 encoder（DINO-WM、V-JEPA 2-AC）→ 表徵上限受限於預訓練模型；**PLDM** 端到端，用 VICReg 加額外正則項，但有已知的訓練不穩定與擴展性問題。
- **潛空間規劃**：World Models（Ha & Schmidhuber）、Dreamer 系列在想像中訓練策略；近期則在測試時直接於潛空間做 **MPC**（TD-MPC、DINO-WM、PLDM）。

---

## 3. 方法：LeWorldModel

### 3.1 學習潛空間世界模型

**離線資料**：完全離線、無獎勵。只用無標註的「觀測 + 動作」軌跡，行為策略不需最優（可為準專家或探索性），只要充分覆蓋環境動態。

**模型架構**：

$$\text{Encoder: } z_t = \mathrm{enc}_\theta(o_t) \qquad \text{Predictor: } \hat z_{t+1} = \mathrm{pred}_\phi(z_t, a_t)$$

- **Encoder**：ViT-Tiny（約 5M 參數，patch 14、12 層、3 heads、hidden 192）。取最後一層 `[CLS]` token，再經過一個帶 **BatchNorm** 的 1 層 MLP 投影。
  - 為何要投影？ViT 最後一層有 LayerNorm，會讓防崩塌目標無法有效優化。
- **Predictor**：6 層、16 heads、10% dropout 的 Transformer（約 10M）。動作透過 **AdaLN** 注入每一層，AdaLN 參數 **初始化為 0**，讓動作條件逐步發揮作用。輸入 N 幀歷史表徵，用時間因果遮罩自回歸預測下一幀；後面同樣接一個投影器。

**訓練目標**：

1. 預測損失（teacher forcing）：

$$\mathcal L_{pred} \triangleq \|\hat z_{t+1} - z_{t+1}\|_2^2$$

   只有這項的話會崩塌（encoder 輸出常數即可）。

2. **SIGReg**（Sketched-Isotropic-Gaussian Regularizer）：鼓勵潛嵌入匹配各向同性高斯。高維常態檢定很難，所以把嵌入投影到 M 個隨機單位方向 `u^{(m)}`，對每個一維投影 `h^{(m)} = Z u^{(m)}` 計算 **Epps–Pulley** 檢定統計量 `T(·)`：

$$\mathrm{SIGReg}(Z) \triangleq \frac{1}{M}\sum_{m=1}^{M} T\big(h^{(m)}\big)$$

   由 **Cramér–Wold 定理**：所有一維邊際分佈都匹配 ⇔ 整體聯合分佈匹配。

3. 完整目標：

$$\mathcal L_{LeWM} \triangleq \mathcal L_{pred} + \lambda\,\mathrm{SIGReg}(Z)$$

- 只有兩個超參數：投影數 M（預設 1024）與權重 λ（預設 0.1）。實驗顯示 M 幾乎不影響結果 → **λ 是唯一需要調的超參數**，可用二分搜尋（O(log n)）。
- 不使用 stop-gradient、EMA 或其他穩定化技巧，梯度流經所有元件，全部參數聯合優化。

**訓練虛擬碼**（附錄 Alg. 3）：

```python
def LeWorldModel(obs, actions, lambd=0.1):
    emb = encoder(obs)                    # (B, T, D)
    next_emb = predictor(emb, actions)    # (B, T, D)
    pred_loss = F.mse_loss(emb[:, 1:], next_emb[:, :-1])   # 下一步嵌入預測
    sigreg_loss = mean(SIGReg(emb.transpose(0, 1)))        # 逐步 SIGReg（防崩塌）
    return pred_loss + lambd * sigreg_loss
```

### 3.2 潛空間規劃

![Fig.4 用 LeWM 做潛空間規劃](figs/LeWM/fig4.png)

*圖 4：給定初始觀測 `o_1` 與目標 `o_g`，encoder 得到 `z_1` 與 `z_g`；predictor 往前 rollout 到 horizon H；以最後預測狀態與目標嵌入間的潛空間成本，引導 solver 優化動作序列，反覆直到收斂。*

- Rollout：`ẑ_{t+1} = pred_φ(ẑ_t, a_t)`，`ẑ_1 = enc_θ(o_1)`
- 成本：`C(ẑ_H) = ‖ẑ_H − z_g‖²`，求 `a*_{1:H} = argmin C(ẑ_H)`
- Solver：**Cross-Entropy Method（CEM）**；搭配 **MPC**（只執行前 K 步再重新規劃）以減少自回歸累積誤差。
- 設定：每次取樣 300 條動作序列，Push-T 最多 30 次迭代、其他 10 次，取前 30 名為 elite；horizon 5（frame-skip 5 → 25 個環境步）。

---

## 4. 規劃表現

### 4.1 評測環境

![Fig.5 評測環境](figs/LeWM/fig5.png)

*圖 5：由左至右：Push-T（2D 推 T 形方塊）、OGBench-Cube（3D 機械手臂搬方塊）、Two-Room（2D 穿門導航）、Reacher（2 關節手臂到達目標）。皆為連續動作空間。*

**基線**：DINO-WM、PLDM（兩個 SOTA JEPA 方法）、GCBC（目標條件行為複製）、GCIVL、GCIQL（目標條件離線 RL）。為公平起見，DINO-WM 預設不給本體感知資訊。

### 4.2 結果

![Fig.6 各環境規劃表現](figs/LeWM/fig6.png)

*圖 6：Two-Room、Reacher、Push-T、OGBench-Cube 的規劃成功率。*

| 環境 | LeWM | PLDM | DINO-WM | 備註 |
|---|---|---|---|---|
| Two-Room | 87 | 97 | 100 | 最簡單環境，LeWM 反而最差 |
| Reacher | **86** | 78 | 79 | |
| Push-T | **96** | 78 | 74 | DINO-WM + 本體感知也只有 92 |
| OGBench-Cube | 74 | 65 | **86** | 3D、視覺較複雜 |

- Push-T 上 LeWM 比 PLDM 高 18 個百分點；**只用像素就勝過有本體感知的 DINO-WM**。
- **Two-Room 為何變差**：資料多樣性與內在維度太低，難以在高維潛空間匹配 SIGReg 的各向同性高斯先驗 → SIGReg 在極低複雜度環境的潛在限制。
- **OGBench-Cube**：3D、視覺複雜度高，從頭訓練 encoder 較難。
- 規劃完整一次 **< 1 秒**，比 DINO-WM 快 48×，且規劃時間在不同環境間一致。

### 4.3 訓練穩定性

- **SIGReg 內部參數**（投影數、積分節點數）幾乎不影響表現 → λ 是唯一有效超參數；PLDM 需要 O(n⁶) 的格點搜尋。
- **嵌入維度**：需要夠大（約 184 以上），之後很快飽和。
- **Encoder 架構**：換成 ResNet-18 也有競爭力，ViT 略好。

![Fig.15 消融](figs/LeWM/fig15.png)

*圖 15（附錄）：左：嵌入維度；中：SIGReg 隨機投影數；右：積分節點數。後兩者幾乎不影響結果。*

![Fig.16 λ 敏感度](figs/LeWM/fig16.png)

*圖 16（附錄）：λ ∈ [0.01, 0.2] 成功率都在 80% 以上，λ ≈ 0.09 最佳；λ = 0.5 時正則項壓過預測損失才明顯下降。*

- **訓練曲線**：LeWM 的兩項損失平滑單調收斂（SIGReg 在早期急降後持平）；PLDM 的七項損失則有多項雜訊大、不單調。

---

## 5. 量化 LeWM 的物理理解

### 5.1 潛空間的物理結構

**物理量探測（Push-T）**：

| 屬性 | 模型 | Linear MSE↓ | Linear r↑ | MLP MSE↓ | MLP r↑ |
|---|---|---|---|---|---|
| Agent 位置 | DINO-WM | 1.888 | 0.977 | 0.003 | 0.999 |
| | PLDM | 0.090 | 0.955 | 0.014 | 0.993 |
| | **LeWM** | **0.052** | 0.974 | 0.004 | 0.998 |
| 方塊位置 | DINO-WM | 0.006 | 0.997 | 0.002 | 0.999 |
| | PLDM | 0.122 | 0.938 | 0.011 | 0.994 |
| | **LeWM** | 0.029 | 0.986 | 0.001 | 0.999 |
| 方塊角度 | DINO-WM | 0.050 | 0.979 | 0.009 | 0.995 |
| | PLDM | 0.446 | 0.745 | 0.056 | 0.972 |
| | **LeWM** | 0.187 | 0.902 | 0.021 | 0.990 |

LeWM 全面優於 PLDM，與 DINO-WM 相當（DINOv2 訓練資料多兩個數量級，約 1.24 億張影像）。

**解碼潛空間**：訓練一個（僅供可視化的）decoder 從單一 192 維 `[CLS]` 嵌入重建影像——雖然訓練時從未使用重建，仍能還原場景，表示精簡潛空間保留了足夠的物理狀態資訊。

![Fig.7 OGBench-Cube predictor rollout](figs/LeWM/fig7.png)

*圖 7：OGBench-Cube 上的 predictor rollout。以三張影像為 context，依動作序列 open-loop 自回歸生成未來潛表徵，再用事後訓練的 decoder 解碼。可見全域場景結構被保留，但末端執行器角度等細節未完整保存。*

![Fig.10 訓練過程中的 decoder 可視化](figs/LeWM/fig10.png)

**潛空間可視化**：t-SNE 顯示潛表徵保留了 Push-T 環境的空間結構（鄰近關係與相對位置）。

![Fig.13 Push-T 潛空間可視化](figs/LeWM/fig13.png)

**時間路徑變直（Temporal Straightening）**：受神經科學「時間拉直假說」啟發，量測相鄰潛速度向量的 cosine 相似度。LeWM 的潛軌跡在訓練中 **自發** 變得越來越直，甚至比有專門平滑正則項的 PLDM 還直。

![Fig.17 Temporal Straightening](figs/LeWM/fig17.png)

### 5.2 違反預期（Violation-of-Expectation, VoE）框架

- 借鏡發展心理學：模型對違反物理規律的事件應給出較高的 **驚訝度**（預測與實際觀測的差距）。
- 兩種擾動：**視覺擾動**（物體突然變色）、**物理擾動**（物體瞬移到隨機位置）。

![Fig.8 VoE 評估](figs/LeWM/fig8.png)

*圖 8：TwoRoom、PushT、OGBench Cube 三環境的驚訝度曲線。瞬移造成明顯尖峰（paired t-test，p < 0.01，三環境皆顯著）；變色則較弱且不顯著 → LeWM 對 **物理** 擾動比 **視覺** 擾動更敏感。*

---

## 6. 結論與限制

**結論**：LeWM 是穩定的端到端潛空間世界模型學習方法。在原始像素輸入的連續控制環境中，在資料效率、規劃時間、訓練時間與穩定性上優於先前方法，任務表現仍具競爭力。穩定性來自明確鼓勵潛嵌入趨近各向同性高斯以防崩塌。

**限制與未來方向**：
1. 規劃仍侷限於 **短 horizon** → 需要階層式世界模型做長程推理。
2. 依賴覆蓋充足的離線資料；在簡單、低維環境中 SIGReg 較弱。可在大型多樣影片資料上預訓練以取得更強先驗。
3. 依賴動作標籤 → 可用 inverse dynamics 建模來緩解。

---

## 附錄重點

- **SIGReg 細節**：Epps–Pulley 統計量 $T^{(m)} = \int w(t)\,|\phi_N(t; h^{(m)}) - \phi_0(t)|^2 dt$，其中 $\phi_N$ 為經驗特徵函數、$\phi_0$ 為標準常態的特徵函數、權重 $w(t)=e^{-t^2/2\lambda^2}$；積分以梯形法、節點均勻分佈於 [0.2, 4]。
- **實作**：frame-skip 5；batch 128；子軌跡 4 幀 + 4 個 5 步動作塊；影像 224×224；history 長度 Push-T/Cube 為 3、TwoRoom 為 1。
- **資料**：TwoRoom 10k 集（啟發式雜訊策略）；Push-T 20k 專家集（同 DINO-WM）；OGBench-Cube 10k 集；各訓練 10 epochs。
- **其他消融**：predictor 用 ViT-S 最佳；加入重建損失 **反而略差**（JEPA 目標已足夠，重建會逼模型記與控制無關的視覺細節）；predictor dropout 0.1 最佳；多種 solver（CEM、SGD、Adam…）比較。
- 多個 seed 重訓的變異小，PLDM 變異較大。

---

## 個人筆記

- 與 **LaWAM / LiLa-WAM** 的差異：那兩篇都依賴 **凍結的 DINOv3**，LeWM 則主張自己端到端學 encoder，靠 SIGReg 防崩塌——如果要做「小模型、從頭訓練」的方向，這篇是很好的基礎。
- RobustVLA 筆記裡的想法：可以把 17 種擾動評測框架套到 LeWM 上，看 JEPA 世界模型的弱點分佈是否和 VLA 不同。LeWM 的 VoE 結果已暗示它「對物理擾動敏感、對外觀擾動較不敏感」，可作為假設。
