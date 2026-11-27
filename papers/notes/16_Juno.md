# Juno：馴服 VLA 的預測潛表徵

> **原標題**：Juno: Taming Predictive Latents for Vision-Language-Action Models
> **作者**：Yuchen Zhu, Chenyi Xu, Yulin Zhang, Gang Xu, Wentao Zhu
> **單位**：中國科學技術大學、寧波東方理工大學（Eastern Institute of Technology, Ningbo）、杭州電子科技大學、上海科技大學
> **來源**：arXiv:2610.09940v2 [cs.RO]（2026/10/11）
> **網站**：juno-policy.github.io

---

## 一句話總結

**Juno** 用**一個**動作條件 JEPA 世界模型（基於 **LeWorldModel**，ViT-Tiny、約 15M）在 VLA 生命週期中扮演三個角色：**(1) 控制對齊的表徵主幹**——在與策略相同的機器人資料上從像素訓練，並用 **Dynamic CLS loss** 把「動作加權的 patch 變化」轉移到全域 CLS token；**(2) 預測式 teacher**——把 JEPA patch 特徵融入 VLA 視覺 token，並用 Mixture-of-Transformers 的**解耦推理分支**蒸餾未來潛狀態；**(3) 可適應的動力學模型**——部署時採 **dynamics-first TTT**：世界模型用**所有**轉移（含失敗）更新，凍結後再用**經驗證的成功執行**以 LoRA 重新對齊策略。SimplerEnv 上從 Qwen3GR00T 的 60.9% 提升到 68.5%，TTT 後 72.7%；真實機器人在背景 / 高度 / 物體偏移下保有 70–75%，base 策略則掉到 0%。

---

## 摘要（翻譯）

聯合嵌入預測架構（JEPA）在表徵空間中預測被遮蔽或未來的觀測，自然地為 VLA 模型提供預測潛表徵。然而要讓這些潛表徵在預訓練、策略學習與部署各階段都有用，必須處理三種失敗：與特定機器人控制不匹配、干擾動作學習、以及分佈偏移下 teacher 失準。我們提出 Juno，一個以單一動作條件 JEPA 為核心的統一框架，它同時是控制對齊的表徵主幹、預測式 teacher 與可適應的動力學模型。預訓練時，我們在與機器人形態匹配的軌跡上訓練它，並用 dynamic CLS loss 把動作加權的 patch 動態轉移到精簡的全域狀態。策略學習時，我們把當前影格的 JEPA patch 融入 VLA 感知，並用具有獨立轉換參數的解耦推理分支蒸餾未來潛狀態以生成動作。部署時，我們在**所有**觀察到的轉移（包括失敗的 rollout）上適應世界模型，凍結適應後的 teacher，再用 LoRA adapter 與可訓練的 action head 在**經驗證的執行**上重新對齊策略，不需要專家修正或任務獎勵。在 SimplerEnv 上，Juno 把平均成功率從最強 baseline Qwen3GR00T 的 60.9% 提升到 68.5%，測試時適應進一步達到 72.7%；在真實機器人上，它在背景、高度與物體偏移下保有 70%–75% 的成功率，而 base 策略崩潰到 0%。

![Fig.3 Juno 總覽](figs/Juno/fig3.png)

*圖 3：左上：Dynamic CLS 預訓練，讓 CLS 的轉移對齊凍結 JEPA supervisor 的動作加權 patch 變化。左下：JEPA 特徵豐富視覺 token，解耦的預測分支蒸餾未來潛狀態，共同引導動作生成。右：測試時適應先用成功與失敗的執行更新世界模型，再用經驗證的成功執行重新對齊策略。火焰 / 雪花表示可訓練 / 凍結。*

---

## 1. 研究動機：每個階段一個障礙

| 階段 | 障礙 | Juno 的回應 |
|---|---|---|
| 預訓練 | 網路影片學到的表徵視覺很強，但不符合特定機器人可控的動作 | **Control-Aligned Pretraining**：在同一批機器人資料上訓練 LeWM + Dynamic CLS loss |
| 策略學習 | 預測目標直接接在共享的視覺–語言路徑上，預測梯度干擾控制；對齊未來的狀態不一定能解碼成動作 | **Decoupled Predictive Reasoning**：patch 融合 + MoT 解耦分支，同時收對齊與動作梯度 |
| 部署 | 既有適應方法假設 teacher 可靠，但嚴重偏移下 teacher 本身失準；部署資料多數是失敗 rollout，不能當策略目標 | **Dynamics-First TTT**：先適應世界模型（全部資料），再適應策略（只用成功資料） |

核心觀察（論文原句意譯）：**「失敗的動作不能教機器人該做什麼，但忠實記錄了世界如何回應。」**

---

## 2. 相關研究

- **潛空間預測世界模型**：JEPA 家族（I-JEPA、V-JEPA、V-JEPA 2、LeJEPA）、DINO-WM、LeWM、VLA-JEPA、潛動作（Genie、LAPA、UniVLA）。
- **World Action Models**：FLARE、VLA-JEPA、JEPA-VLA、FRAPPE、FutureVLA、VLAFlow、foresight token（InternVLA-A1.5）、潛子目標（LaWAM、H-WM）、RepWAM、Being-H0.7。作者指出：**對齊未來不代表對齊後的狀態能解碼成對應動作**。
- **機器人 TTT**：TTT-VLA、**T³VF**、**AdaWorldPolicy**、EVOLVE-VLA、**VANE**、RoboTTT、WAM-TTT、AdaJEPA。作者批評這些方法都**假設 teacher 可靠**。

---

## 3. 方法

### 3.1 前置：LeWM 式 JEPA 世界模型

$$[c_t, P_t] = f_\theta(o_t),\quad \hat c_{t+1} = g_\phi(c_t, a_t),\quad \mathcal L_{JEPA} = \mathcal L_{pred}(\hat c_{t+1}, c_{t+1}) + \lambda_{reg}\mathcal R(c)$$

c_t 為 CLS token，P_t 為 patch grid，R 為潛表徵正則（附錄：**SIGReg**，權重 0.2、1,024 個投影、17 knots）。

### 3.2 Control-Aligned Pretraining 與 Dynamic CLS loss

![Fig.2 patch vs. CLS 的時間變化](figs/Juno/fig2.png)

*圖 2：(a) LeWM 與 V-JEPA2 在 t\* 與 t\*+Δt 之間的 patch 時間 cosine 距離：LeWM 的變化集中在機器人–物體互動處，V-JEPA2 散佈整個場景。(b) 時間狀態相似度：LeWM 的 CLS 在 pick-and-place 時幾乎不變，加上 L_dyn 後變得敏感。*

- 問題：LeWM 只用 CLS 做預測與規劃，丟掉 patch grid；局部的物體 / 接觸變化被靜態背景稀釋。
- 兩階段：先用 L_JEPA 訓練 LeWM，再**凍結一份當 patch supervisor** f̄，繼續訓練。
- 動作加權 patch 目標：

$$\Delta\bar p_{t,i} = \bar p_{t+1,i} - \bar p_{t,i},\quad m_{t,i} = \frac{\|\Delta\bar p_{t,i}\|_2}{\sqrt D},\quad \alpha_{t,i} = \mathrm{softmax}_i(\tilde m_{t,i}/\tau),\quad u_t = \sum_i \alpha_{t,i}\Delta\bar p_{t,i}$$

  （m̃ 是除以平均變化量的相對值，τ = 0.5）
- `L_dyn = E‖Δc_t − u_t‖²`，總損失 `L = L_JEPA + λ_dyn L_dyn`（λ_dyn = 0.2）。
- 規格：ViT-Tiny（224、patch 14、768 hidden、192 維潛投影）；predictor 6 層；在 Bridge/Fractal 的 4 幀視窗（stride 2）上訓練。

### 3.3 Decoupled Predictive Reasoning

- **Patch-level fusion**：凍結 JEPA encoder 的當前影格 patch → 兩層 MLP → cross-attention + gated residual（γ = 0.2）融入 VLA 原生視覺 token，不改變原 token 序列。
- **未來潛狀態蒸餾**：附加 K = 8 個可學習推理 query，由 **Mixture-of-Transformers** 分支處理（與視覺–語言分支參數分開、共享 causal attention）；每個 query 對齊一個未來步的凍結 JEPA CLS（8 幀、stride 2）：

$$\mathcal L_{align} = \frac{1}{BK}\sum_{b,k}\big[1 - \cos(\hat z_{b,k}, z^+_{b,k}) + \lambda_{sl1}\,\mathrm{SmoothL1}(\hat z_{b,k}, z^+_{b,k})\big]$$

- 整段 hidden sequence（含推理狀態）條件化 flow-matching action decoder → 推理分支同時收到對齊與動作梯度，**讓對齊後的狀態可解碼成動作**。
- `L_VLA = L_FM + α L_align`；推論時移除未來目標路徑。
- Base VLA：**Qwen3GR00T**（Qwen3-VL-4B + GR00T flow-matching decoder）。

### 3.4 Dynamics-First Test-Time Adaptation（Juno-TTT）

- 部署 buffer 分成 D_ok（經驗證的成功執行）與 D_fail（失敗執行），清掉無效片段；D_ttt = D_ok ∪ D_fail。
- **Stage 1：動力學適應**——在 **D_ttt 全部**上，用與預訓練相同的 L_JEPA（含 SIGReg）**全參數**更新 f_θ 與 g_φ：

$$\theta^\star, \phi^\star = \arg\min_{\theta,\phi}\ \mathbb E_{D_{ttt}}\big[\mathcal L_{pred}(g_\phi(c_t, a_t), c_{t+1}) + \lambda_{reg}\mathcal R(c)\big]$$

  「這個目標只監督已執行動作的**後果**，所以失敗軌跡與成功軌跡提供相同的學習訊號。」
- **Stage 2：策略重新對齊**——凍結適應後的 encoder 當新 teacher，**只在 D_ok 上**用 `L_FM + λ_ttt L_align` 更新；backbone 與預測分支走 LoRA（rank 32、α 64），action head 全參數可訓練，學習率調低。
- 不對稱性：**動力學適應吃下所有轉移，策略重新對齊只信任經驗證的執行，失敗動作永遠不會成為監督目標**。
- 協定是**離線**的：先在部署環境蒐集固定數量 rollout，跑完兩階段，再凍結評估。

---

## 4. 實驗

### 4.1 SimplerEnv（WidowX）

| 方法 | 平均 | Spoon | Carrot | Block | Eggplant |
|---|---|---|---|---|---|
| OpenVLA-OFT | 41.8 | 34.2 | 30.0 | 30.0 | 72.5 |
| CogACT | 51.3 | 71.7 | 50.8 | 15.0 | 67.5 |
| VLA-JEPA | 57.3 | 75.0 | 70.8 | 12.5 | 70.8 |
| π0.5 | 57.1 | 49.3 | 64.7 | 44.7 | 69.7 |
| GR00T-N1.6-Bridge | 57.1 | 64.5 | 65.5 | 5.5 | 93.0 |
| Qwen3GR00T（base） | 60.9 | 72.9 | 60.4 | 14.6 | 95.8 |
| **Juno** | 68.5 | 86.5 | 59.4 | 31.3 | 96.9 |
| **+ Juno-TTT** | **72.7** | **94.8** | **62.5** | **37.5** | 95.8 |

- SimplerEnv 的 TTT 是在**名目條件（無偏移）**下做的，用 frozen 策略自己的 rollout；三個任務變好，Eggplant 持平。

### 4.2 RoboCasa-GR1（24 個桌面任務，單一多任務模型）

| 方法 | PnP+Close | 從砧板 | 從餐墊 | 從盤子 | 從托盤 | 平均 |
|---|---|---|---|---|---|---|
| GR00T-N1.6 | 24.2 | 56.9 | 51.9 | 57.6 | 55.1 | 47.6 |
| Qwen3OFT | 43.7 | 50.4 | 41.5 | 61.0 | 49.2 | 48.8 |
| Qwen3GR00T | 50.3 | 52.8 | 38.0 | 58.5 | 39.2 | 47.8 |
| **Juno** | **57.3** | **64.8** | **55.5** | **68.0** | **53.6** | **59.6** |

- 24 個任務中 21 個優於 Qwen3GR00T、16 個為最佳。

### 4.3 真實機器人（AgileX Cobot Magic 右手 PiPER，60 條示範「把紅方塊放進藍碗」）

![Fig.4 真實機器人設定](figs/Juno/fig4.png)

*圖 4：(a) 平台；(b) 凍結策略的名目與偏移條件（背景、工作面高度 +10 cm、物體換成葡萄，累加）；(c) TTT 用的高斯觀測噪聲與動態照明。*

**凍結策略（20 次）**

| 方法 | 名目 | 背景 | + 高度 | + 高度 + 物體 |
|---|---|---|---|---|
| Qwen3GR00T | 40%（8/20） | 0% | 0% | 0% |
| **Juno** | **100%（20/20）** | **75%** | **70%** | **70%** |

**TTT（每個條件另外蒐集 40 條 rollout）**

| 方法 | 高斯噪聲 | 動態照明 |
|---|---|---|
| Juno（凍結） | 40% | 55% |
| + Juno-TTT | **65%** | **70%** |

### 4.4 元件消融（SimplerEnv 平均，leave-one-out）

| 移除 | 平均 |
|---|---|
| Fusion | 53.9（−14.6，**低於 base VLA**） |
| MoT 分支 | 65.4（−3.1） |
| L_align | 60.8（−7.7，等於 base） |
| Fusion + MoT | 60.4（−8.1） |
| L_dyn | 65.6（−2.9） |
| 完整 Juno | **68.5** |

- **Fusion 與 MoT 是一對**：只拿掉 fusion 時，預測分支把未來目標強加在「沒有落地」的表徵上，反而有害。
- 沒有 L_align 就沒有任何增益 → 預測分支只有在被直接監督時才有用。

---

## 5. 結論

把預測式世界模型整合進 VLA 的預訓練、策略學習與測試時適應；控制對齊的表徵、解耦的預測推理與 dynamics-first 適應，把未來狀態預測與動作生成連結起來，並藉部署經驗提升對分佈偏移的穩健性。未來工作：更大的資料、更多任務與機器人形態。

---

## 個人筆記

- **這篇是 Adapt-or-Alarm 假設 H1 的直接「對手」**：Juno 明確主張失敗 rollout 的轉移是「**有效的動力學監督**」，把它們全部拿來更新世界模型。如果同一個世界模型的殘差也被拿來當失敗警報，這樣做就是在**教模型把失敗的後果當作可預測的正常動態** → 正是我們想量測的「TTT 讓監控失明」。Juno 自己沒有監控需求，所以不會碰到這個問題。
- **誰判定成功？** 論文只寫「verified successful executions」（附錄 D 也只說 Stage B 只用成功資料），**沒有說明驗證者是誰**——在真實機器人上推測是人工判定。這等於假設有一個完美的失敗偵測器，也讓 TTT 實際上不是「無監督」的。報告裡可以指出：我們的方法正是要把這個「成功驗證」自動化。
- **TTT 是離線的**（蒐集 40 條 → 適應 → 凍結評估），不是 episode 內的線上更新；和 SALT、VANE、T³VF 的線上設定不同，比較時要註明。
- **SIGReg 已經用在 TTT 的 Stage 1**（權重 0.2）→ 證實 research_assessment 的判斷：「TTT 加 SIGReg」不能當貢獻，只能當消融。
- Juno 的世界模型是 **LeWM**（我們備選的第二個模型），而且 Dynamic CLS 的動機（CLS 會稀釋局部互動變化）也提醒我們：在 LeWM 上做殘差監控，**只看 CLS 可能抓不到局部失敗**，要用 patch 級殘差。
- 真實機器人 base 策略名目只有 40%、偏移下全 0，對比幅度很大但樣本只有 20 次，可信區間很寬。
