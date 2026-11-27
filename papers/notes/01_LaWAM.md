# LaWAM：用於高效、具動態感知機器人策略的潛空間世界-動作模型

> **原標題**：LaWAM: Latent World Action Models for Efficient Dynamics-Aware Robot Policies
> **作者**：Jialei Chen, Kai Wang, Kang Chen, Shuaihang Chen, Feng Gao, Wenhao Tang, Zhiyuan Li, Weilin Liu, Zhuyu Yao, Boxun Li, Yuanbo Xu†, Chao Yu†
> **單位**：清華大學、吉林大學、南開大學、北京大學、哈爾濱工業大學、中關村學院、Striding.AI、無問芯穹（Infinigence AI）
> **來源**：arXiv:2606.15768v1 [cs.RO]，2026/06/14
> **關鍵字**：Robot Manipulation, World Action Models, Latent World Models

---

## 一句話總結

不生成未來影片，而是在 **DINOv3 特徵空間** 預測「一個 action chunk 之後畫面會變成什麼樣」的 **潛空間視覺子目標（latent visual subgoal）**，再讓 action expert 依此子目標生成動作；做法是把 **latent action model 的 decoder 拿來當世界模型（LaWM）**。結果：LIBERO 98.6%、RoboTwin 91.22%，推論 187 ms，比像素空間 WAM 快最多 24 倍。

---

## 摘要（翻譯）

視覺-語言-動作模型（VLA）借助大規模視覺-語言預訓練來進行具語意的機器人控制，但通常缺乏對「機器人動作會如何改變場景」的明確預見能力。世界-動作模型（World-Action Models, WAMs）透過以預測的未來作為策略條件來彌補這點，然而現有方法通常仰賴計算量龐大的影片生成，且存在大量像素層級的冗餘。

本文提出 **LaWAM（Latent World Action Model）**，透過精簡的 **潛空間視覺子目標** 而非重建的未來影片，將預測性動態提供給機器人策略。LaWAM 的核心是一個 **以潛在動作為條件的潛空間世界模型（LaWM）**：作者在預訓練視覺基礎模型的潛空間中訓練一個 latent action model，並將其 forward decoder 重新用來預測未來觀測特徵、以描述場景演變。LaWAM 接著以這些預測的潛空間子目標作為動作生成的條件，實現具動態感知的機器人控制。

LaWAM 在 LIBERO（98.6% SR）、RoboTwin（91.22% SR）及真實世界操作任務上達到 SOTA 或具競爭力的成功率，同時維持低延遲：每個 action chunk 預測只需 187 ms，比像素空間 WAM 最多快 24 倍。

![Fig.1 延遲-成功率權衡](figs/LaWAM/fig1.png)

*圖 1：LIBERO 上的延遲-成功率權衡。橫軸為 A100 上 10 步去噪的延遲，縱軸為成功率；圓面積代表模型大小，粉紅扇形代表世界模型參數佔比。*

---

## 1. 研究動機（Introduction）

**VLA 的問題**：大多數 VLA 只根據「當前」視覺-語言脈絡預測動作，沒有明確建模候選動作下場景會怎麼演變。

**現有 WAM 的三個效率問題**：

1. **把容量花在像素合成上**：很多方法預測未來圖像/影片，大量建模能力被用在像素細節，而非精簡、與動作相關的動態。
2. **迭代生成造成推論延遲**：同一評測設定下，LingBot-VA 一次推論要 **4482 ms**，而 π0.5 只要 **220 ms**。
3. **預測目標不對**：對操作任務來說，有效的未來預測應該揭露「下一個 action chunk 相關的狀態變化」，而不只是生成「看起來合理、與任務一致」的未來。

**本文思路**：

- 提出 **LaWM**：直接預測精簡的潛空間視覺子目標，而不是合成未來影像。
- 重新審視 **latent action model（LAM）**：LAM 包含一個從視覺轉移推斷 latent action 的 inverse-dynamics encoder，以及一個「給定當前潛狀態與 latent action → 預測未來潛狀態」的 decoder。過去的 latent-action VLA（LAPA、Genie 等）只把 decoder 當訓練輔助元件、預訓練完就丟掉；**本文反過來把 decoder 當成核心的世界模型**。
- 整體訓練使用約 **3,000 小時機器人影片 + 1,500 小時第一人稱人類影片**。
- 推論時：policy 預測 latent action → LaWM 單次 forward 解碼成潛空間子目標 → action expert 依「當前脈絡 + 子目標」生成 action chunk。
- 模型總大小 **2.3B**；LaWM 只有 **230M**，比 WAN 5B backbone 少約 **95%** 世界模型參數。

![Fig.2 LaWAM 總覽](figs/LaWAM/fig2.png)

*圖 2：LaWAM 總覽。Stage 1 從視覺轉移學習一個以 latent action 為條件的世界模型：inverse-dynamics encoder 推斷 latent action，decoder 保留下來作為 LaWM 預測未來觀測特徵。Stage 2 把 LaWM 整合進 VLA 策略：latent-action 蒸餾教策略如何驅動 LaWM，LaWM 預測的潛空間子目標再傳給 Alternate-DiT action expert 生成動作。*

---

## 2. 相關研究

| 類別 | 代表作 | 與 LaWAM 的差異 |
|---|---|---|
| **VLA** | OpenVLA、π0、GR00T、Gemini Robotics、FLARE | 語意強，但未明確推理場景演變；部分方法用 future query / feature alignment，把未來動態壓進少量 latent token，沒有把「動作條件化的未來觀測特徵」明確交給 action generator。 |
| **像素空間 WAM** | Cosmos-Policy、LingBot-VA、Motus、π0.7（用另一個像素模型產生子目標） | 有明確物理預見，但迭代生成昂貴且外觀冗餘。 |
| **效率導向 WAM** | Fast-WAM、GigaWorld-Policy | 把未來預測變成輔助任務，弱化了測試時「預測動態作為條件」的角色。 |
| **LDA-1B** | 也在 DINO 潛空間建模 | 但用擴散方式「聯合去噪」未來視覺狀態與動作；LaWAM 是 **單次、非迭代** 的潛空間子目標。 |
| **Latent Action Models** | LAPO、Genie、LAPA、CoMo、UniVLA、VLA-JEPA | 多數聚焦 latent action 空間本身；Garrido et al. 同期觀察到 LAM 的 decoder 本身就是世界模型，LaWAM 把這點變成「面向策略的潛空間動態介面」。 |

---

## 3. 方法

### 3.1 問題設定

- `o`：當前觀測，`l`：任務指令，`a_{1:T}`：固定物理時間 τ 內的 action chunk。
- 標準 VLA：直接建模 `p(a_{1:T} | o, l)`。
- 常見 WAM 分解：

$$p(a_{1:T}, o_T \mid o, l) = \underbrace{p(o_T \mid o, l)}_{\text{未來預測}}\; \underbrace{p(a_{1:T} \mid o, o_T)}_{\text{IDM}}$$

  第二項是 inverse-dynamics model（IDM）：把想要的未來畫面映射成動作。像素 WAM 必須生成密集的未來畫面，但 chunk 層級的控制其實只需要「相關場景變化」的精簡描述。

- **LaWAM 的做法**：在凍結的視覺特徵空間表示未來。令凍結 encoder 為 `f_ψ`，`u = f_ψ(o)`、`u_T = f_ψ(o_T)`，先學一個 latent action model：

$$z \sim q_\phi(z \mid u, u_T), \qquad \tilde u_T = \mathrm{LaWM}_\omega(u, z)$$

  `q_φ` 是 latent-action posterior（潛空間 IDM），decoder 從當前特徵與 `z` 預測未來特徵，**這個 decoder 就是 LaWM**。

- 推論時拿不到 `u_T`，所以 policy 要自己先預測 latent action：

$$p(a_{1:T}, \hat u_T, \hat z \mid o, l) = \underbrace{p_\theta(\hat z \mid o, l)}_{\text{Policy Prior}}\; \underbrace{p_\omega(\hat u_T \mid u, \hat z)}_{\text{LaWM}}\; \underbrace{p_\eta(a_{1:T} \mid o, l, u, \hat u_T)}_{\text{Action Expert}}$$

### 3.2 Stage 1：Latent World Model（LaWM）

- 每筆訓練資料：當前觀測 `o` 與經過物理時間 τ 後的觀測 `o_T`，編碼為 `(u, u_T)`。
- IDM encoder 推斷 `z`，decoder 用 `(u, z)` 預測 `ũ_T`。
- **輔助訊號**：一個小型 predictor `g` 從當前末端執行器狀態 `s` 與 `z` 預測未來狀態 `s_T`，讓 `z` 編碼「具身的運動」而不只是外觀變化。訓練完就丟掉。
- 損失：

$$\mathcal L_{LAM} = \underbrace{\|\tilde u_T - u_T\|_2^2}_{\mathcal L_{wm}} + \underbrace{\|g(s,z) - s_T\|_2^2}_{\mathcal L_{aux}} + \beta\, D_{KL}\big(q_\phi(z\mid u,u_T)\,\|\,\mathcal N(0,I)\big)$$

  KL 項讓 latent action 空間規整，之後才好由 policy prior 建模。因為 `u_T` 與 `s_T` 都由同一個物理間隔 τ 定義，子目標對應的是「固定的實際經過時間」，而非資料集特定的影格數。

### 3.3 Stage 2：Latent World Action Model（LaWAM）

- 部署時無法用 Stage 1 的 IDM encoder（它需要未來特徵），所以訓練 policy prior `p_θ(ẑ | o, l)` 從當前觀測與指令預測 latent action，再丟進預訓練好的 LaWM：`û_T = LaWM_ω(u, ẑ)`。
- **Action expert 採 Alternate-DiT**：一條 stream 帶 VLM backbone 的語意脈絡，另一條帶由 `(u, û_T)` 組成的潛空間動態脈絡，兩者交替，讓 expert 在去噪時結合「任務意圖」與「預測的場景演變」。
- **Knowledge Insulation（KI）**：避免 action expert 的梯度覆寫預訓練好的 LaWM 動態。
- 混合頻率資料：每個資料集保持原生控制頻率，加上 **physical-time encoding**（見附錄 C.3）。
- Stage 2 總損失：

$$\mathcal L_{LaWAM} = \lambda_{distill}\,\underbrace{\mathbb E\|\hat z - z\|_2^2}_{\mathcal L_{distill}} + \lambda_{wm}\,\underbrace{\|\hat u_T - u_T\|_2^2}_{\mathcal L_{wm}} + \mathcal L_{act}$$

  `L_act` 為條件 flow matching 損失；實驗中 `λ_distill = λ_wm = 0.1`。

![Fig.3 子目標引導的 chunk 執行](figs/LaWAM/fig3.png)

*圖 3：子目標引導的 chunk 執行。上排為一個 LIBERO chunk 內的觀測與預測的潛空間子目標；下排疊上由子目標導出的手臂熱圖，可見執行中的動作逐漸靠近預測的子目標區域。*

---

## 4. 實驗

**預訓練資料**：開源資料（EgoDex、Ego4D、LEGO、AgiBot World、RoboMIND、RoboCOIN、Open X-Embodiment、DROID）。LaWM 用約 3,000 小時機器人影片 + 1,500 小時人類第一人稱影片；LaWAM 策略整合只用帶語言指令的機器人軌跡，人類影片只透過 LaWM 的動態先驗間接貢獻。

### 4.1 LIBERO

| 方法 | 類別 | 大小 | 延遲 (ms) | Long | Goal | Object | Spatial | **平均** |
|---|---|---|---|---|---|---|---|---|
| OpenVLA-OFT | VLA | 7B | — | 94.5 | 97.9 | 98.4 | 97.6 | 97.1 |
| π0 | VLA | 3.5B | 220 | 88.4 | 94.4 | 96.8 | 98.0 | 94.4 |
| π0.5 | VLA | 3.5B | 220 | 92.4 | 98.0 | 98.2 | 98.8 | 96.9 |
| GR00T-N1.6 | VLA | 3.3B | 259 | 94.4 | 97.5 | 98.5 | 97.7 | 97.0 |
| UniVLA | Latent action | 7B | — | 92.0 | 95.6 | 96.8 | 96.5 | 95.2 |
| VLA-JEPA | Latent action | 3B | — | 94.2 | 97.2 | 99.6 | 96.2 | 97.2 |
| Cosmos-Policy | 像素 WAM | 2.1B | 1413 | 97.6 | 98.5 | 100.0 | 98.1 | 98.5 |
| LingBot-VA | 像素 WAM | 5.5B | 4482 | 96.6 | 97.2 | 99.6 | 98.5 | 98.5 |
| Fast-WAM | 像素 WAM | 6B | 486 | 97.6 | 95.2 | 100.0 | 98.2 | 97.6 |
| **LaWAM** | 潛空間 WAM | **2.3B** | **187** | 97.0 | 98.4 | 99.6 | 99.4 | **98.6** |

*（表格節錄自原文 Table 1，以 50 trials/task 計算）*

- LaWAM 在 VLA、latent-action、WAM 基線中取得最佳平均成功率。
- 相較 latent-action 基線的優勢說明：精簡的 action token **展開成具空間結構的潛空間子目標** 後更有效。
- 效率來自「每個 chunk 只預測一個潛空間子目標」，而非反覆生成像素影格。

### 4.2 RoboTwin 2.0（50 個雙臂任務）

| | Fast-WAM | GigaWorld-Policy | LingBot-VA | π0.5 | Motus | **LaWAM** |
|---|---|---|---|---|---|---|
| Clean | 91.98 | 86.36 | 91.50 | 82.74 | 88.66 | **92.64** |
| Randomized | 90.52 | 85.04 | **90.92** | 76.76 | 87.02 | 89.80 |

LaWAM 拿下 clean 場景平均最佳，在隨機化場景接近最強的像素 WAM，顯示非迭代的潛空間預測可擴展到複雜雙臂操作。

### 4.3 真實世界實驗

![Fig.4 真實世界 rollout](figs/LaWAM/fig4.png)

*圖 4：兩個機器人平台上的真實世界 rollout：抓放（Pick-and-Place）、開抽屜（Drawer Opening）、摺毛巾（Towel Folding）。*

| 方法 | Pick-and-Place | Open Drawer | Fold Towel | 平均 |
|---|---|---|---|---|
| π0.5 | 86.7 | 80.0 | 83.3 | 83.3 |
| GR00T-N1.6 | 83.3 | 76.7 | 46.7 | 68.9 |
| Fast-WAM | 56.7 | 63.3 | 70.0 | 63.3 |
| LingBot-VA | 76.7 | 83.3 | 0.0 | 53.3 |
| **LaWAM** | **93.3** | **86.7** | **90.0** | **90.0** |

- 每個任務 30 次試驗，包含分佈內與分佈外（超出示範範圍）的空間配置。
- 摺毛巾優勢最明顯：布料持續在動，**高延遲的 LingBot-VA 會停頓**，導致產生的動作對應到過時的布料狀態（0%）。
- 平台：Franka Emika Panda（抓放、開抽屜，各 150 筆示範）、Quanta X1 雙臂（摺毛巾，280 筆示範）。

![Fig.9 真實機器人設置](figs/LaWAM/fig9.png)

### 4.4 LaWM 動態分析

![Fig.5 跨具身 open-loop rollout](figs/LaWAM/fig5.png)

*圖 5：用共享 latent action 進行跨具身的 open-loop LaWM rollout。(a) 從來源影片推斷 latent action 軌跡；(b)–(e) 只給每個環境/具身一張初始觀測，LaWM 套用相同的 latent action 生成對應情境的潛空間 rollout。(d)(e) 使用 pi.website 上未見過的截圖。*

**解讀**：
- latent action 捕捉的是「與具身無關」的視覺轉移；
- LaWM 把它落實在當前潛空間視覺狀態上，該狀態保有實現此動態所需的具身資訊；
- 因此 **只用 latent action 當最終介面是有限的**——要經過 LaWM 展開成「落地於當前具身的視覺子目標」才最有用。

![Fig.10 LaWM rollout 相似度](figs/LaWAM/fig10.png)

*圖 10（附錄）：500 條 LIBERO 軌跡的平均 LaWM rollout。藍：rollout vs. 真實未來；灰：真實未來 vs. 初始；綠：rollout vs. 初始。rollout 一直貼近真實未來、並逐漸遠離初始狀態，說明 LaWM 真的在跟隨潛空間動態，而不是停在起點附近。*

### 4.5 元件消融

![Fig.6 消融](figs/LaWAM/fig6.png)

*圖 6：LIBERO 上的元件消融（預訓練、latent-action 蒸餾、knowledge insulation、LaWM）。*

- **拿掉 LaWM 掉最多**（尤其 LIBERO-Long）→ 明確的潛空間子目標條件是主要增益來源。
- **拿掉蒸餾** 也明顯變差 → policy 需要 LAM posterior 的直接監督才能可靠驅動 LaWM。
- **拿掉 KI + 蒸餾** 更差 → LaWM 既要被對齊的 latent action 驅動，也要被保護不受 action expert 梯度干擾。

---

## 5. 限制

1. **相機視角需相對穩定**：當相機運動主導畫面變化（例如晃動的第一人稱影片、大幅視角變化），LaWM 可能學不到一致的 latent action 空間 → 對人形/移動機器人目前不適用。
2. **資料覆蓋**：細微的可變形物體動態（摺毛巾時的布料細節）在訓練資料中稀少，LaWM 難以可靠建模；目前特徵解析度也不夠細。

## 6. 結論

LaWAM 把預測性動態帶入機器人策略推論，卻不重建像素空間的未來。它把 latent action model 的 forward decoder 重新用作 LaWM，把策略預測的 latent action 展開成落地於具身的潛空間視覺子目標，供 action chunk 生成使用。這說明 **未來預測可以作為「語意指令理解」與「物理控制」之間的精簡潛空間介面**。

---

## 附錄重點

### 架構細節（C.1、C.2）
- **視覺特徵**：蒸餾版 DINOv3 ViT-B/16。
- **LaWM**：IDM encoder 與 decoder 皆為 24 層 Transformer；encoder 採 V-JEPA2 式時空設計（當前與未來 patch 攤平成一條序列聯合處理）。
- decoder 用 **AdaLN** 注入 latent action（而非 Genie 的加法注入）；加法注入會讓 latent-action 範數波動造成視覺 token 全域偏移、loss 尖峰。
- **LaWAM**：Qwen-GR00T 架構，VLM 取 Qwen3-VL 前 16 層；action expert 為 4 個 Alternate-DiT block（共 16 層），hidden 1024。
- 輸入序列：主視角、指令、latent-action query、可選輔助視角、action query；用 causal mask。
- 動作一律轉成末端執行器（EEF）表示；**不輸入本體感知狀態**（避免過擬合軌跡、改善空間泛化）；僅 RGB，256×256。

### Physical-Time 對齊（C.3、C.4）
- 每個分支用原生頻率 `h_b`，action chunk 固定為物理時間 τ，離散長度 `H_b = round(τ h_b)`。
- 每個 action token 加上依實際時間 `t_{b,i} = i / h_b` 計算的 sinusoidal 編碼。
- 控制實驗：把 LIBERO 20 Hz 降採樣成 10/5 Hz 混合訓練；沒有時間編碼會明顯掉分，加上後幾乎回到純 20 Hz 的上限。

![Fig.7 混合頻率訓練](figs/LaWAM/fig7.png)

### 訓練超參數（C.5）
- **LaWM**：16×H100、100k steps、AdamW lr 3e-4、wd 1e-2、batch 1024、β = 1e-5；物理時間 horizon：機器人遙操作 1.2 s、人類影片 0.4 s。
- **LaWAM 預訓練**：64×H100、200k steps、batch 1024；action expert lr 1e-4，其他 3e-5。
- 推論 10 步去噪；延遲為 A100 上 1,000 次預測平均。

![Fig.8 LIBERO 完整軌跡可視化](figs/LaWAM/fig8.png)

*圖 8：LIBERO 上 LaWAM 執行與潛空間 rollout 的質性範例。*

---

## 個人筆記

- **核心洞見**：LAM 的 decoder「本來就是」一個以 latent action 為條件的世界模型，不該訓練完就丟。
- 與 **LiLa-WAM** 對照：兩者都在 DINOv3 特徵空間做未來預測，但 LaWAM 是 **兩階段**（先 LaWM 再整合進 VLA）、需要大量 GPU；LiLa-WAM 主打 **單階段端到端、單張 24GB GPU**。
- 與 **LeWorldModel** 對照：LeWM 是自己從像素學 encoder（JEPA + SIGReg），LaWAM 用凍結 DINOv3；兩者都避免像素重建。
