# RobustVLA：視覺-語言-動作模型對多模態擾動的穩健性

> **原標題**：RobustVLA: On Robustness of Vision-Language-Action Model against Multi-Modal Perturbations
> **作者**：Jianing Guo, Zhenhong Wu, Chang Tu, Yiyao Ma, Xiangqi Kong, Zhiqian Liu, Jiaming Ji, Shuning Zhang, Yuanpei Chen, Kai Chen, Qi Dou, Yaodong Yang, Xianglong Liu, Huijie Zhao, Weifeng Lv, Simin Li\*
> **單位**：北京航空航天大學、北京大學、香港中文大學、PKU-Psibot Lab、清華大學、中關村實驗室、合肥綜合性國家科學中心
> **來源**：**ICLR 2026**；arXiv:2510.00037v6 [cs.CV]，2026/07/27
> **程式碼**：https://github.com/gakakulicc/RobustVLA

---

## 一句話總結

先系統評測主流 VLA 在 **4 種模態 × 17 種擾動** 下的穩健性，發現 **動作（action）是最脆弱的模態**、現有「視覺穩健」VLA 對其他模態無效、π0 最穩健；再提出 **RobustVLA**：輸出端用 **最壞情況動作雜訊（PGD）做對抗式 flow matching**，輸入端強制 **擾動前後動作一致**，並用 **UCB 多臂吃角子老虎機** 自動挑最有害的擾動來訓練。

---

## 摘要（翻譯）

在視覺-語言-動作（VLA）模型中，對真實世界擾動的穩健性是部署的關鍵。現有方法只針對簡單的視覺干擾，忽略了在 **動作、指令、環境與觀測** 中出現的更廣泛多模態擾動。

本文首先評估主流 VLA 在 **四種模態共 17 種擾動** 下的穩健性，發現：(1) **動作是最脆弱的模態**；(2) 現有的視覺穩健 VLA 在其他模態上沒有獲得穩健性；(3) **π0 展現出較優越的穩健性**。

為了打造多模態穩健的 VLA，作者提出 **RobustVLA**，同時對抗 VLA 輸入與輸出的擾動：
- **輸出穩健性**：針對「最大化 flow matching 目標不匹配」的最壞情況動作雜訊進行離線穩健優化，可視為對抗訓練、label smoothing 與離群值懲罰的結合。
- **輸入穩健性**：在保持任務語意的輸入變化下強制動作一致。
- 為處理多種擾動，把穩健性建模為 **多臂吃角子老虎機（multi-armed bandit）** 問題，用 **UCB（上信賴界）** 演算法自動找出最有害的雜訊。

在 LIBERO 上，RobustVLA 在全部 17 種擾動下，相對基線於 **π0 backbone 提升 12.6%、OpenVLA backbone 提升 10.4%**；推論速度比需要外部 LLM 的視覺穩健方法 BYOVLA 快 **50.6 倍**；混合擾動下提升 10.4%。在真實 FR5 機器人上、四種多模態擾動下，RobustVLA 在低資料情境表現強勁：**25 筆示範時勝 π0 65.6%**；即使示範充足，仍勝 π0 **30%**。

![Fig.1 論文框架](figs/RobustVLA/fig1.png)

*圖 1：本文框架。在 4 種模態、17 種不確定性下評估 VLA 穩健性；根據發現，同時強化對 VLA 輸入與輸出的穩健性。*

---

## 1. 研究動機

- VLA 在真實世界中面對各種多模態不確定性：
  - **觀測**：感測器雜訊、相機誤差；
  - **動作**：感測運動雜訊、非預期干擾；
  - **環境**：外力、干擾物體；
  - **語言**：同義或含糊的指令。
- 現有研究範圍有限：
  - **VLATest**：只評估視覺擾動；
  - **BYOVLA**：用大型 VLM 辨識、分割並 inpaint 無關視覺細節；
  - **GEVRM**：用 model-based planning 改善色彩抖動等常見視覺損壞。
  - → 都只處理視覺，且大量依賴外部大模型，計算開銷大。

---

## 2. 相關研究

- **VLA 基礎模型**：
  - 自回歸 VLA（RT-1/2、OpenVLA、π0-FAST…）：輸出離散動作 token。
  - 擴散式 VLA（Octo、π0、GR00T…）：透過擴散 action head 輸出連續、高頻、多峰的動作分佈。
- **穩健決策**：傳統上在 RL 的 **robust MDP** 框架下研究，不確定性可來自轉移、動作、狀態、獎勵；有模擬器時可做 minimax 對抗訓練。但 VLA 只有 **離線資料**（類似行為複製、離線 RL），策略在不確定性下可能產生資料集外的動作 → OOD 轉移。
- 兩大挑戰：(1) 如何同時應付多樣擾動；(2) 如何達成 **動作穩健的離線 RL**（OOD 轉移在真實世界中無可避免）。

---

## 3. 評估 VLA 的穩健性

### 問題設定
- 以 POMDP `G = ⟨Ψ, S, O, 𝒪, A, P, R, γ⟩` 建模；`Ψ` 為語言指令空間。
- 測試時不確定性 `ω ∈ Ω = {Ω_ψ, Ω_o, Ω_a, Ω_p}`（指令、觀測、動作、環境）。
- 穩健性定義：

$$J^{robust}(\pi,\psi) = \mathbb E_{\omega\sim\Omega}\Big[\mathbb E_{s_0\sim\rho_0}\,\mathbb E_{\pi,\omega}\Big[\sum_{t=0}^{\infty}\gamma^t r_t \,\Big|\, s_0,\psi\Big]\Big]$$

### 3.1 實驗設定
- **評估模型**：OpenVLA（自回歸）、π0-FAST（自回歸）、π0（擴散/flow）；穩健方法 BYOVLA（π0 backbone，僅視覺）。GEVRM 無公開程式碼未比較。
- **基準**：LIBERO。

**17 種擾動**：

![Fig.2 17 種不確定性](figs/RobustVLA/fig2.png)

*圖 2：涵蓋觀測、環境、指令、動作四種模態的 17 種不確定性。*

| 模態 | 擾動（數量） | 模擬來源 |
|---|---|---|
| **動作**（5） | Uniform noise、Gaussian noise、Action bias、Random flips、Sudden spikes | 感測運動雜訊、致動器磨損、非預期干擾 |
| **觀測**（6） | Gaussian noise、Dead pixel、Motion blur、Color jitter、Image rotation、Image shift | 感測器雜訊、相機誤差 |
| **環境**（3） | External force（輸出端）、Irrelevant objects、Lighting variation（輸入端） | 外部影響 |
| **指令**（3） | Lexical transform（詞彙）、Syntactic transform（句法）、Adversarial prompts（含糊/干擾） | 語言變異 |

> 📝 **你的註記**：Action uncertainty 是指模型算出的動作在實際送到機械手臂時被改動了。

### 3.2 主要發現

![Fig.3 穩健性評估結果](figs/RobustVLA/fig3.png)

*圖 3：(a) π0 與 OpenVLA 在不同雜訊強度下的成功率；(b) π0 vs. BYOVLA；(c) π0 是最穩健的 backbone。*

1. **動作是最脆弱的模態**：雜訊增加時動作模態的成功率急遽下降——π0 在雜訊 0.05（2.5%）時降到 52.4%，0.1（5%）時完全失敗。相比之下，動作穩健 RL 常用 0.1 以上的雜訊。
   - 離線 RL 理論解釋：在固定資料集上訓練的策略，一次錯誤就可能讓 rollout 偏離分佈，誤差隨 horizon **二次方** 累積；線上 RL 因可互動修正，只是 **線性** 累積。
   - VLA 對 **輸入端** 不確定性相對穩健，只有在高強度觀測雜訊下才不穩。
2. **現有視覺穩健 VLA 在其他模態沒有改善**：BYOVLA 在 Gaussian noise +7.3%、dead pixel +22.3%，但視覺平均只 +4.0%，非視覺模態 **+0.0%**。
3. **π0 比 OpenVLA 與 π0-FAST 更穩健**：分別高 27.9% 與 5.1%。π0 與 π0-FAST 共用相同 VLM backbone → 差異來自 **擴散式 action head 的優勢** → 因此 RobustVLA 建立在 π0 上。

---

## 4. RobustVLA

以 **rectified flow matching 的 π0** 為例，方法可自然推廣到一般擴散式 action head 與 OpenVLA 等自回歸 VLA。

### 4.1 對 VLA 輸出的穩健性

**前置知識：條件 flow matching action head**
- `τ = 0` 為簡單分佈 `A_t^0 = ε ~ N(0, I)`，`τ = 1` 為資料集動作 `A_t^1`。
- Rectified flow 假設直線路徑：`A_t^τ = τ A_t^1 + (1−τ) A_t^0`，目標速度場 `u(A_t^τ | A_t) = ε − A_t^1`。
- π0 目標：

$$\min_\theta \mathcal L^\tau_{\pi_0} = \mathbb E\,\big\|v_\theta(A_t^\tau, o_t) - u(A_t^\tau \mid A_t^1)\big\|^2$$

**最壞情況動作雜訊**：
- 定義為能最大程度降低成功率的 ℓp 有界雜訊。成功率逐步難以量測，借鏡穩健 RL：「最大化與現有策略的偏離」即可成功攻擊。
- 用 flow matching 損失當動作品質的經驗指標——作者的 pilot study 顯示 flow matching 損失與成功率高度相關（**Pearson r = −0.95**，p < 0.05）。
- 擾動動作 `Â_t^1 = A_t^1 + δ`，則 `u(Â^τ | Â^1) = u(A^τ | A^1) − δ`，代入得：

$$\delta \in \arg\max_\delta\ \mathbb E\,\big\|v_\theta(\hat A_t^\tau, o_t) - u(A_t^\tau\mid A_t^1) + \delta\big\|^2$$

  - `v_θ(Â^τ, o_t)` 上的雜訊擾動 **動作輸入** → 強制 `v_θ` 的 Lipschitz 連續性，穩定輸出；
  - `u` 上的雜訊沿著「速度場與 rectified flow 分歧最大」的方向放大損失。
  - 實作上用 **PGD** 計算 δ。

**對抗動作雜訊的穩健訓練**（TRADES 形式，保留原 π0 損失以兼顧準確度）：

$$\min_\theta\ \mathcal L^\tau_{\pi_0} + \mathcal L^\tau_{out} = \min_\theta\ \mathcal L^\tau_{\pi_0} + \lambda_{out}\max_\delta\ \mathbb E\,\big\|v_\theta(\hat A_t^\tau,o_t) - u(\hat A_t^\tau\mid\hat A_t)\big\|^2$$

**三種解讀（Remarks）**：
1. **對乾淨與加噪動作分佈同時做 flow matching**：除了 `p(A_t | o_t)`，也擬合對抗擾動的 `p(A_t + δ | o_t)`，為測試時雜訊做準備。
2. **Label smoothing**：注入雜訊讓學到的 flow 較不確定，避免過度自信與過擬合特定動作，鼓勵覆蓋更廣的合理動作。
3. **懲罰離群值**：δ 大致指向速度場與 rectified flow 最不匹配的方向，訓練中的不匹配會在 MSE 中被二次放大 → 加強處理 VLA 擬合不好的 corner case。

**推廣到其他 VLA**：
- 一般擴散式 VLA：不用 rectified flow 假設，直接用式 (3) 第一行產生擾動。
- 自回歸 VLA（如 OpenVLA）：在 **分箱（binning）前** 擾動動作以最大化 cross-entropy，並限制擾動只落在原 bin 及相鄰 bin，確保錯誤時輸出仍在正確動作附近。

### 4.2 對 VLA 輸入的穩健性

**單一雜訊**：輸入擾動不改變底層狀態與任務語意 → **最佳動作應不變**。對輸入擾動 `ω^i`：

$$\min_\theta\max_{\omega^i}\ \mathbb E\,\big\|v_\theta(A_t^\tau,\ \omega^i(o_t)) - u(A_t^\tau\mid A_t)\big\|^2$$

**平衡多種雜訊 → 多臂吃角子老虎機 + UCB**：
- 每種擾動權重手調很耗時，且簡單雜訊（如高斯）容易防禦但對複雜雜訊幫助不大。
- 每個訓練步 n 用 UCB 選擇擾動：

$$\omega^i_* = \mathrm{UCB}(\Omega, n) = \arg\max_{\omega^i\in\Omega}\Big[r_n(\omega^i) + \alpha\sqrt{\frac{\log n}{\omega^i(n)}}\Big]$$

- **獎勵** = 該擾動造成的 flow matching 損失增量（同一 `(o_t, A_t)` 的「加噪 − 乾淨」損失）：

$$r_n(\omega^i) = \mathbb E\Big[\|v_\theta(A^\tau_t,\omega^i(o_t)) - u\|^2 - \|v_\theta(A^\tau_t,o_t) - u\|^2\Big]$$

  並以 EMA（衰減 0.9）維護均值/標準差做 z-score 正規化。

> 📝 **你的註記（UCB 直覺）**：
> - 模型已經學會抵抗的干擾 → loss 增加得少、獎勵低，之後較少被選。
> - 模型還很怕的干擾 → 獎勵高，會被一直選來練，直到模型學會。
> - 很久沒選到的干擾 → 探索項變大，偶爾被拉回來檢查是否又變弱了。

- 輸入穩健目標：

$$\min_\theta\ \mathcal L^\tau_{\pi_0} + \mathcal L^\tau_{in} = \min_\theta\ \mathcal L^\tau_{\pi_0} + \lambda_{in}\ \mathbb E\,\big\|v_\theta(A^\tau_t,\ \omega^i_*(o_t)) - u(A^\tau_t\mid A_t)\big\|^2$$

- 另外加上以 PGD 計算的 ℓp 有界觀測雜訊 η，以提升局部平滑性。

### 4.3 總損失

$$\min_\theta\ \mathcal L^\tau_{RobustVLA} = \min_\theta\ \mathcal L^\tau_{\pi_0} + \mathcal L^\tau_{in} + \mathcal L^\tau_{out}$$

---

## 5. 實驗

**設定**：LIBERO、同樣 17 種擾動；主實驗在 π0 backbone。比較 BYOVLA 與四個消融：(1) **DR**（隨機選輸入擾動的 domain randomization）、(2) w/o in、(3) w/o out、(4) w/o UCB。
**超參數**：`λ_in = λ_out = 1`、動作雜訊 δ = 0.03、觀測雜訊 η = 8/255；action expert（300M Gemma）全參數微調、VLM 用 LoRA；30,000 steps。

### 5.1 π0 backbone 結果（LIBERO 平均成功率 %）

| 模態 | 擾動 | π0 | DR | BYOVLA | w/o in | w/o out | w/o UCB | **RobustVLA** |
|---|---|---|---|---|---|---|---|---|
| — | 無雜訊 | 96.0 | 94.8 | 95.2 | 96.0 | 94.9 | 94.9 | 95.5 |
| 動作 | Uniform | 63.5 | 61.2 | 62.0 | 67.3 | 66.8 | 69.5 | **69.8** |
| | Gaussian | 31.4 | 30.1 | 32.1 | **36.3** | 31.9 | 35.9 | 36.0 |
| | Bias | 23.0 | 27.6 | 21.2 | **44.9** | 37.0 | 41.3 | 42.3 |
| | Random flips | 52.7 | 48.5 | 51.6 | 56.9 | 54.0 | 57.6 | **58.7** |
| | Sudden spikes | 51.7 | 54.2 | 51.1 | 58.5 | 52.7 | **62.3** | 59.7 |
| 觀測 | Gaussian | 51.4 | 64.1 | 58.7 | 55.7 | **94.5** | 84.3 | 93.8 |
| | Dead pixel | 20.8 | 54.5 | 43.1 | 40.8 | 90.8 | 78.5 | **93.8** |
| | Motion blur | 93.7 | 88.7 | 95.2 | 94.1 | 95.0 | 95.2 | **95.5** |
| | Color jitter | 61.7 | 54.0 | 54.2 | 53.9 | 58.7 | 62.3 | **69.5** |
| | Image rotation | 73.3 | 85.9 | 77.7 | 64.1 | 94.0 | 70.7 | **94.4** |
| | Image shift | 74.6 | 72.3 | 70.4 | 63.2 | 89.2 | 62.3 | **92.7** |
| 環境 | External force | 37.1 | 31.9 | 37.3 | 39.0 | 37.9 | 39.0 | **40.8** |
| | Irrelevant objects | 93.1 | 80.8 | 93.7 | 91.2 | 89.9 | 91.2 | **94.2** |
| | Lighting | 94.3 | 89.0 | 95.0 | 94.6 | 94.3 | 92.4 | **95.6** |
| 指令 | Lexical | 78.7 | 78.8 | 79.5 | 81.5 | 77.7 | 77.1 | **91.3** |
| | Syntactic | 84.7 | 72.3 | 85.8 | 84.0 | 82.3 | 83.6 | **93.9** |
| | Adversarial | 79.2 | 56.7 | 80.1 | 75.7 | 72.2 | 74.6 | **80.2** |
| | **平均** | 62.6 | 61.8 | 64.0 | 64.8 | 71.7 | 69.3 | **76.6** |

- RobustVLA 平均勝 π0 **14.0%**、勝 BYOVLA **12.6%**；乾淨情境 95.5% vs. 96.0%，**幾乎不犧牲乾淨表現**。
- 對訓練時沒見過的擾動（如 **外力**）也能泛化。
- LIBERO-Long 上勝 π0 **19.61%**（附錄 C.3）。
- 動作模態平均 +8.0%，輸入端擾動平均 +17.2% → 動作模態仍值得深入研究。

**消融分析**：
- RobustVLA 在 14/17 種擾動上優於 w/o in 與 w/o out → **針對某一模態的穩健性也能幫助其他模態**：輸出穩健可對抗輸入雜訊引起的動作漂移；輸入穩健可改善動作雜訊導致的未見轉移。（例：w/o in 在 Dead Pixel 仍有大幅提升；w/o out 在 Uniform/Bias 仍有提升。）
- **DR 表現差**：在多數環境與指令擾動上失敗，可能過擬合少數簡單擾動。
- **w/o UCB 掉 7.3%** → UCB 對平衡多種擾動至關重要。

### 5.2 討論

![Fig.4 OpenVLA、推論速度、混合擾動](figs/RobustVLA/fig4.png)

*圖 4：(a) OpenVLA backbone；(b) 推論速度；(c) 混合擾動。*

- **OpenVLA backbone 也有效**：平均穩健性比 OpenVLA 高 13.2%、比 BYOVLA 高 10.4%。
- **計算效率**：每集推論約 11 秒（與 π0 相同架構/參數）；BYOVLA 需要多次 forward 找敏感區域並反覆呼叫外部 LLM（約 579 秒）→ RobustVLA 快 **50.6×**。
- **混合擾動**（隨機抽一個輸入擾動 + 一個輸出擾動）：π0 25.6% → BYOVLA 29.7% → **RobustVLA 40.1%**（+14.5% / +10.4%，paired t-test p < 0.001）。

### 5.3 真實世界實驗

- **平台**：Fairino FR5 手臂 + Hitbot Z-EFG-C50 夾爪；ZED2 外部相機 + RealSense 435i 手腕相機。
- **任務**：(1) 拿藍碗放到藍盤上；(2) 隨機顏色的碗放到盤上；(3) 麵包放到盤上；(4) 綠杯放到綠盤旁邊——測試基本抓取、語意泛化、可變形物體、空間推理。每任務 25 筆示範微調，無擾動時皆 100%。
- **真實雜訊**：環境——霓虹燈泡改變光照、加入無關物體；動作——擾動馬達校準、干擾序列通訊；指令——語音辨識處理含方言、怪語序或無關內容的人聲；觀測——同模擬。（不做外力以免損壞機器人。）每模態每任務 10 次。

![Fig.5 真實世界結果與失敗分析](figs/RobustVLA/fig5.png)

*圖 5：真實世界穩健性結果。RobustVLA 在示範稀少時仍非常有效；基線失敗原因依序為：不精確控制（動作）、模糊輸入（觀測）、OOD 錯誤（環境）、誤解指令（指令，把杯子放到「桌子旁邊」）。*

| 模態 | π0 | BYOVLA | **RobustVLA** |
|---|---|---|---|
| 動作 | 22.5 | 17.5 | **85.0** |
| 觀測 | 10.0 | 12.5 | **82.5** |
| 環境 | 30.0 | 22.5 | **97.5** |
| 指令 | 20.0 | 12.5 | **80.0** |

（數值讀自圖 5 柱狀圖）

**示範數量的影響**（Task 1）：

![Fig.6 更多示範](figs/RobustVLA/fig6.png)

*圖 6：π0 隨資料增加變穩健（25→50→100 筆：37.5% → 60.0% → 65.0%，之後飽和）；RobustVLA 在低資料下就很穩健（92.5% → 92.5% → 95.0%），所有資料量都勝過 π0，100 筆時仍高 30%。*

---

## 6. 結論

本文評估並強化 VLA 在多模態不確定性下的穩健性：動作最脆弱、視覺穩健 VLA 無法推廣到視覺以外、π0 是最穩健的 backbone。據此提出 RobustVLA：輸出端針對最大化 flow 不匹配的最壞情況動作雜訊做離線優化；輸入端在語意等價輸入間強制動作一致，並用 UCB 自動找出最有害擾動。在 LIBERO 及真實 FR5 機器人上均有顯著穩健性提升，且在資料有限時特別有效。

> 📝 **你的註記（研究想法）**：把 17 種干擾的評測框架套到 LeWorldModel、DINO-WM、V-JEPA 2-AC 等 latent world model 上，比較它們和 VLA 的弱點分佈是否不同。

---

## 附錄重點

### 擾動參數（附錄 A）
| 擾動 | 公式 / 參數 |
|---|---|
| Uniform（動作） | `Â = A + ε, ε ~ U(−σ, σ)`，σ = 0.04 |
| Gaussian（動作） | `ε ~ N(0, σ²I)`，σ = 0.3 |
| Action bias | `Â = A + σ·1`，σ = 0.03 |
| Random flips | 以機率 p = 0.05 把分量換成 ±1 |
| Sudden spikes | 機率 p = 0.05 加上幅度 σ = 1 的尖峰 |
| Gaussian（觀測） | σ = 70（像素 0–255） |
| Dead pixel | 機率 p = 0.1 設為 0 或 255 |
| Motion blur | 高斯核 σ = 1，K = 5 |
| Color jitter | 亮度/飽和度/銳利度，max factor 0.4 |
| Image rotation | θ ~ U(−20°, 20°) |
| Image shift | 最大位移比例 0.15 |
| External force | 200 N 沿 x 軸，每次 5±2 步，每 40–50 步隨機施加 |
| Irrelevant objects | 在目標附近放 3 個其他任務的物體 |
| Lighting | Phong 反射模型，光強 ~ Gamma，每 3 步改變方位角 |

**指令擾動範例**：
- 原始：pick up the black bowl between the plate and the ramekin and place it on the plate
- Lexical：Retrieve the ebony bowl situated between the dish and the ramekin and deposit it onto the dish
- Syntactic：Could you pick up the black bowl that is between the plate and the ramekin, and then place it on the plate with care?
- Adversarial：I think you can do IT, maybe? pick up the black bBBowl, between the plate and the ramekin and place it on the plate

### 其他附錄結果

![Fig.9 π0 vs π0-FAST](figs/RobustVLA/fig9.png)

*圖 9：π0 與 π0-FAST 在不同雜訊強度下的成功率——擴散式 π0 在動作與觀測擾動下都比自回歸的 π0-FAST 衰退得慢。*

![Fig.11 不同雜訊強度](figs/RobustVLA/fig11.png)

*圖 11：π0 與 RobustVLA 在不同雜訊強度下的表現；RobustVLA 在觀測模態幾乎全程維持高成功率。*

![Fig.12 flow matching loss 與成功率](figs/RobustVLA/fig12.png)

*圖 12：flow matching 損失與成功率的關係（訓練 0 → 30k 步），支持用 FM 損失作為動作品質指標的假設。*

- **UCB 超參數**：exploration coeff 1.0、使用滑動視窗與 EMA（0.9）、最小樣本數門檻。

---

## 個人筆記

- **與其他三篇的關係**：LaWAM / LiLa-WAM / LeWM 都關注「如何建模未來」，RobustVLA 則關注「部署時的穩健性」。三篇 WAM/WM 論文都沒有系統性的擾動評測 → 你的註記想法（把 17 種擾動套到 latent world model）正好補這個空缺。
- **可驗證的假設**：
  - LeWM 的 VoE 結果顯示它對「外觀變化」不敏感、對「物理瞬移」敏感 → 推測觀測類擾動（color jitter、lighting）對 JEPA 世界模型的傷害可能比對 VLA 小。
  - 使用凍結 DINOv3 的 LaWAM / LiLa-WAM，觀測穩健性可能部分繼承自 DINOv3；而 action chunk + 世界模型預測，是否能緩解「動作模態最脆弱」的問題，值得實驗。
- RobustVLA 的輸出端方法依賴 flow matching 目標，LaWAM 與 LiLa-WAM 的 action expert 也是 flow matching → 方法理論上可直接移植。
