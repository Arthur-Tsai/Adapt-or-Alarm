# SALT：用剩餘軌跡自監督，讓 VLA 在執行中適應未知視覺干擾

> **原標題**：Adapting Vision-Language-Action Models to Unknown Visual Disruptions During Execution
> **方法名**：SALT（Self-supervised Adaptation from Leftover Trajectories）
> **作者**：Ahin Lee, Jinwoo Seo, Youngsoo Jang, Taesik Gong
> **單位**：UNIST（韓國蔚山科學技術院）
> **來源**：arXiv:2610.07946v1 [cs.RO]（2026/10/06），Preprint

---

## 一句話總結

Action-chunk 策略每次只執行前 E 個動作，剩下的 **leftover**（前一個 chunk 未執行的尾巴）與下一個 chunk 的前綴**涵蓋同一段未來控制區間**——這就是免費、時間對齊的自監督目標。視覺干擾在執行中途出現時，前一個 chunk 是在**干擾前的乾淨觀測**下規劃的，所以用 leftover 監督「干擾後觀測」下的預測，能把策略拉回原本的計畫（**Transition Anchoring**）；之後保留適應後的參數、持續用新的 leftover 更新（**Sequential Correction Propagation**）。只更新 action expert 中 cross-attention key 投影的奇異值縮放（SmolVLA 2,560 個參數），用一個在名目軌跡上校準的特徵變化閘門決定何時開始。LIBERO-10 五種持續性視覺損壞下：SmolVLA 43.9% → **53.2%**、GR00T N1.7 58.7% → **66.0%**；真實機器人任務進度 0.49 → 0.61。

---

## 摘要（翻譯）

機器人執行任務時可能出現視覺干擾，VLA 策略必須在不知道干擾類型或時間的情況下應對。我們提出 SALT，利用**剩餘軌跡**——前一個 action chunk 未執行的部分——作為測試時適應的自監督。由於連續的 chunk 在時間上重疊，leftover 對目前預測的同一段未來控制區間提供了時間對齊的目標。在視覺偏移剛發生時，leftover 能保留損壞前形成的計畫，因此把策略往它更新可以把適應錨定在偏移兩側（Transition Anchoring）。SALT 保留適應後的策略並重新生成目前的 chunk，其 leftover 成為下一次 replan 的目標，把修正沿著執行軌跡往前傳遞（Sequential Correction Propagation）。監督完全來自策略自己的預測，不需要干擾標註、專家動作或目標領域示範；一個只在名目軌跡上校準的輕量適應閘門決定何時開始更新。在 LIBERO-10 上，SALT 在五種持續性視覺損壞下把平均成功率從 43.9% 提升到 53.2%（SmolVLA）、從 58.7% 提升到 66.0%（GR00T N1.7），同時大致保持名目表現。在真實機器人上，數位與實體干擾平均的任務進度從 0.49 提升到 0.61。

![Fig.1 執行中的視覺干擾](figs/SALT/fig1.png)

*圖 1：左：策略在名目觀測下開始執行，中途出現未預期的視覺損壞而改變後續動作預測，導致抓取失敗。右：每個新 chunk 與前一 chunk 對齊 leftover 之間的偏差——名目觀測下很小（灰），第一個損壞的 replan 時突然跳高（紅）。*

---

## 1. 研究動機

- 光照、影像品質、相機可見度的改變會在**任務進行中**擾動觀測，突然改變動作預測。
- 既有 VLA 適應方法依賴**本回合之外**準備的訊號：延遲回饋、學到的進度估計、目標領域示範。干擾類型與時間未知時這些都不可得。
- 研究問題：**VLA 能否只用執行過程中已經產生的資訊，線上適應未知的視覺干擾？**

---

## 2. 相關研究

- **VLA 對視覺偏移的穩健性**：LIBERO-Plus、Colosseum v2；擾動影像訓練、視覺 adapter（StableVLA）、推論時介入 / 還原觀測、目標領域示範適應（Domain Arithmetic）。
- **策略的 TTA**：Tent、SoTTA（熵）、CoTTA、RMT（teacher）、**ActMAD**（激活統計匹配）；VLA 專屬：延遲回饋、進度估計（EVOLVE-VLA）、**T³VF**（預測與實際未來影像）、TTT-VLA（代理任務）、test-time RL。其中幾個需要離散動作 token 或未來影像 head，不適用於 flow-based action expert。
- **重用重疊 chunk**：ACT temporal ensemble、SEAM、**BID**（選與前一 chunk 一致的候選）、RTC、AAC。這些都**不更新參數**；SALT 用重疊來更新策略本身。

---

## 3. 問題設定

- 第 t 次 replan：`A_t = [a_{t,0}, …, a_{t,H−1}] ~ π(·|o_t, s_t, g)`，執行前 E 個；L = H − E。
- **Leftover** `A_t[E:H]` 與下一個 chunk 前綴 `A_{t+1}[0:L]` 涵蓋同一段未來控制區間。
- 回合以名目視覺開始，在未知的 t\* 起變成 `o^shift_t`；指令、本體感覺、機器人與動作空間不變。部署時不知道干擾類型與 t\*，沒有配對的名目觀測、專家動作或偏移領域資料；**允許事先取得少量名目軌跡**。

---

## 4. 方法

![Fig.3 SALT 機制](figs/SALT/fig3.png)

*圖 3：以 H = 6、E = 3、L = 3 示意。(a) Transition Anchoring：在偏移邊界，用最後一個名目觀測規劃出的 chunk 的 leftover 當監督目標，把偏移觀測下的策略拉回偏移前的計畫。(b) Sequential Correction Propagation：之後的目標是前一次 replan 由適應後策略重新生成之 chunk 的 leftover；適應後策略持續往前傳遞。*

### 4.1 Leftover 監督

`Y_t := A_{t−1}[E:H] ∈ R^{L×d}`；`Y_{t,j}` 與目前預測 `a_{t,j}` 指向同一個未來控制步（**時間對齊**）。Y_t 是**規劃**而非已執行的動作，detach 後當目標。

### 4.2 兩個時間角色

- **Transition Anchoring**：`Y_{t*}` 由名目觀測產生，而目前輸入是偏移觀測——視覺條件不同但**時間上沒有錯位**。實測：相對於「同一狀態下用乾淨觀測的預測」，leftover 的 42 步 ℓ2 距離中位數是 **0.643**，偏移觀測下的預測是 **1.294**（1,000 個偏移邊界狀態）。

![Fig.4 leftover 品質](figs/SALT/fig4.png)

*圖 4：偏移邊界處，leftover 比損壞輸入的預測更接近乾淨輸入的預測。*

- **Sequential Correction Propagation**：t > t\* 時目標改由適應後策略在偏移觀測下產生；參數**往前帶**，不重設。Anchoring 播下修正，後續更新在新的軌跡區域局部精修。

### 4.3 線上流程

- **適應閘門**：每次 replan 比較相鄰兩次的視覺 interface token，逐 token cosine 變化 `d_{r,i} = 1 − cos(F_{r−1,i}, F_{r,i})`，以名目資料的 median / MAD 標準化、clip 到 [0, 10] 後平均成 S_r；閾值 = 留一任務交叉擬合下各名目回合最大分數的最大值 × 0.9。**一旦觸發就整個回合保持開啟**。校準用 5 個任務的 20 條名目軌跡。
- **更新目標**（沿用各 backbone 原生 flow-matching，只監督對齊的 L 個位置與有效維度）：

$$\mathcal L(\phi) = \mathbb E_{\tau,\epsilon}\big\|M \odot \big(v_{\theta,\phi}(X_\tau, \tau, o_t, s_t, g) - (\epsilon - \tilde Y_t)\big)\big\|^2_F,\qquad X_\tau = (1-\tau)\tilde Y_t + \tau\epsilon$$

- **可更新參數**：action expert 中 cross-attention **key 投影的奇異值 log 縮放** β（SVF 式）：`W(β) = U diag(σ ⊙ exp(β)) Vᵀ`，`‖β‖∞ ≤ 0.15`。SmolVLA：8 層 2,560 個參數；GR00T N1.7：16 個 DiT block 24,576 個參數。
- 每個啟用的 replan：Adam 5 步（lr 0.06）、8 組噪聲–時間，然後**用更新後的策略重新生成 chunk** 再執行；每回合開始時重設。
- Chunk 設定：SmolVLA H/E/L = 50/8/42；GR00T N1.7 = 16/8/8。

---

## 5. 實驗

### 5.1 模擬：LIBERO-10 + LIBERO-Plus 感測器噪聲

- 五種損壞：motion / Gaussian / zoom / glass blur、fog，**severity 5**，同時套用在 agent-view 與手腕相機（LIBERO-Plus 原本只損壞 agent-view）。
- 每個損壞在乾淨 rollout 的 **30%–70%** 隨機時點開始並持續到結束；每任務 20 個 episode → 每種損壞 200 個。
- 基線：Frozen、**ActMAD**、**BID**（16 個候選 + 弱策略，成本高）、**Self-training**（用當下自己的預測當目標，閘門與更新完全相同）。

| Backbone | 方法 | Clean | Motion | Gaussian | Zoom | Glass | Fog | 平均 |
|---|---|---|---|---|---|---|---|---|
| SmolVLA | Frozen | 71.5 | 63.0 | 25.0 | 29.0 | 56.5 | 46.0 | 43.9 |
| | ActMAD | 74.5 | 60.0 | 29.0 | 31.0 | 54.0 | 48.5 | 44.5 |
| | BID | 69.5 | 63.0 | 27.0 | 32.5 | 57.0 | 50.5 | 46.0 |
| | Self-training | 71.0 | 61.0 | 23.5 | 26.5 | 55.5 | 48.0 | **42.9** |
| | **SALT** | 70.5 | **68.5** | **43.0** | **42.0** | **58.5** | **54.0** | **53.2** |
| GR00T N1.7 | Frozen | 81.5 | 76.5 | 46.0 | 53.0 | 40.0 | 78.0 | 58.7 |
| | ActMAD | 82.0 | 79.0 | 49.5 | 55.0 | 41.5 | 77.0 | 60.4 |
| | BID | 82.0 | 79.5 | 53.0 | 60.0 | 44.0 | 79.0 | 63.1 |
| | Self-training | 82.0 | 77.5 | 41.5 | 52.0 | 32.5 | 80.5 | **56.8** |
| | **SALT** | 82.0 | 78.5 | **55.5** | **63.5** | **54.0** | 78.5 | **66.0** |

- 兩個 backbone 五種損壞全部優於 Frozen，乾淨成功率差距 ≤ 1 點。
- **Self-training（拿自己當下的預測當目標）比 Frozen 還差** → 目標必須是時間對齊、來自偏移前的 leftover。
- 其他 LIBERO suite 平均：SmolVLA 74.3 → 79.4、GR00T 87.6 → 89.8。只損壞 agent-view：SmolVLA 54.0 → 60.4。

### 5.2 真實機器人（SO-101 + SmolVLA）

![Fig.5 真實世界干擾](figs/SALT/fig5.png)

*圖 5：Two Cats in Cups 任務。數位干擾：Gaussian blur、fog；實體干擾：關燈、用網罩蓋住俯視相機。*

![Fig.6 真實世界結果](figs/SALT/fig6.png)

*圖 6：三個多階段任務在四種干擾下的任務進度分數（每格 20 次）。除了 Stack + 關燈（所有方法都失敗）外，SALT 每格最高。*

- 平均任務進度：數位 0.46 → **0.61**、實體 0.51 → **0.62**。

### 5.3 分析

![Fig.7 leftover 目標性質](figs/SALT/fig7.png)

*圖 7：(a) **時間對齊**：leftover 偏移 4 個動作就掉回 Frozen 水準。(b) **目標身分**：其他回合的計畫（43.2）、時間打亂的前一 chunk（41.1）都不如 Frozen；leftover（53.2）接近「乾淨輸入預測」這個不可得的 oracle 目標（56.9）。(c) **偏移時點**：越早發生，可適應的 replan 越多，增益越大（10% 時 +16.5，75% 時 +8.6）。*

**兩個角色的消融（SmolVLA）**

| 變體 | 啟用時更新 | 後續更新 | 保留適應狀態 | 成功率 |
|---|---|---|---|---|
| Frozen | × | × | × | 43.9 |
| 只做一次 | ✓ | × | × | 45.5 |
| 沒有 anchoring | × | ✓ | ✓ | 48.9 |
| 每次 replan 重設 | ✓ | ✓ | × | 45.0 |
| **SALT** | ✓ | ✓ | ✓ | **53.2** |

- 單次更新把到乾淨預測的 ℓ2 距離中位數從 1.786 降到 1.171（Gaussian blur、SmolVLA）。
- 在同一個觀測 o_t 上，更新到 t−3、t−2、t−1 的策略已經縮短距離 → 早先的修正能遷移到**還沒看過**的觀測。

### 5.4 閘門的行為（附錄 Table 10）

| Backbone | **乾淨回合誤觸發** | 提早觸發 | Motion | Gaussian | Zoom | Glass | Fog | 整體偵測 | 平均延遲（replan） |
|---|---|---|---|---|---|---|---|---|---|
| SmolVLA | **26.5%** | 9.0 | 91.0 | 91.0 | 91.0 | 91.0 | 90.5 | 90.9 | 0.13 |
| GR00T N1.7 | 12.5% | 8.0 | 31.5 | 92.0 | 90.5 | 92.0 | 31.0 | 67.4 | 0.74 |

- 名目 replan 中 12.7% 觸發更新、損壞 replan 中 59.3%；每次 replan 都更新（無閘門）的 SmolVLA 為 54.5%，甚至略高於有閘門的 53.2%。
- 延遲：沒更新的 replan 只多 3–9 ms；平均延遲為 Frozen 的 1.5×（名目）/ 2.9×（損壞）；每次都更新是 4.2×；BID 為 24–34×。
- 作者明說：**閘門是部署機制，不是精確的干擾偵測器**。GR00T 上 motion blur 與 fog 只偵測到約 31%。

### 5.5 其他干擾時程（SmolVLA，每次 replan 都更新）

| 時程 | Frozen | SALT |
|---|---|---|
| 暫時性（8 個 replan 後消失） | 57.2 | 64.9 |
| 漸進式（8 個 replan 內線性加強後持續） | 37.6 | 46.0 |
| **從第一個 replan 就損壞** | 32.5 | **32.9**（幾乎無效） |

---

## 6. 結論與限制

**結論**：Action-chunk 執行中的時間重疊是測試時適應被低估的資源；leftover 監督同時扮演跨越偏移邊界的錨點與沿軌跡傳遞修正的角色，不需修改架構即可用於任何 action-chunk backbone。

**限制（作者自述）**：
1. 方法的好壞取決於 leftover；**干擾從回合一開始就存在時沒有名目計畫可學**。
2. **改變計畫本身的干擾（物體被移動、目標改變）無法修正**。
3. 閘門只讀相鄰 replan 的變化，會漏掉漸進式偏移；也沒有「干擾消失後停止」的機制。
4. 更新時要付梯度步與重新生成 chunk 的成本。

---

## 個人筆記

- **監督訊號是動作空間，不是 foresight**：SALT 的目標是動作 chunk 的重疊，和我們的 foresight 殘差沒有直接重疊；但它提供兩個重要對照：
  1. **Self-training（自己的預測當目標）比不適應還差** → 「對自己的預測做 TTT」並不自動有用，跟我們擔心 naive TTT 有害的方向一致。
  2. **閘門在乾淨回合誤觸發 26.5%**（SmolVLA）→ 單純用「特徵變化」當觸發器，在名目條件下也很吵。這可以當作 Frozen-Monitor 誤報率的參考量級。
- **SALT 的核心假設是「偏移前的計畫是對的」**——它把「回到干擾前的計畫」當正確答案。若失敗是因為**環境真的變了**（物體被撞走、PATCH 的 C4 情境），這個假設就錯了，而 SALT 會把策略**拉向一個已經無效的計畫**，而且沒有任何警報。這正是「該適應」vs.「該警報」需要分流的例子，報告裡可以直接引用作者自述的限制 2。
- 它的閘門在 replan 層級、只觸發一次就整回合開啟，**沒有釋放機制**；PATCH 有 latch + release，VANE 有驗證後 commit / rollback。三種「何時更新」的設計可以放在同一張表裡比較。
- 可借用的實作細節：SVF 式只調奇異值 + `‖β‖∞` 上界 → 天然限制漂移量，比 L2 錨定更容易控制；每回合重設。我們的 LiLa-WAM adapter 也可以考慮這種參數化。
- 評估設計值得學：所有方法共用初始狀態與偏移邊界、配對的 exact binomial 檢定、偏移時點掃描與 95% CI。
