# 題目嚴格評估與新研究方向

> **最新版本以線上筆記「Adapt-or-Alarm 研究題目筆記」與 `wam-research/program.md` 為準。** 第二輪審視（2026-11-22）修正了本文件的幾處錯誤：RoboTwin Randomized 對 LiLa-WAM 是分佈內資料，不能當良性偏移；H1 改寫成兩個相反效應的淨值；新增停損 0；所有停損判定都要有 95% CI；加入 ActProbe（TCE）當跨訊號閘門與 baseline；Frozen-Monitor 的額外成本約 0.2B forward，不是兩倍。

> 日期：2026-11-22。文獻查證是根據網路搜尋得到的摘要與片段（約 20 次搜尋），**沒有逐篇讀全文**。下面列出的 arXiv 編號與描述，在動手之前都應該打開原文確認。WAM 領域每個月都有新論文，投稿或報告前要再查一次。

## 結論先講

1. **原本 research_topics.md 的五個題目，基本上都已經有人做過**，而且多半是 2026 年 6～11 月的預印本。推薦的題目 A（foresight 誤差當失敗預警）至少撞到 6 篇以上。
2. 只用 LiLa-WAM **確實有泛化問題**，而且是「方法論層級」的問題，不只是實驗數量不夠。
3. 原題目確實**缺乏演算法設計**，本質上是量測研究。2026 年同類量測研究已經很多，即使以「分析」來看也不新。
4. 建議改走 **Adapt-or-Alarm**：用**同一個 foresight 殘差**同時決定「該適應（測試時訓練）」還是「該警報」。這方面目前沒找到直接做過的論文，而且同時有**新發現**（naive 測試時訓練會讓失敗監控「失明」）和**新演算法**（殘差分解 + 路由）。

---

## 全文查證結果（2026-11-22，五篇最接近的論文）

> 讀的是 arXiv HTML 全文。例外：PATCH 後段、Juno 與 VANE 的附錄只拿到模型摘要，下表標 *（摘要）* 的地方要再對照 PDF 確認。

| 論文 | 與 Adapt-or-Alarm 重疊的部分 | 沒有涵蓋的部分 |
|---|---|---|
| **T³VF**（2605.08215，ICML 2026，Mantis，LIBERO-Plus，**有程式碼**） | 用預測與實際的未來配對做 TTT，只更新 query tokens；用 K=5 次取樣的動作變異數分位數挑選要更新的樣本 | 全文沒出現「failure」；沒有警報、沒有空間分解、沒有防崩塌。收益很小（平均 +0.5～+2.8），作者自己說是 incremental |
| **VANE**（2608.09448，QwenPi，SimplerEnv，沒看到程式碼） | 用 **patch 級**未來 latent（V-JEPA 2）誤差做 TTT；用注意力變化觸發更新，先「影子更新」再用之後的未來證據驗證才提交 | 沒有失敗偵測。**它的 loss 刻意只取注意力最高的 32 個 token**，也就是只在任務相關區域更新，正好和我們「遮掉任務相關區域」的設計相反 |
| **Juno**（2610.09940，Qwen3GR00T + LeWM 式 JEPA） | 用 WM 殘差做 TTT，**而且區分成功與失敗**：世界模型用全部資料（含失敗）更新，策略只用成功資料更新；TTT 的 loss 含 λ·R(c) 正則項 *（摘要說是 SIGReg）* | **離線**、需要成功標籤（論文沒說誰判定成功）；沒有線上警報。作者主張「失敗的後果仍然是有效的動力學監督」，這正是我們假設 H1 要挑戰的前提 |
| **PATCH**（2606.16690，ACT，真實機器人） | patch 級殘差 + action corridor 空間分解，區分良性變化與阻擋；推論時用預測值取代受擾動的 belief | **完全沒有模型更新或 TTT**；預測器是獨立模型，不是策略內部的 foresight。作者把 online calibration 列為未來工作 |
| **SALT**（2610.07946，SmolVLA、GR00T，LIBERO-10） | 用特徵變化當觸發閘門的 TTT；baseline 中「對自己的預測做 self-training」沒有比凍結模型好 | 監督訊號是動作 chunk 的重疊，不是 foresight 殘差；沒有失敗偵測（作者明說閘門「不是精確的擾動偵測器」）；乾淨 episode 的誤觸發率高達 26.5% |

### 結論：核心新穎性成立，但要修正三點
1. **成立的部分**（五篇都沒有）：(a) 用**同一個** foresight 殘差同時做適應與警報；(b) 依空間分解把殘差**路由**到 TTT 或警報；(c) H1 的「TTT 讓監控失明」；(d) 在 TTT loss 裡遮掉任務相關 patch。
2. **要放棄的主張**：「用 foresight 殘差做 TTT」本身不新（T³VF、VANE、Juno 都做了）；SIGReg 用在 TTT 也可能已經出現在 Juno 裡，**不再列為貢獻，只當消融**。備案 B2 取消。
3. **新的論述框架（比原本更強）**：文獻裡有兩個**互相衝突**的設計：
   - Juno 主張失敗資料「是有效的動力學監督」；VANE 只在高注意力區域更新。這兩種做法都能讓預測更準。
   - 但如果殘差同時也是監控訊號，在失敗相關區域把預測修得更準，就是在消除警報訊號。
   
   所以真正的研究問題是 **「動力學準確度 vs. 可監控性（monitorability）的權衡」**。這個權衡目前沒有人量測過。

### 必須加入的「殺手 baseline」
**凍結監控副本**：策略照常做 TTT，但另外保留一份**不更新**的原始模型專門算殘差、負責警報。這個做法很直觀，可能直接讓我們的方法失去意義。預期的失敗模式是：凍結副本在良性偏移下殘差也會上升，所以會**大量誤報**（SALT 的閘門在乾淨資料上就有 26.5% 誤觸發，PATCH 也顯示全域殘差在背景變化時誤報率高達 0.97），而且計算成本是兩倍。實驗要展示三種做法的位置：
- 凍結監控 → 誤報多
- naive TTT 監控 → 失明
- Adapt-or-Alarm → 兩者兼顧

如果凍結副本的誤報其實不嚴重，這個題目的價值會大幅下降。**這是第一週就要驗證的停損點。**

### 第二個模型的選擇（回應 Q1）
~~T³VF / Mantis~~：考量運算資源後**取消**（見下一節）。第二個模型改用 **LeWorldModel**：它是端到端 JEPA，不用凍結的 DINOv3，與 LiLa-WAM 的架構差異夠大，能檢驗泛化，而且 15M 參數、模擬器跑在 CPU，成本很低。T³VF、VANE、Juno 的規則改成在 LiLa-WAM 上**照原論文做法重新實作**，當作 baseline。

---

## 運算資源檢核（依 Workstation.txt）

**實際條件**：meow 有 6 張 GPU（4× RTX 4090、2× RTX 3090，各 24 GB），全系共用。Workstation.txt 裡的 nvidia-smi 快照中，**6 張有 4 張已被佔用 13–21 GB**，實際能用的通常只有 1–2 張。每人每天 24 GPU-hr（以持有 GPU context 的時間計算）、RAM 30 GB；所有 GPU 都快滿時，用量最大的人會被砍。驅動是 580 / CUDA 13，可以跑 LiLa-WAM 要求的 cu128 wheel。

**原本計畫的問題**
| 問題 | 原因 | 修正 |
|---|---|---|
| 閉迴路實驗量太大 | 7 種方法 × 3 種情境 × 3 seeds × 數百個 episode，以每個 episode 60 秒估算超過 250 GPU-hr | 改成**一次蒐集 Frozen 策略的 rollout + 離線重播**。閉迴路只跑 Naive-TTT 與 Adapt-or-Alarm |
| 模擬器渲染佔用 GPU context | 官方 `eval.sh` 預設開 4 個 worker；快照中別人的模擬評測，每個渲染 worker 約 0.9 GB | worker ≤ 2；階段 0 用 `ws-status` 實測多個 context 會不會讓配額倍數消耗 |
| Mantis 做 TTT | VLM 級模型做反傳很可能超過 10 GB VRAM，在共用 GPU 上很容易被砍 | **取消**。第二個模型改用 LeWorldModel（15M，模擬器跑在 CPU） |
| 失敗會浪費整批結果 | 共用 GPU 隨時可能被砍 | 一個 episode 一個檔案，可以續跑 |

**為什麼離線重播在方法上站得住**：Frozen 策略的狀態序列固定，只改變 TTT 規則和監控方式，這是**控制變因的實驗**，正好用來回答 H1「TTT 會不會讓監控失明」。它看不到 TTT 改變動作之後的閉迴路效果，所以保留少量閉迴路確認實驗，並在論文中寫明這個限制。

**總預算 120 GPU-hr**（約佔 3 週可用配額的 1/3），細目見 `wam-research/program.md`。**兩個停損點在花掉約 40 GPU-hr 時就能判定**，即使題目不成立，損失也有限。

---

## Q1：限縮在 LiLa-WAM，會不會有泛化問題？

**會，而且很嚴重。** 嚴格來看有三層：

| 層級 | 問題 | 審稿人會怎麼問 |
|---|---|---|
| 模型 | LiLa-WAM 的設計很特殊：foresight decoder **只在訓練時使用**、凍結 DINOv3、用 VTT 取代語言。觀察到的現象可能只是這些設計造成的 | 「換成 LaWAM（推論時使用子目標）或像素 WAM，結論還成立嗎？」 |
| Checkpoint | 只有一個官方 RoboTwin checkpoint，而且 decoder 權重不一定有釋出 | 「結果是不是剛好來自這個 checkpoint？」 |
| 環境 | 只有 RoboTwin 2.0；LIBERO checkpoint 還沒釋出 | 「單一 benchmark、單一機器人形態」 |

**緩解原則**：方法要定義在**一類模型共有的介面**上，而不是綁在 LiLa-WAM 特有的元件。例如「任何能輸出 patch 級未來特徵預測的 latent WAM」。接著至少在**兩個模型**上驗證。候選的第二個模型如下，checkpoint 狀況都要再確認：
- **WorldAgen**（AAAI 2026）：Hugging Face 上有 LIBERO-10 與 CALVIN checkpoint，本身也有測試時訓練的世界模型 head。
- **T³VF**（ICML 2026，github.com/sangwu99/T3VF）：visual-foresight VLA，有程式碼；它也是最直接的 baseline。
- **LeWorldModel**：可以在幾小時內自己訓練，適合當**可控的機制驗證環境**（例如自己注入擾動，確切知道哪些是良性變化、哪些是失敗）。

---

## Q2：缺乏新演算法，創新度夠嗎？

**不夠。** 原本的題目 A、B、C 本質上都是「把現有訊號拿來量測」。這種研究要成立，必須帶出**會改變做法的新發現**，但這些發現都已經有人發表了（見 Q3）。

一個足夠嚴格的研究至少要有下面其中一種，最好兩種都有：
- **新發現**：揭露一個大家沒注意到、而且會造成實際問題的現象。
- **新方法**：針對這個現象，提出有明確設計理由、可以做消融實驗的演算法。

下面推薦的方向兩種都有。

---

## Q3：文獻查證，原本的題目撞到哪些論文

| 原題目 | 已有的相關工作 | 判定 |
|---|---|---|
| **A** foresight 誤差當失敗預警 | **Foresight**（2606.23085，action-conditioned WM latent + conformal）、**FARM**（2609.11445，凍結 VLA-JEPA 狀態上的 readout）、**PATCH**（2606.16690，patch 級殘差監控）、**FoMo-FD**（2607.27511）、**CheckVLA**（2607.26789）、**ContactGuard**（2608.13438）、**ReAP**（2610.16309）、**JEPA Policy**（2609.09630，把自身預測與實際的落差當風險訊號）、**CureWM**（2610.09134） | ❌ 已被做爛 |
| A 的延伸：用落差觸發重新規劃 | **FFDC**（2605.06222）、**FAVOR**（2610.06280）、**WCD**（2609.02159）、**WISE**（2611.03585）、**CA³C**（2610.07949）、**DREAM-Chunk**（2606.18589） | ❌ |
| **B** WAM 穩健性評測 | **Do WAMs Generalize Better than VLAs?**（2603.22078，LIBERO-Plus 與 RoboTwin 2.0-Plus）、**LIBERO-Plus**（CVPR 2026） | ❌ 已有系統性研究。補充：WAM 對相機視角很弱（LingBot-VA 在相機擾動下只剩 28.9） |
| **C** Counterfactual Consistency | **Auditing WAMs Through Imagined-Future Interventions**（NeurIPS 2026）、**Is the Future Compatible?**（2605.07514）、**BadWAM**（2607.15207）、**Prediction Fidelity ≠ Decision Fidelity**（NeurIPS 2026） | ❌ |
| **D** 最壞動作雜訊訓練移植 | 沒找到直接移植到 WAM 的論文 | ⚠️ 可能還沒人做，但只是 A+B 的組合，創新度低、成本高 |
| **E** 推論時保留或丟棄 foresight | **Fast-WAM**（2603.16666，「WAM 需要測試時想像嗎？」）、**Future Prediction as Training-Only Supervision**（2610.34593）、**Where Predictive Supervision Goes**（2609.36645） | ❌ |

另一個也很擁擠的相關方向，**用未來預測做測試時訓練**：**T³VF**（2605.08215，ICML 2026，用動作變異數過濾）、**VANE**（2608.09448，未來視覺表徵）、**SALT**（2610.07946）、**AdaWorldPolicy**（2602.20057）、**Juno**（2610.09940）、**WAM-TTT**（2607.06988）、**JEPA-TTT**（2610.00722）、**AdaJEPA**（2606.32026）、**Sandwich-Residuals**（2609.21740）。

還有一篇評測面的關鍵論文：**RESCUE**（2610.13516）指出，偵測指標高的監控器，算進誤報與介入成本之後，實際淨效益可能是負的。**之後任何監控研究都應該回報「介入價值」，不能只回報 F1。**

---

## 推薦方向：Adapt-or-Alarm，用同一個 foresight 殘差決定「適應」還是「警報」

### 缺口在哪裡
現在有兩群論文**用同一個訊號做相反的事**：
- **監控派**（Foresight、PATCH、FARM…）：預測與實際的殘差大 → **發警報**。
- **測試時訓練派**（T³VF、VANE、SALT…）：預測與實際的殘差大 → **拿來當 loss 更新模型**，把殘差壓低。

但部署時兩種情況會同時發生：環境有良性偏移（光照、背景），同時任務也可能失敗。兩群人各自假設另一種情況不存在：
- 監控派在良性偏移下會**大量誤報**（FIPER、PATCH、Robot-WATCHDOG 都指出過這點）。
- 測試時訓練派如果在**失敗的轉移**上也做更新，模型會學到「失敗也是正常的動態」，壓低之後失敗時的殘差。也就是說，**測試時訓練會讓監控器失明**。T³VF 用「動作變異數低」來挑選更新的樣本，但動作變異數低不代表沒有失敗（模型可以很自信地失敗）。

在**時間序列與工業故障偵測**領域，「測試時適應會吸收異常、降低偵測能力」已經有人觀察到（2611.23761、2406.06607、2605.10242）。**但在機器人 WAM 的 foresight 測試時訓練裡，沒找到有人量測或處理這個問題。**

### 研究假設
- **H1（新發現）**：在 latent WAM 上做 naive foresight 測試時訓練，在良性偏移下能提高成功率，但會**降低**同一個殘差訊號對失敗的偵測能力（AUROC 下降、偵測變晚）。混合偏移和失敗的情境下最嚴重。
- **H2（新方法）**：把殘差分解成「偏移成分」和「失敗成分」，分別路由到測試時訓練和警報，可以同時保住適應帶來的成功率提升和監控的偵測能力。

### 方法設計（初版）
1. **Patch 級殘差**：`r_t^p = 1 − cos(D(ẑ_{t−Δ})^p, V(o_t)^p)`，其中 D 是 foresight decoder，V 是凍結的 DINOv3。
2. **任務相關權重** `w^p`：來自 action token 對 patch 的注意力。LiLa-WAM 4.4 節顯示 action token 聚焦在夾爪和被操作的物體；也可以參考 PATCH 的 action corridor 設計。
3. **分解**：
   - 偏移分數 = 低相關區域的殘差，而且**在時間上持續、從 episode 一開始就存在**（良性偏移的特徵）。
   - 失敗分數 = 高相關區域的殘差，**扣掉偏移基準之後隨時間上升**。
4. **路由**：
   - 失敗分數超過 conformal 閾值 → 發警報（中止或重新規劃），而且這段轉移**不准**進測試時訓練的 buffer。
   - 其他情況 → 只用**低相關 patch 的殘差**當 loss，更新輕量 adapter（LiLa-WAM 的 Q-Former queries）。高相關 patch 不參與更新，這樣模型就學不到「失敗是正常的」。
5. **防止測試時崩塌**：消融比較 SIGReg（LeWM）、參數錨定（L2 拉回原權重）、不加正則。搜尋結果中**沒找到在機器人策略的線上測試時訓練中使用 SIGReg 的論文**，這可能是次要貢獻。
6. **校準維持**：監控閾值在 source 上校準。要量測適應之後校準是否漂移，必要時做線上重新校準。

### 實驗設計
| 編號 | 內容 | 驗證什麼 |
|---|---|---|
| E0 | 重現 LiLa-WAM 的 RoboTwin Clean 結果，確認 decoder 權重存在 | 前提 |
| E1 | 良性偏移（RoboTwin Randomized、光照、背景）× {不做 TTT、naive TTT}，量測成功率與失敗偵測 AUROC | **H1**。如果沒有觀察到「失明」，就是負面結果，改走備案 B1 |
| E2 | 三種情境（只有偏移、只有失敗、混合）× {不做 TTT、naive TTT、**凍結監控副本**、T³VF 式動作變異數閘門、VANE 式高注意力 focus loss、Juno 式全資料動力學更新、Adapt-or-Alarm} | **H2** |
| E3 | 消融：殘差分解、遮罩 loss、SIGReg、相關權重的來源 | 每個元件的貢獻 |
| E4 | 第二個模型（WorldAgen、T³VF 基底模型或 LeWM 擇一）重做 E1 和 E2 | **Q1 泛化** |
| E5 | RESCUE 式介入價值（算進誤報成本之後的淨成功率） | 實用性 |

**指標**：偏移下的成功率、失敗偵測 AUROC、F1 vs. T-det、良性偏移下的誤報率、適應前後的校準漂移、介入價值。

**成本估計**（推估）：adapter 很小，更新成本可以忽略，主要時間花在 rollout。每個情境 × 方法約 1–3 GPU-hr，E0–E3 總共約 40–80 GPU-hr，大約 4–6 天的配額。E4 看第二個模型的狀況而定。**很適合自動迴圈**：rollout 的設定組合多，而且殘差分解的變體可以用存下來的特徵在 CPU 上離線迭代。

### 風險與停損條件
| 風險 | 停損 / 備案 |
|---|---|
| 官方 checkpoint 沒有 decoder 權重 | 主幹凍結、只補訓 4 層 decoder（便宜）；或直接改用 LeWM 當主要環境 |
| E1 沒有觀察到失明 | 這本身就是有價值的負面結果（「foresight TTT 對監控無害」），轉成 B1 量測研究 |
| 注意力權重當作任務相關性太雜訊 | 改用 PATCH 式 action corridor，或夾爪附近固定半徑的區域 |
| 相關論文全文其實已經處理過這個問題 | **動手前先讀 T³VF、VANE、Juno、PATCH、SALT 全文**（第一週必做） |

---

## 備案

- **B1：只做 H1 的量測研究**。主題是「foresight 測試時訓練會不會讓失敗監控失明」，跨 2–3 個模型、多種偏移。沒有新演算法，但有新發現，成本最低。
- ~~B2：測試時 SIGReg~~：**已取消**。Juno 的 TTT loss 已經包含 SIGReg 式正則項（摘要所述，待確認）。

---

## 參考來源（搜尋結果，未逐篇讀全文）
- [Foresight](https://arxiv.org/html/2606.23085)、[FARM](https://arxiv.org/html/2609.11445)、[PATCH](https://arxiv.org/html/2606.16690)、[FoMo-FD](https://arxiv.org/html/2607.27511)、[CheckVLA](https://arxiv.org/pdf/2607.26789)、[ContactGuard](https://arxiv.org/pdf/2608.13438)、[ReAP](https://arxiv.org/html/2610.16309)、[CureWM](https://arxiv.org/html/2610.09134)、[JEPA Policy](https://arxiv.org/pdf/2609.09630)
- [FFDC](https://arxiv.org/html/2605.06222)、[FAVOR](https://arxiv.org/html/2610.06280)、[WCD](https://arxiv.org/pdf/2609.02159)、[WISE](https://arxiv.org/html/2611.03585)、[CA³C](https://arxiv.org/pdf/2610.07949)、[DREAM-Chunk](https://arxiv.org/pdf/2606.18589)
- [WAM vs VLA Robustness](https://arxiv.org/html/2603.22078v3)、[LIBERO-Plus](https://openaccess.thecvf.com/content/CVPR2026/html/Fei_LIBERO-Plus_A_Progressive_Robustness_Benchmark_for_Visual-Language-Action_Models_CVPR_2026_paper.html)
- [Auditing WAMs](https://neurips.cc/virtual/2026/168151)、[Is the Future Compatible?](https://arxiv.org/abs/2605.07514)、[BadWAM](https://arxiv.org/html/2607.15207)、[Prediction ≠ Decision Fidelity](https://neurips.cc/virtual/2026/166125)、[Completion Aware Guidance](https://www.alphaxiv.org/abs/2610.01559)
- [Fast-WAM](https://arxiv.org/pdf/2603.16666)、[Training-Only Video Supervision](https://arxiv.org/html/2610.34593)、[Where Predictive Supervision Goes](https://arxiv.org/html/2609.36645)
- [T³VF](https://arxiv.org/html/2605.08215)、[VANE](https://arxiv.org/pdf/2608.09448)、[SALT](https://arxiv.org/abs/2610.07946)、[AdaWorldPolicy](https://arxiv.org/html/2602.20057)、[Juno](https://arxiv.org/pdf/2610.09940)、[WAM-TTT](https://arxiv.org/html/2607.06988)、[JEPA-TTT](https://arxiv.org/pdf/2610.00722)、[AdaJEPA](https://arxiv.org/html/2606.32026)、[Sandwich-Residuals](https://arxiv.org/html/2609.21740v1)、[WorldAgen](https://worldagen.github.io/)
- [RESCUE](https://arxiv.org/html/2610.13516)、[Robot-WATCHDOG](https://arxiv.org/pdf/2610.13403)、[TC-LeWM](https://arxiv.org/html/2607.26924)
- 異常偵測領域的「適應吸收異常」：[2611.23761](https://arxiv.org/html/2611.23761)、[2406.06607](https://arxiv.org/pdf/2406.06607)、[2605.10242](https://arxiv.org/html/2605.10242v1)
