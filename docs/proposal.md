> 本檔由 `ABCD_Comparison_Proposal.docx` 自動轉換，供 Claude 與組員閱讀。**以 docx 為正式版本**；修改 docx 後請重新轉換（見 CLAUDE.md）。

**Adapt or Alarm? **
**在 World Action Model 中比較四種兼顧 Test-Time Adaptation 與 Failure Monitoring 的原則**

Adapt or Alarm? Four Principles for Sharing One Foresight Residual in World Action Models

多模態人工智慧 期末專題提案

## Abstract

World action model（WAM）在輸出機器人動作的同時，也會預測動作執行後的未來觀測；預測與實際觀測之間的差距，本研究稱為 **foresight residual**。這個訊號近期被兩類研究以相反的方式使用：failure monitoring 把 residual 升高視為失敗警報，test-time training（TTT）則把 residual 當作 loss、在部署期間持續把它壓低。當兩種用途並存時，模型可能把失敗也當成新環境學進去，使警報失靈，我們稱為 **monitor blinding**。時間序列預測領域最近已觀察到類似現象 [18]：適應後的模型會吸收持續的變化，而凍結模型的 residual 仍保持升高；但該研究試過的 gate 類補救方法都沒有成功，也沒有測試其他解法。

本專題在機器人 WAM 上回答三個問題：(1) naive TTT 是否會讓 failure monitor 失明；(2) 有哪些原則能兼顧適應與監控，各在什麼條件下有效；(3) 這些原則要付出多少適應效益的代價。我們把可能的解法整理成四個單一原則：**A 角色分離**（凍結副本負責監控）、**B 依時間分**（慢變的部分適應、快變的部分警報）、**C 依結果分**（只學已確認的誤報）、**D 依空間分**（只在遠離任務區域的位置學習）。實驗以 LiLa-WAM 官方 RoboTwin 2.0 checkpoint 為主要平台、LeWorldModel 為第二平台，以 offline replay 在相同的 episode 串流上比較監控表現，再以 closed-loop 實驗量測成功率。本研究的貢獻是第一個在機器人 WAM 上系統性比較「學習與監控共用訊號」解法的實證研究，而非提出單一的新方法。

## 1. Introduction

### 1.1 Background

機器人操作 policy 正從反應式的 vision-language-action（VLA）模型，發展為會預測未來的 world action model [3]。如 Figure 1，VLA 只輸出動作，world model 只預測觀測，WAM 則同時建模 p(o′, a | o, l)。近期的 latent WAM 在凍結的視覺 foundation model（如 DINOv3 [5]）特徵空間中預測未來，例如 LaWAM [2] 與 LiLa-WAM [1]。LiLa-WAM 只有 0.5B 參數、可在單張 24 GB GPU 上訓練，在 RoboTwin 2.0 [6] 的 50 個任務上達到 90.48% 平均成功率，而且它的 foresight decoder 會輸出 20 × 15 共 300 個 patch 的未來特徵。

![](figures/image1.png)

*Figure 1. VLA、WAM 與 world model 的比較。圖取自 WAM survey [3]。*

### 1.2 Motivation：一個訊號、兩種相反的用途

動作執行後，比較預測的未來特徵與實際觀測，就得到 foresight residual。直觀而言，這就像騎車轉彎前預期看到便利商店，轉過去卻看到工地圍籬時的違和感。如 Figure 2，近期研究以兩種相反的方式使用它：

- **Failure monitoring**：residual 升高就發出失敗警報，例如 Foresight [15]、PATCH [14]、FARM [16]。這需要 residual 對異常**保持敏感**。

- **Test-time training**：把 residual 當作 self-supervised loss，在部署期間更新模型以適應新環境，例如 T³VF [10]、VANE [11]、Juno [12]。這類方法的目標正是**把 residual 壓低**。

![](figures/image2.png)

*Figure 2. 同一個 foresight residual 同時被 monitoring 與 TTT 使用：前者需要它保持敏感，後者的目標是把它壓低。*

部署時，不影響任務的環境變化（benign shift，例如燈光變暗、桌布換色）與真正的任務失敗（夾爪沒夾到、物體掉落）往往同時發生，而 residual 只說明「差距很大」，不說明差距的來源。只做 monitoring，會在 benign shift 下大量誤報；PATCH 的實驗中，全域 residual 在暫時遮擋下的 false positive rate 達 0.97 [14]。只做 TTT 且不加區分，則會連失敗一起學習；Juno 甚至刻意以包含失敗的資料更新世界模型 [12]。

**TTT 與 monitoring 的目的不同。**這裡需要先釐清：TTT 的目的不是偵測失敗，而是讓模型適應新環境、把動作做好；偵測失敗是 monitoring 的工作。兩者只是剛好使用同一個 residual：TTT 把它當作訓練的 loss，目標是**把它壓低**；monitoring 把它當作警報訊號，需要它在失敗時**保持升高**。以燈光變暗為例：原始模型沒看過這種光線，對畫面的理解可能出錯，使動作變差；TTT 以 residual 更新 adapter（影像進入 action expert 的唯一入口），讓模型重新「看懂」變暗後的畫面，成功率因而可能回升。但同樣的更新若發生在失敗的片段上，失敗造成的 residual 也會被壓低，警報因此失靈。

此外，「TTT 能改善動作」本身是一個假設。TTT 的 loss 是 foresight 預測誤差，並非直接以動作好壞為目標，而是寄望「預測變準 → 表徵變好 → 動作變好」。現有證據有限：Juno 在真實機器人加入 Gaussian 雜訊時，成功率從 40% 提升到 65% [12]；T³VF 在 LIBERO-Plus 上的平均成功率提升 0.5 至 2.8 個百分點 [10]。本研究以 RQ3 在 LiLa-WAM 上量測這個效益。

**名詞說明。**本文的 foresight residual 與 monitor blinding 皆為本研究的命名，在我們閱讀的文獻中未見這兩個詞。Foresight 沿用 LiLa-WAM [1] 的 foresight token 與 Foresight [15] 的用語；residual 則是監控文獻中「預測與觀測之差」的通用說法，PATCH [14] 稱為 innovation。Monitor blinding 所描述的現象已由 Han et al. [18] 觀察到（1.3 節）：adapter 會吸收持續的變化，使自己的監控看不見；他們沒有為這個現象命名，本研究以此名稱指稱它，並在機器人 WAM 上量測。

### 1.3 已有的證據：時間序列領域的前例

Han et al. [18] 研究的是時間序列預測中的「自我監控適應」（self-monitored adaptation，Figure 3）。他們把一個會線上學習的 adapter（block Kalman filter，為每個預測步長學一組斜率與截距）接在凍結的時間序列 foundation model（TiRex、Chronos-2、TimesFM 2.5）之後，在 ETTh2、weather、electricity 等五個公開資料串流上，每當新的真實值揭露，就以預測誤差更新 adapter。同一份預測誤差也被送進一個 conformal 監控器；一旦監控器判定誤差變得異常，就觸發保護措施，例如重設共變異數、暫時加快學習。也就是說，adapter 的學習訊號與監控訊號來自同一份回饋，與本研究中 TTT 與 failure monitoring 共用 foresight residual 的情況相同。

![](figures/image3.png)

*Figure 3. 自我監控的適應系統：adapter 的預測與監控共用同一份標籤回饋。圖取自 Han et al. [18]。*

**什麼是 conformal 監控。**Conformal 監控的直覺是「以過去當作正常的參考，判斷現在有多不尋常」。每一步先把預測誤差換算成一個異常分數 sₜ，再與最近一段時間（他們使用最近 250 個）的分數比較，得到 conformal p-value：pₜ 約等於過去分數中比 sₜ 更大的比例。若一切正常，sₜ 只是這些分數中隨機的一個，pₜ 會在 0 到 1 之間均勻分佈；若 sₜ 持續比過去大，pₜ 就會持續偏小。監控器再把一連串的 p 值累積成一筆「賭金」（conformal test martingale）：p 值偏小時賭金倍增，一旦超過 1/α 就發出警報。這個設計最吸引人的是它的統計保證：只要分數序列是可交換的（exchangeable，即在正常情況下打亂分數的先後順序不會改變其分佈），Ville 不等式保證在整個部署期間任何時刻誤報的機率都不超過 α，不需要像固定閾值那樣憑經驗調整。本研究採用的是較簡單的 split conformal 版本（3.1 節）：以保留的成功 episode 的分數作為「正常」的參考、取其分位數作為閾值；它的保證同樣建立在可交換性上。

**發現一：保證的前提不成立。**在自我監控的系統中，這個保證失效了。每次預測未來 96 步時，相鄰兩次預測的目標有 95 步重疊，連續的分數因而高度相關，不再可交換；adapter 線上估計自己的雜訊尺度，也會造成同樣的問題。結果是在完全沒有異常的乾淨資料上，所有 135 次執行都至少誤報一次。在一個控制實驗中，只要讓重疊的標籤被重複使用，越過警報門檻的比例就從 60 次中 2–3 次升高到 58–59 次。改用不具統計保證的固定閾值（fixed cutoff）也沒有解決問題：名目誤報率為 0.1%，實際觸發比例的中位數卻是 34%。

**發現二：adapter 會吸收變化，讓自己的監控看不見。**這是與本研究最直接相關的結果。在資料中注入持續性的變化後，以凍結 backbone 的 residual 監控，960 步內 45 次實驗中有 28 次發出警報；以 adapter 自己的 residual 監控則是 0 次（沒有注入變化的對照組也是 0 次）。凍結模型的分數到第 2,000 步仍維持在基準的 14–17 倍，adapter 卻在一個預測步長（96 步）內就把變化吸收掉。換言之，adapter 學得越快，自己的監控就越看不見變化。他們沒有為這個現象命名，本研究稱之為 monitor blinding。

**發現三：以警報控制更新的補救方法都不成功。**他們測試了多種 gate 設計，包括警報後重設、加大學習速度、覆寫遺忘因子，以及限制回應幅度等，在事先設定的成功標準下都沒有全面通過：有的在乾淨資料上動作過於頻繁，有的在持續的資料污染下仍然失敗。此外，在實際部署可取得的回饋方式下，adapter 在 30 個「backbone × 資料串流」組合中有 29 個輸給凍結的 backbone。作者的結論是：監控器不能被當成隨插即用的保護機制，它的統計假設與觸發的動作，都必須在完整的適應系統中驗證。

**對本研究的啟示。**這項研究提供了 monitor blinding 確實存在的證據，也直接影響我們的設計：(1) 凍結模型保留了最清楚的訊號，因此以凍結副本監控的原則 A 是最強的對手；(2) 重疊的預測窗口會破壞逐步計算的保證，而 LiLa-WAM 的 foresight 預測窗口同樣互相重疊，因此我們改在 episode 層級校準閾值（3.1 節）；(3) gate 類方法已有失敗的前例，因此依時間分的原則 B 風險最高。然而，它只在時間序列預測上、以單一 adapter 量測，沒有涉及機器人、closed-loop 控制或真實的任務失敗，也沒有測試「凍結監控副本」或「依結果篩選學習資料」等解法。這正是本研究要補上的部分。

### 1.4 Research Questions and Hypotheses

本研究回答三個研究問題：

- **RQ1：在機器人 WAM 上，naive TTT 是否會讓 failure monitor 失明？**我們預期 TTT 有兩個方向相反的效應（Figure 4）：吸收 benign shift 後背景 residual 下降，失敗因而更明顯（**SNR gain**）；但在失敗片段上學習，也會壓低失敗本身的 residual（**failure absorption**）。H1 主張在 shift 與失敗同時存在時，後者較大，淨效果是失敗偵測 AUROC 下降。

- **RQ2：四種原則中，哪一種能在什麼情境下維持監控能力？**四種原則各自依賴不同的假設（第 3 章），我們預期沒有一種原則在所有情境都最好，而是各有適用條件。

- **RQ3：這些原則要付出多少適應效益？**能維持監控的原則，可能因為學得比較少，而使成功率的提升較小。我們在 closed-loop 中量測這個代價。

![](figures/image4.png)

*Figure 4. RQ1 的兩個相反效應。本研究分別量測 (a) 與 (b)，因此無論淨效果方向為何，都能得到可解讀的結果。*

### 1.5 Contributions

- 在機器人 WAM、closed-loop 與真實任務失敗的情境中，首次量測 monitor blinding，並分別報告 SNR gain 與 failure absorption 的大小。

- 把「學習與監控共用訊號」的解法整理成四個單一原則，並在相同資料上公平比較，每個原則的效果都可以直接歸因。

- 測試前例 [18] 沒有測試的兩種解法：凍結監控副本（A），以及以任務成敗確認誤報後才學習（C）。

- 提出以 episode 串流評估、episode 層級 conformal 校準、以及 replay 與 closed-loop 一致性檢查的評估協定。

## 2. Related Work

### 2.1 World Action Models

WAM survey [3] 將現有方法分為 cascaded 與 joint 兩類，並在 open challenge #7 指出：WAM 若對錯誤的未來過度自信，後果比反應式 VLA 更嚴重，應將未來預測的不確定性納入安全監控。LaWAM [2] 在 DINOv3 特徵空間預測 subgoal；LiLa-WAM [1] 以凍結的 DINOv3 搭配單一 DiT stream 同時預測未來 latent 與動作；LeWorldModel [4] 以 SIGReg 從像素端到端訓練 JEPA 世界模型。

### 2.2 Runtime Failure Monitoring

Foresight [15]、FARM [16] 以世界模型的預測狀態偵測失敗；PATCH [14] 以 patch-level residual 搭配 action corridor 區分無害變化與真正的阻擋，並以 belief memory 避免持續存在的異常被當成新的正常背景；ActProbe [7] 只用相鄰 action chunk 的時間一致性誤差（TCE）；FIPER [8] 結合觀測 OOD 與動作不確定性，並以 conformal prediction 校準閾值。RESCUE [17] 指出，計入誤報與介入成本後，偵測指標好的 monitor 淨效益可能為負。這些方法都假設模型在部署時不更新。

### 2.3 Test-Time Training for Robot Policies

T³VF [10] 以預測與實際的未來影像做 TTT，依動作變異數挑選更新樣本；VANE [11] 以 patch-level 未來表徵誤差做 TTT，只在 attention 最高的 token 上計算 loss；Juno [12] 以全部資料（含失敗）更新世界模型、只以成功資料更新 policy；SALT [13] 以前一個 chunk 未執行的動作作為自監督目標。這些方法都以 closed-loop 成功率評估，都沒有考慮 residual 同時被用於監控。

### 2.4 Adaptation 與 Monitoring 的交互作用

**自我監控的適應。**Han et al. [18] 是與本研究最接近的前例（1.3 節）。他們也證明，預測窗口互相重疊時，逐步計算的 conformal 保證會失效，因為重疊的標籤會破壞分數的可交換性。Schirmer et al. [19] 則以 sequential testing 監控 TTA 是否讓分類風險上升，使用適應後模型的不確定性作為代理，並指出監控依賴模型自己的輸出，可能在模型失效時變得不可靠。

**只用部分樣本適應。**在影像分類中，open-set TTA 會先排除 OOD 樣本再適應，例如 STAMP [24]。CANDI [20] 在時間序列異常偵測中提出 False Positive Mining（Figure 5）：先在只含正常資料的驗證集上找出「正常卻被判為異常」的樣本當作參考；測試時，若某個被判為異常的樣本在 latent space 上接近這些參考，就推定為誤報並拿來適應。CANDI 只用不到 2% 的測試資料，就讓 AUROC 提升 14%。另有研究指出，在異常偵測中只用「看起來正常」的樣本做適應，並不保證偵測能力提升 [25]，顯示挑選適應樣本的方式比是否適應更關鍵。

![](figures/image5.png)

*Figure 5. CANDI 的架構：以驗證集上的誤報作為參考，只挑出可能是誤報的測試樣本來適應。圖取自 CANDI [20]。*

**分佈變化下的校準與漂移偵測。**Adaptive Conformal Inference（ACI）[21] 以 αₜ₊₁ = αₜ + γ(α − errₜ) 線上調整閾值，在不假設可交換性的情況下保證長期的覆蓋率；AdaptNC [22] 進一步在機器人預測問題中同時調整 nonconformity score。Concept drift 研究 [23] 則把「資料分佈的持續改變」與「偏離正常的異常」視為兩件需要分開處理的事。

### 2.5 本研究的定位

*Table 1. 本研究與最相關工作的比較*

| Work | 適應 | 監控 | 研究兩者交互 | 領域 |
|---|---|---|---|---|
| Foresight [15]、PATCH [14]、FIPER [8] | 否 | 是 | 否 | 機器人 |
| T³VF [10]、VANE [11]、Juno [12]、SALT [13] | 是 | 否 | 否 | 機器人 |
| Han et al. [18] | 是 | 是 | 是（量測 + gate 類解法，皆失敗） | 時間序列預測 |
| Schirmer et al. [19] | 是 | 是（監控 TTA 的風險） | 部分 | 影像分類 |
| CANDI [20] | 是（篩選樣本） | 是（偵測器本身） | 是 | 時間序列異常偵測 |
| 本研究 | 是 | 是 | 是（量測 + 四種原則比較） | 機器人 WAM |

## 3. Four Principles

四種原則的共同目標，是決定「**哪些 residual 可以拿來學、哪些要拿來警報**」。它們的差別在於做決定所依據的資訊：A 依模型結構、B 依時間、C 依任務結果、D 依空間位置（Figure 6）。每個原則都只有一條規則，以便直接歸因。

![](figures/image6.png)

*Figure 6. 四種單一原則與各自依賴的假設。*

### 3.1 Common Setup

**基礎模型。**主要平台為 LiLa-WAM [1]（Lightweight Latent World Action Model，Figure 7）。它只有 0.5B 參數、可在單張 24 GB GPU 上訓練，在 RoboTwin 2.0 [6] 的 50 個任務上達到 90.48% 的平均成功率。如 Figure 7，它由左到右分為四個部分：

**(1) 影像編碼。**凍結的 DINOv3 ViT-L/16 [5] 擷取目前畫面在倒數第 12、8、4 層的特徵，經 Feature Fusion 融合為影像表徵。

**(2) Adapter。**64 個可學習的 query token 以 attention 從數百個 patch 特徵中擷取資訊，壓縮成 64 個 token。Adapter 是影像資訊進入動作模型的唯一入口。

**(3) Foresight-Aware Action Expert。**12 層 DiT，在同一個 token 序列中同時處理 query token、compact latent reasoning token（圖中的 foresight token）、VTT token 與 action token，以 flow matching 生成 32 步的動作 chunk。Action token 與 reasoning token 在同一個 stream 中互相 attend，因此動作是在參考模型自己對未來的預測下生成的，這就是「foresight-aware」的含義。

**(4) Foresight decoder（僅訓練時使用）。**4 層的 decoder 把 reasoning token 解碼為 Δ = 32 步後、DINOv3 倒數第 4 層的 20 × 15 = 300 個 patch 特徵，並與真實未來畫面的 DINOv3 特徵計算 cosine loss。這個輔助監督迫使 reasoning token 編碼未來的資訊；推論時原本不需要 decoder。

![](figures/image7.png)

*Figure 7. LiLa-WAM 架構。Foresight decoder 原本只在訓練時使用，本研究在推論時保留它以取得 residual。圖取自 LiLa-WAM [1]。*

**與一般 WAM 的差異。**WAM survey [3] 將現有方法分為 cascaded 與 joint 兩類。多數方法直接在像素空間生成未來影像或影片，常以大型影片擴散模型為骨幹，推論時必須實際「想像」出未來畫面，成本很高；cascaded 方法還要再以 inverse dynamics 從生成的影片推出動作。LiLa-WAM 有三點不同：(1) 在凍結的 DINOv3 特徵空間而非像素空間預測未來；(2) 未來資訊壓縮在少量 reasoning token 中，與動作在同一個 DiT stream 內聯合建模，decoder 只在訓練時提供監督，因此推論成本接近一般的 VLA；(3) 預測的是 patch 層級的特徵，而不是整張影像或單一的全域向量（如 LeWorldModel [4]）。LaWAM [2] 同樣在 DINOv3 特徵空間預測，但預測的是 subgoal，而 LiLa-WAM 把未來預測與動作生成放在單一 DiT stream 中。

**Foresight-Aware Action Expert 與 foresight residual 的關係。**本研究的 foresight residual，量測的正是這個 expert 內部的「預見」有多不準。推論時我們保留原本只用於訓練的 decoder，把 reasoning token 解碼成預測的未來 patch 特徵，再與實際觀測的 DINOv3 特徵比較（式 (1)）。換言之，residual 就是訓練時的 cosine loss 在部署時的對應量。Residual 升高代表 expert 對世界的預期錯了，原因可能是 benign shift，也可能是任務失敗。這也是 TTT 與 monitoring 衝突的根源：TTT 更新 adapter 後，同一個 expert 的預見與動作會一起改變；若它的預見被訓練成「習慣」失敗後的畫面，residual 就不再升高。

**為何適合本研究。**(1) Residual 是現成的：訓練目標本身就是預測與實際未來特徵的差距，不需另外設計監控指標；我們已在工作站確認官方 checkpoint 保留了 foresight decoder 的權重（79 個 tensor、38.8M 參數）。(2) TTT 的 loss 很自然：以 residual 作為 TTT loss，等於在部署時延續預訓練的同一個目標。(3) 比較的基準不會漂移：residual 的目標 V(o) 由凍結的 DINOv3 計算，TTT 只更新 adapter，標準答案不會隨適應而改變或崩壞。(4) Patch 層級的預測讓原則 D 的空間分解成為可能。(5) Adapter 是乾淨且低成本的介入點：只更新它，就同時影響模型「怎麼看」與「怎麼動」。因此所有原則都只更新 adapter 的 query，DINOv3 與 DiT 保持凍結。需注意的是，LiLa-WAM 的預見可能主要由畫面決定、對動作的依賴有限（4.7 節），這是 G0 停損點要先檢驗的風險。

**Residual 的定義。**LiLa-WAM 每 16 步 replan 一次，每次預測 32 步動作、只執行前 16 步，因此第 k − 2 次 replan 的預測要到第 k 次 replan 才能與實際觀測比較。但預測時假設的 32 步動作中，後 16 步已被第 k − 1 次 replan 的新計畫取代。為避免這種「換計畫」的誤差被誤認為異常，我們把**實際執行的動作序列**（第 k − 2 個 chunk 的前 16 步，接上第 k − 1 個 chunk 的前 16 步）代入模型，以 flow time t = 1 重新做一次前向傳播得到預測 ŷ，再與實際觀測比較：

rkp = 1 − cos( ŷkp , V(ok)p ),      rk = (1/P) Σp rkp    (1)

其中 V 為凍結的 DINOv3、p 為 patch、P = 300。除了 D 以外，警報分數都使用所有 patch 的平均 rₖ。

**警報閾值與校準。**由於相鄰的 residual 預測窗口互相重疊，

逐步計算的 conformal 保證不成立 [18]。因此我們採用 **episode 層級**的 split conformal calibration [26]：在保留的 Clean 成功 episode 上，取每個 episode 的最大警報分數，以其 95% 分位數作為閾值，使成功 episode 被誤報的比例有上界。不同 episode 之間互相獨立，這個保證仍然成立。

**Episode 串流。**部署是連續的：機器人會一個接一個地執行 episode。因此所有方法都在相同順序的 episode 串流上評估，adapter 的參數在串流中**持續保留、不在每個 episode 開始時重置**，只在串流開始時回到原始權重。這是為了讓需要跨 episode 學習的 A2 與 C 能與其他原則公平比較；「每個 episode 重置」則作為 ablation。

### 3.2 參考點：No-TTT 與 Naive-TTT

- **No-TTT**：不做任何更新，警報分數為原始模型的 residual。代表「只監控」。

- **Naive-TTT**：每次 replan 都以 residual 作為 loss 更新 adapter，所有 patch、所有片段都拿來學；警報分數為適應後模型的 residual。代表「不加區分地兩者都做」，用來量測 RQ1。

### 3.3 Principle A：角色分離（Separate the roles）

**原則：**學習與監控使用不同的模型。Policy 照 Naive-TTT 的方式適應；另外保留一份**凍結的原始模型**，只用它的 residual 判斷是否警報。由於監控模型從不更新，從結構上就不可能失明。前例 [18] 顯示凍結模型的 residual 保留了最清楚的變化訊號，因此 A 是最直接、也最難超越的對手。示意圖見 Figure 8。

![](figures/principle_A.png)

*Figure 8. 原則 A 示意圖。左：policy 以適應後的模型產生動作，凍結副本代入實際執行的動作計算 residual 並發出警報。右：示意曲線（非實驗結果），失敗時凍結副本的 residual 維持在閾值之上，適應後的模型則迅速將其壓低；但 benign shift 出現後，凍結副本的 residual 也整體升高。*

**A 仍然有做 TTT。**A 同時保留兩份模型，差別只在「用哪一份產生動作、用哪一份監控」：

- **No-TTT**：動作與監控都使用原始模型。

- **Naive-TTT**：動作與監控都使用適應後的模型，監控可能失明。

- **A**：動作使用適應後的模型，享有 TTT 對動作的改善；監控使用原始模型，不會被 TTT 改變。

A 的監控器不是另外設計、需要訓練的模組（例如 PATCH 的預測器或 ActProbe 的 probe），而是原始模型中 adapter 與 DiT 的一份**凍結副本**，不需要任何訓練。DINOv3 本來就凍結，兩個分支可以共用。監控分支代入適應分支實際執行的動作，重算「若是原始模型，會預測出什麼樣的未來」，再與實際觀測比較。

**A 的取捨。**TTT 對監控有兩個方向相反的效應：SNR gain（好處）與 failure absorption（壞處）。A 以凍結模型監控，兩者一併放棄：不會失明，但也得不到適應帶來的 SNR gain。因此從監控的角度來看，**A1 等同於沒有 TTT**：在 offline replay 中，動作是預先錄製的，A1 與 No-TTT 使用相同的模型與閾值，監控表現會完全相同；兩者的差別只會在 closed-loop 中出現，因為適應後的 policy 會走出不同的軌跡、得到不同的成功率。A 真正要回答的問題是：**凍結監控在 benign shift 下的誤報，是否嚴重到需要其他原則？**若不嚴重，最簡單的 A 就已足夠；若嚴重，則比較 A2 調整閾值的代價，以及 B、C、D 何者較划算。

A 的弱點是：benign shift 下凍結模型的 residual 也會整體升高，造成持續誤報。我們測試兩個版本：

- **A1（固定閾值）**：使用 3.1 節的 conformal 閾值，不再調整。

- **A2（依結果調整閾值）**：採用 ACI [21] 的更新規則，但以 episode 為單位：每個 episode 結束後，若任務成功卻觸發了警報（誤報），提高閾值；若任務失敗卻沒有警報（漏報），降低閾值。

αe+1 = αe + γ ( α − erre )    (2)

其中 errₑ 表示第 e 個 episode 的判斷是否錯誤，α 為目標錯誤率，γ 為步長。A2 需要每個 episode 結束時的成敗標籤；RoboTwin 提供這項資訊，真實部署中通常也有任務完成判斷。額外成本是每次 replan 多一次凍結副本的前向傳播（adapter 與 DiT，約 0.2B 參數）。

### 3.4 Principle B：依時間分（Split by time）

**原則：**benign shift 通常是持續的，失敗則是突發的。因此把 residual 拆成慢變與快變兩部分：

bk = (1 − β) bk−1 + β rk,      ck = rk − bk−1    (3)

慢成分 bₖ 是這個 episode 自己的基準線（EMA），代表環境偏移；快成分 cₖ 是相對於基準線的突然上升，超過閾值就發出警報。學習時只使用沒有警報的片段，而且**延遲 D 個 replan 才提交更新**：只有當之後 D 次 replan 都沒有出現警報，才把這段拿來學，避免失敗剛開始、還沒觸發警報的片段被學進去。主要超參數只有 β 與 D。規則的示意圖見 Figure 9。

**什麼是 EMA 基準線。**EMA（exponential moving average，指數移動平均）是一種「越近期權重越大」的平均。每次 replan，基準線把新的 residual 以比例 β 混入，並保留 1 − β 的舊值。將式 (3) 展開可得 bₖ = β rₖ + β(1 − β) rₖ₋₁ + β(1 − β)² rₖ₋₂ + …，也就是 j 步以前的 residual 權重為 β(1 − β)ʲ，隨時間呈指數衰減。因此基準線代表「這個 episode 最近的正常水準」：它不需要儲存過去所有的 residual，只需要前一步的值，計算成本幾乎為零。

**基準線如何區分偏移與失敗。**當 residual 持續停在新的水準時，n 次 replan 後基準線會追上變化量的 1 − (1 − β)ⁿ。以 β = 0.15 為例，約 7 次 replan 追上約三分之二，約 14 次追上約九成；之後 cₖ 回到接近 0，這段偏移就被視為環境變化，可以拿來學習。相反地，突然的跳升發生時，基準線來不及跟上，cₖ 會在當下明顯大於 0 而觸發警報。式 (3) 中 cₖ 使用前一步的 bₖ₋₁，是為了讓當下的 residual 不先被混進基準線而削弱跳升。每個 episode 開始時，基準線以第一個 residual 初始化（b₀ = r₀），所以從開頭就存在的偏移會直接成為基準線的一部分，不會觸發警報。

**β 的取捨。**β 越大，基準線追得越快：中途出現的偏移只會造成很短的誤報，但持續較久的失敗也會較快被吸收，警報因此變短。β 越小則相反：失敗不易被吸收，但偏移要很久才會被吸收，中途出現的偏移會造成較長的誤報。β 與延遲 D 都在 replay 的驗證切分上選定。

![](figures/principle_B.png)

*Figure 9. 原則 B 示意圖（非實驗結果）。從 episode 開始就存在的偏移，基準線一開始就在該水準，不會警報；episode 中途緩慢出現的漂移，基準線跟得上，同樣不會警報並被用於學習；失敗造成的突然跳升，基準線來不及跟上，因此觸發警報。灰色區段需等待 D 次 replan 才提交更新，之後出現了警報，因此不會被學習。若偏移是突然出現的，則會像失敗一樣被誤報（見 Figure 10）。*

*Figure 10 以示意圖說明 B 的行為與弱點。從頭就存在的偏移（第 2 張）會被基準線吸收，不會誤報；但中途才出現的偏移（第 3 張）看起來就像失敗，會觸發誤報；而逐漸惡化的失敗（第 4 張）會讓基準線跟著上升，削弱警報。前例 [18] 中的 gate 類方法也失敗了，因此 B 的風險最高，但它計算成本極低、不需要任何標籤，仍有比較價值。*

![](figures/image8.png)

*Figure 10. Residual 與慢成分（EMA）在四種情境下的示意圖（非實驗結果）。B 在中途出現的偏移與逐漸惡化的失敗上可能失效。*

### 3.5 Principle C：依結果分（Split by outcome）

**原則：**不在當下猜測哪些片段是正常的，而是等任務結果確定後，只學已經確認是誤報的片段。具體而言，每個 episode 結束後：

- 若任務**成功**，這個 episode 中所有觸發警報的片段都是已確認的誤報，加入 TTT buffer。

- 若任務**失敗**，整個 episode 都不拿來學。

- 以 buffer 中的片段更新 adapter，之後的 episode 使用更新後的模型。流程見 Figure 11。

![](figures/principle_C.png)

*Figure 11. 原則 C 示意圖。只有成功 episode 中被誤報的片段進入 TTT buffer，失敗的 episode 一律不使用；adapter 在 episode 結束後更新，從下一個 episode 開始生效。*

C 改編自 CANDI [20] 的 False Positive Mining。差別在於 CANDI 以驗證集上的誤報作為參考、以 latent 距離推測誤報，不需要標籤；C 則以任務成敗**確認**誤報，需要成敗標籤，但判斷更可靠，而且**從設計上保證不會吸收失敗**。適應的目標直接就是「減少誤報」。弱點是第一個 episode 無法受益，而且在 episode 內遇到新的偏移時無法即時適應。

C 與 Juno [12] 也不同：Juno 以全部資料（含失敗）更新世界模型、以成功資料更新 policy；C 只使用成功 episode 中的誤報片段，並以監控為目標。

### 3.6 Principle D：依空間分（Split by space）

**原則：**失敗多半發生在 policy 正在注意的位置，也就是夾爪與目標物附近。因此只在**遠離這些位置的 patch** 上學習，並以這些位置的 residual 發出警報。LiLa-WAM 論文的分析顯示（Figure 12），action token 的 attention 會集中在夾爪與被操作的物體上。

![](figures/image9.png)

*Figure 12. LiLa-WAM 中 VTT token 與 action token 的 attention。Action token 聚焦在夾爪與被操作物體（紅框）。圖取自 LiLa-WAM [1]。*

由於 action token 並不直接看到 patch，而是先經由 adapter 的 64 個 query，我們把兩段 attention 串接，得到每個 patch 的 relevance：

Ap = Σq aDiT(action → q) · aadapter(q → p)    (4)

兩段 attention 都對 head、層與 action token 取平均，並一律以**凍結的原始模型**計算，避免 TTT 改變 attention 後相關區域跟著漂移。取 Aᵖ 最高的 K 個 patch 並向外擴張一圈，作為高 relevance 集合 H，其餘為低 relevance 集合 L。TTT loss 只在 L 上計算，警報分數為 H 中 patch 的平均 residual。K 預設為 32（約佔畫面 11%），並以 K ∈ {16, 32, 64} 進行 ablation。H 與 L 的劃分示意見 Figure 13。

![](figures/principle_D.png)

*Figure 13. 原則 D 示意圖（非實際的 attention）。以凍結模型串接 attention 得到每個 patch 的 relevance，top-32 加上外擴一圈組成 H，只用於警報；其餘的 L 只用於 TTT loss。*

值得注意的是，VANE [11] 恰好相反：它只在 attention 最高的 token 上計算 TTT loss，因為它只追求成功率，而 policy 最依賴這些區域。D 刻意排除這些區域，是因為我們假設那裡也是失敗出現的地方。兩者代表同一個設計維度的兩端，本研究將量測其間的取捨。D 需要 patch 層級的預測，因此無法用在只預測全域向量的 LeWorldModel 上。

### 3.7 Summary of the Rules

*Table 2. 各方法的規則*

| 方法 | 警報分數 | TTT 使用的資料 | 更新時機 | 需要成敗標籤 |
|---|---|---|---|---|
| No-TTT | 原始模型 rₖ | 無 | — | 否 |
| Naive-TTT | 適應後模型 rₖ | 所有片段、所有 patch | 每次 replan | 否 |
| A1 角色分離 | 凍結副本 rₖ | 同 Naive-TTT | 每次 replan | 否 |
| A2 角色分離 + 調整閾值 | 凍結副本 rₖ；閾值依式 (2) | 同 Naive-TTT | 每次 replan；閾值每個 episode | 是 |
| B 依時間分 | 快成分 cₖ | 無警報的片段（延遲 D 次確認） | 延遲 D 次 replan | 否 |
| C 依結果分 | 適應後模型 rₖ | 成功 episode 中的誤報片段 | 每個 episode 結束後 | 是 |
| D 依空間分 | H 中 patch 的平均 residual | 所有片段，僅低 relevance patch | 每次 replan | 否 |

## 4. Experimental Design

### 4.1 Overview

實驗流程如 Figure 14。我們先以凍結的 LiLa-WAM 錄製 rollout，組成固定順序的 episode 串流；RQ1 與 RQ2 在 **offline replay** 中回答，所有方法面對完全相同的 episode，只有學習與警報的規則不同，相當於控制變因的實驗。Monitoring 研究 [7][8][14] 普遍採用這種在錄製軌跡上的離線評估。RQ3 涉及成功率，必須以 **closed-loop** 實驗回答，這也與 TTT 研究 [10][11][13] 的慣例一致。所有規則的超參數都在 replay 的驗證切分上選定，之後才進入 closed-loop。

![](figures/image10.png)

*Figure 14. 實驗設計：錄製的 episode 串流供 offline replay 比較所有規則；規則定案後，再以 closed-loop 量測成功率，最後以一致性檢查連結兩者。*

**Offline replay 也會進行 TTT。**「offline」指的是畫面與動作來自事先錄製的 rollout，而不是讓模型重新在模擬器中執行；模型本身仍會照常做前向傳播、反傳梯度，並更新 adapter 的參數。對每條 episode 串流，依序對每個 episode 的每一次 replan（第 k 次）執行：

- **步驟 1，讀取錄影**：取出第 k 次 replan 時的相機畫面、本體感知狀態，以及實際執行的動作。

- **步驟 2，以目前的 adapter 重算預測**：代入實際執行的動作序列做一次前向傳播，得到 foresight 預測（3.1 節）。

- **步驟 3，計算 residual 與警報分數**：與實際觀測比較，依各原則的規則（Table 2）算出警報分數並記錄。

- **步驟 4，依規則更新 adapter**：例如 Naive-TTT 每次都更新、B 只更新沒有警報的片段、C 只在成功 episode 結束後以誤報片段更新。這一步會實際反傳梯度、改變 adapter 的參數。

- **步驟 5，進入下一次 replan**：之後的 residual 都以更新後的 adapter 計算。

因此，TTT 對監控的影響（residual 是否被壓低、失敗是否被吸收、AUROC 是否下降）在 replay 中可以完整量測。這一步需要 GPU 做前向與反向傳播，但不需要模擬器渲染。Replay 量不到的是 TTT 對**動作**的影響：更新後的模型本來會輸出不同的動作，但 replay 中機器人仍照錄影中的動作執行，環境不會因模型改變而改變。因此成功率、適應後 policy 自己會走出的新軌跡，以及 TCE 受 TTT 影響後的變化，都只能在 closed-loop 中量測。

Offline replay 有兩個已知偏差：(1) 重播時動作是事先錄好的，看不到 TTT 改變動作後的效果；(2) TTT 學到的狀態，不是適應後 policy 自己會走到的狀態。因此 Naive-TTT 與 B、C、D 在兩種設定下都會執行，比較兩者量到的 AUROC 變化是否一致（方向相同、差距在信賴區間內）。若一致，只在 replay 中比較的 baseline 即可據此引用；若不一致，這些結論一律標註為「僅離線」。

需強調的是，這兩個偏差都不影響 TTT 是否被執行，只影響 replay 的結果能否代表真實部署的情況。

### 4.2 Testbeds and Tasks

**主要平台：**LiLa-WAM 官方 RoboTwin 2.0 checkpoint。任務挑選官方 Clean 成功率介於 50% 至 80% 者，以確保有足夠的自然失敗。目前已在工作站上重現三個任務的成功率（Table 3），第四個任務將從 place_a2b_left 與 move_stapler_pad 中選出。

*Table 3. 任務與成功率重現結果*

| Task | 官方 Clean 成功率 | 本組重現 | Episodes |
|---|---|---|---|
| place_dual_shoes | 60% | 70% | 50 |
| stamp_seal | 72% | 74% | 50 |
| open_microwave | 66% | 70% | 20 |
| 第四個任務（待定） | 66–68% | — | — |

**第二平台：**LeWorldModel [4]（Figure 15），以 SIGReg 從像素端到端訓練的 JEPA 世界模型，參數量僅 15M，以 CEM 規劃動作，模擬器在 CPU 上執行。它與 LiLa-WAM 的差異在於 encoder 不是凍結的 foundation model，而且只預測一個全域向量。因此在 LeWM 上檢驗 RQ1 與原則 A、B、C；D 需要 patch 層級的預測，不適用。

![](figures/image11.png)

*Figure 15. LeWorldModel 的訓練流程。圖取自 LeWorldModel [4]。*

**為何選擇這兩個平台。**運算資源是限制條件，但不是選擇的主因。LiLa-WAM 是因為符合研究設計上的需要而被選為主平台（3.1 節）：它會產生可量測的 foresight residual，且官方 checkpoint 保留了 decoder 權重；預測目標是凍結的 DINOv3 特徵，不會隨 TTT 改變；adapter 是清楚而低成本的介入點；預測為 patch 層級，使原則 D 可行；RoboTwin 2.0 上的成功率已能重現。即使資源充足，它仍適合作為主平台。資源限制真正造成的影響，是我們無法再加入以像素空間影片擴散模型為骨幹、參數量達數 B 的大型 WAM 來驗證推廣性（見 6.4 節）。

LeWorldModel 被選為第二平台，主要是因為它與 LiLa-WAM 不同：encoder 從像素端到端訓練、只預測全域向量、以規劃而非 policy 產生動作。若 RQ1 與原則 A、B、C 的結論在兩個差異如此大的模型上方向一致，才能支持結論不限於單一架構。它的參數量小、模擬器在 CPU 上執行，使我們負擔得起，但這只是附帶的好處。

### 4.3 Scenarios

LiLa-WAM 的每個任務以 50 筆 clean 與 500 筆 randomized 示範訓練，因此 RoboTwin 內建的 Randomized 設定屬於分佈內資料，不能作為 benign shift。Benign shift 改以渲染後的影像擾動產生，擾動類型參考 RobustVLA [9] 的多模態擾動評測（Figure 16）。

![](figures/image12.png)

*Figure 16. RobustVLA 的穩健性評測架構。圖取自 RobustVLA [9]。*

*Table 4. 實驗情境（每個任務 80 個 episode）*

| Scenario | 產生方式 | 用途 | 預期最吃虧的原則 |
|---|---|---|---|
| Clean | 官方 clean 設定 | 自然失敗；判定 G0；閾值校準 | — |
| Shift | 從 episode 開始就套用全域擾動：色溫與亮度、模糊、Gaussian noise | 標準的 benign shift | A1（凍結模型持續誤報） |
| Onset | 在 episode 進行到 30%–70% 的隨機時間點才套用同樣的擾動 | 中途出現的偏移 | B（誤判為失敗） |
| Mixed | Shift 加上 action noise | 偏移與失敗同時發生；判定 G2 | Naive-TTT（失明） |

4 個任務 × 4 種情境共 1,280 個 episode。每個任務的 Clean episode 中，40 個用於閾值校準與超參數選擇（驗證切分），其餘用於測試。每個「任務 × 情境」組成一條 80 個 episode 的串流，並以 3 種隨機順序重播（offline replay 的 3 個 seed）。目標物附近的局部擾動（Local shift）是 D 的壓力測試，列為時間允許時的加分情境。

### 4.4 Compared Methods

除了 Table 2 的七種方法，再加入兩個外部 baseline：**T³VF-style gate**（依 T³VF [10] 的描述，在 LiLa-WAM 上重新實作「動作變異數低於分位數才更新」的規則）與 **ActProbe-TCE**（以 TCE [7] 加上 conformal 閾值的純動作監控，不涉及 TTT）。前者代表現有 TTT 研究的樣本挑選方式，後者代表完全不依賴 residual 的監控。共 9 種方法。

**外部 baseline 的實作方式與成本。**我們並不執行 T³VF 或 ActProbe 的原始模型，而是把它們的規則搬到同一個 LiLa-WAM 上，因此稱為「-style」。T³VF-style gate 使用相同的模型、adapter 與 residual loss，只把「何時更新」換成「動作變異數低於分位數才更新」，與 A–D 一樣是套在同一模型上的一條規則；額外成本主要是每次 replan 多取樣幾組動作來估計變異數，在 0.5B 的模型上負擔不大。ActProbe-TCE 只使用相鄰 action chunk 的時間一致性誤差與 conformal 閾值，不需要額外的模型。T³VF-style gate 的作用是檢驗現有 TTT 研究的樣本挑選方式能否避免 blinding：若能，四種原則的價值便降低；若不能，則顯示現有做法並未考慮監控。兩者皆依論文描述重新實作，表現可能與原論文不同，它們代表的是「這一類做法」，而非重現原論文的數值（見 6.4 節）。

### 4.5 Metrics

*Table 5. 評估指標*

| 指標 | 定義 | 對應問題 |
|---|---|---|
| Failure detection AUROC | 以 episode 成敗為標籤，episode 最大警報分數的 AUROC | RQ1、RQ2 |
| F1 @ T-det ≤ 0.3 | 在 episode 前 30% 時間內發出警報時的 F1，衡量是否及早 | RQ2 |
| False alarm rate | 成功 episode 中被誤報的比例 | RQ2 |
| Calibration drift | 實際 false alarm rate 與 nominal 值的差距 | RQ2 |
| SNR gain / Failure absorption | TTT 前後，成功 episode 與失敗片段的 residual 各自的變化量 | RQ1 |
| Learning curve | 上述指標隨 episode 序號的變化 | RQ2（A2、C） |
| Success rate | Closed-loop 任務成功率 | RQ3 |
| Intervention value | 依 RESCUE [17]，計入誤報成本後的淨成功率 | RQ3 |

所有數值附上 episode 層級 bootstrap 的 95% 信賴區間。Closed-loop 中所有方法使用相同的環境 seed 清單（paired seeds），使各 episode 的初始場景一致，方法之間以 paired bootstrap 比較。

### 4.6 Hypotheses for Each Principle

*Table 6. 各原則的假設與預期（皆為待驗證的假設）*

| 原則 | 假設 | 預期表現較好的情境 | 預期失效的情境 |
|---|---|---|---|
| A1 | 凍結監控不會失明，但會在偏移下誤報 | Mixed（偵測） | Shift、Onset（誤報） |
| A2 | 調整閾值能壓低誤報，但會讓偵測變鈍，且需要數個 episode 才穩定 | Shift（串流後段） | 串流前段；偏移改變時 |
| B | 持續的偏移會被基準線吸收，突發的失敗會被偵測 | Shift、Mixed | Onset；逐漸惡化的失敗 |
| C | 只學已確認的誤報，最安全且最省資料 | Shift、Onset（串流後段） | 串流前段 |
| D | 失敗集中在任務區域，排除這些區域即可避免吸收 | Shift、Mixed | 偏移落在任務區域（Local）；attention 雜訊大時 |

研究的最終輸出是一張 trade-off 圖：橫軸為成功率的提升，縱軸為失敗偵測 AUROC，每個方法在每種情境下是一個點。結論將回答「在什麼條件下應該使用哪一種原則」。

### 4.7 A Known Risk and Stop-Loss Gates

LiLa-WAM 論文的分析指出（Figure 17），把整段 action chunk 換成另一條軌跡的動作後，預測特徵的相似度仍約 0.85，代表 foresight 可能主要由視覺脈絡決定。若 residual 本身就無法偵測失敗，整個研究都失去基礎。

![](figures/image13.png)

*Figure 17. LiLa-WAM 的動作擾動實驗。圖取自 LiLa-WAM [1]。*

因此我們設定兩個 stop-loss gate，在 12/1 以離線資料判定，皆要求 95% 信賴區間支持：

- **G0（residual 可用）**：No-TTT 在 Clean 情境的失敗偵測 AUROC ≥ 0.65。未通過時，研究轉為報告「foresight residual 在此模型上無法作為失敗訊號」。

- **G2（blinding 存在）**：Mixed 情境中，Naive-TTT 的 AUROC 比 No-TTT 下降 ≥ 0.05，且信賴區間不含 0。未通過時，RQ1 的答案為否，RQ2 的比較改以 false alarm rate 為主要指標。

先前設計中的 G1（凍結監控是否大量誤報）不再作為停損條件：若凍結監控表現良好，代表原則 A 勝出，這本身就是 RQ2 的一個答案。

### 4.8 Compute Resources and Allocation

*Table 7. 運算資源與分工*

| 成員 | GPU | 可用性 | 負責工作 |
|---|---|---|---|
| A | RTX 5090（32 GB）、4090、3090 | 需搶用 | 擾動程式（含 Onset）、原則 C 的跨 episode 實作、LeWorldModel；有空檔時分擔 closed-loop |
| B | RTX 3090（保證）、A6000（不保證） | 3090 可長時間執行 | 所有正式錄製、T³VF-style 與 ActProbe baseline、closed-loop 主實驗 |
| C | meow 工作站 3090、4090 | 每日 24 GPU-hr，同時段 1–2 張 | Offline replay 流程、episode 層級校準、原則 A1、A2、B、D、統計分析 |

在 meow 工作站上實測，模擬器渲染會讓 GPU 配額以約 4.3 倍於實際時間的速度消耗，純 CUDA 運算則約 1.2 倍。因此需要渲染的錄製與 closed-loop 放在成員 B 的 3090，不需渲染的 offline replay 放在 meow。以每個 episode 約 90 秒估算，錄製 1,280 個 episode 約需 32 小時。Closed-loop 中會改變 policy 的方法為 Naive-TTT、B、C、D（A 與 No-TTT 可沿用其他執行的資料），4 種方法 × 3 種偏移情境 × 4 個任務 × 40 個 episode 共 1,920 個 episode，加上約 30% 的 TTT 反傳時間，單張 3090 約 2.6 天，成員 A 分擔時約 1.5 天；時間允許再跑第二個 seed。由於 A2 與 C 需要跨 episode 學習，每條串流內的 episode 必須依序執行，不同串流之間可以平行。

## 5. Timeline

專題時程為 2026 年 11 月 27 日至 12 月 18 日（Figure 18）。12/1 判定 G0 與 G2；12/8 凍結所有規則與超參數；12/14 結束所有實驗；最後四天撰寫報告與簡報。

![](figures/image14.png)

*Figure 18. 時程與分工（11/27–12/18）。虛線為三個里程碑。*

若進度延誤，依序刪減：T³VF-style baseline → Local shift 加分情境 → closed-loop 的第二個 seed → LeWorldModel 上的原則 B → closed-loop 的 Onset 情境。四種原則在 offline replay 中的比較是主實驗，不刪減。

## 6. Expected Results, Novelty, Risks and Limitations

### 6.1 Expected Results

若 G0 與 G2 皆通過，本研究將提供：(1) 機器人 WAM 上 monitor blinding 的量測，分別報告 SNR gain 與 failure absorption；(2) 四種原則在四種情境下的監控表現與學習曲線；(3) closed-loop 中各原則的成功率與介入價值，以及它們在 trade-off 圖上的位置；(4) replay 與 closed-loop 的一致性分析。即使某些原則全面失效，「哪個原則在哪裡失效、為什麼」本身就是本研究的結論。

### 6.2 Novelty

*Table 8. 新穎度評估*

| 項目 | 已有的前例 | 本研究的新穎之處 |
|---|---|---|
| RQ1：monitor blinding | Han et al. [18] 在時間序列預測中觀察到（一組設定） | 首次在機器人 WAM、closed-loop、真實任務失敗上量測，並分離兩個相反效應 |
| A：凍結監控 + 調整閾值 | ACI [21] 與 conformal 監控 [8] 皆為既有技術；[18] 未測試凍結監控副本 | 作為 blinding 的解法進行測試 |
| B：依時間分 | Concept drift 與變化偵測 [23]；[18] 的 gate 類方法失敗 | 在機器人上驗證它是否同樣失敗，以及失敗的條件 |
| C：依結果分 | CANDI [20] 以無監督方式挖掘誤報 | 以任務成敗確認誤報，並以監控為目標 |
| D：依空間分 | PATCH [14] 以空間資訊做監控；VANE [11] 以 attention 選擇 TTT 區域 | 以空間資訊決定「哪裡可以學」 |
| 整體 | 依目前的文獻搜尋，機器人領域沒有前例 | 第一個在機器人 WAM 上系統性比較「學習與監控共用訊號」解法的研究 |

需誠實說明的是，本研究的方法新穎度屬中低：四種原則多半改編自既有技術。本研究的價值在於問題本身、公平的比較設計，以及對每個原則適用條件的實證分析。

### 6.3 Risks and Mitigations

*Table 9. 主要風險與對策*

| 風險 | 影響 | 對策 |
|---|---|---|
| Foresight 對動作依賴有限 | Residual 無法偵測失敗 | G0 在 12/1 判定；未通過即轉為負面結果 |
| Blinding 不存在 | RQ1 為否 | G2 判定；改以 false alarm rate 比較四種原則 |
| 擾動對 LiLa-WAM 不構成 OOD | Shift 與 Onset 情境無效 | 成員 A 在第一週先確認擾動確實降低成功率 |
| 每條串流只有 80 個 episode | A2 與 C 的學習曲線來不及收斂 | 回報學習曲線而非只看最終值；必要時延長串流 |
| Attention 雜訊太大 | D 的空間分解失準 | Ablation 改用夾爪周圍固定半徑的區域 |
| 方法實作延誤 | Closed-loop 時間不足 | 12/8 硬性凍結；依第 5 章的順序刪減 |

### 6.4 Limitations

本研究只涵蓋 RoboTwin 2.0 一個機器人 benchmark，未包含真實機器人；A2 與 C 假設每個 episode 結束時能取得成敗標籤；外部 baseline 為依論文描述的重新實作；D 只能用在有 patch 層級預測的模型；closed-loop 原則上只有一個 seed。第二平台 LeWorldModel 是規劃型世界模型而非 policy，只能支持「現象與解法不限於單一架構」，無法證明對所有 WAM 成立。

**推廣範圍。**由於主要平台只有 LiLa-WAM，本研究的結論需要區分哪些只適用於 LiLa-WAM、哪些可以推廣。只適用於 LiLa-WAM 的是具體數值，例如 AUROC 下降的幅度、各原則的誤報率，這些都與它的架構、RoboTwin 的任務以及我們選擇的擾動有關；原則 D 也只能用在有 patch 層級預測與 attention 結構的模型上。

可以推廣的則是機制層面的結論：只要 WAM 會預測未來，並同時以預測誤差做 TTT 與監控，就會面臨相同的衝突，因此 RQ1 的問題本身不限於特定架構；原則 A、B、C 只需要一個 residual 與 episode 的成敗，不依賴模型內部結構；episode 串流、episode 層級校準與 replay／closed-loop 一致性檢查的評估協定，也可以直接套用到其他 WAM。

**推廣的證據來自三個彼此不同的設定：**Han et al. [18] 的時間序列預測、本研究的 LiLa-WAM，以及第二平台 LeWorldModel。LeWorldModel 的 encoder 從像素端到端訓練、只預測全域向量、以規劃而非 policy 產生動作，與 LiLa-WAM 在多個關鍵性質上都不同。若 RQ1 與原則 A、B、C 的結論在兩個平台上方向一致，就能支持「現象與解法不限於單一架構」；但三個設定仍不足以證明對所有 WAM 都成立。

**依模型性質陳述結論。**為了讓讀者判斷結論是否適用於自己的模型，我們會把結論與以下四個性質綁定，而不是與模型名稱綁定：

**(1) 預測目標是否凍結。**LiLa-WAM 以凍結的 DINOv3 作為預測目標；LeWorldModel 的目標與 encoder 一起學習。目標若也在學習，blinding 可能更嚴重，甚至發生表徵崩壞。

**(2) TTT 更新的範圍。**本研究只更新 adapter；更新範圍越大，吸收失敗的能力可能越強。

**(3) 預測對動作的依賴程度。**LiLa-WAM 的預測對動作依賴偏弱（4.7 節）；依賴越弱，residual 越難偵測由動作造成的失敗。

**(4) 預測的粒度。**Patch 層級或全域向量，決定原則 D 是否可用。

例如，結論將寫成「在預測目標凍結、只更新 adapter 的 latent WAM 上，原則 A……；在 encoder 一同學習的 LeWorldModel 上則……」。至於為何不納入更多 WAM：主流 WAM 多為在像素空間生成未來的大型影片擴散模型，參數量達數 B，在三週、每日約 24 GPU-hr 的資源下無法完成 replay 與 closed-loop 實驗；LiLa-WAM 是少數能在本組 GPU 上完整執行、且具備 patch 層級預測的模型。因此，本研究能主張的是「此問題跨領域、跨架構存在，以及各原則在哪些模型性質下有效」，而不是「所有 WAM 的數值皆如此」。

## 7. Conclusion

當 world action model 用同一個 foresight residual 同時學習與警報時，學得越準，警報可能越容易失靈。本研究先在機器人 WAM 上量測這個問題，再把可能的解法整理成四個單一原則（角色分離、依時間分、依結果分、依空間分），在相同的 episode 串流上公平比較，並以 closed-loop 量測它們的代價。研究的目標不是證明某個方法最好，而是回答一個實際部署時一定會遇到的問題：**當適應與監控共用一個訊號時，應該依據什麼來決定哪些可以學、哪些要警報。**

## References

[1]LiLa-WAM: lightweight latent world action model. arXiv:2608.03701, 2026. Code: github.com/teee000/LiLa-WAM

[2]LaWAM: latent world action model. arXiv:2606.15768, 2026.

[3]World Action Models: a survey. arXiv:2605.12090, 2026.

[4]LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels. arXiv:2603.19312, 2026.

[5]DINOv3. Meta AI. arXiv:2508.10104, 2025.

[6]RoboTwin 2.0: a scalable data generator and benchmark for bimanual manipulation. github.com/RoboTwin-Platform/RoboTwin

[7]ActProbe: Action-Space Probe for Early Failure Detection of Generative Robot Policies. arXiv:2606.08508, 2026.

[8]FIPER: failure prediction at runtime for generative robot policies. NeurIPS, 2025.

[9]On Robustness of Vision-Language-Action Model against Multi-Modal Perturbations (RobustVLA). arXiv:2510.00037, ICLR 2026.

[10]Test-Time Training for Visual Foresight Vision-Language-Action Models (T³VF). arXiv:2605.08215, ICML 2026.

[11]VANE: Reliable Test-Time Training for Vision-Language-Action Models via Future Visual Representation Prediction. arXiv:2608.09448, 2026.

[12]Juno: Taming Predictive Latents for Vision-Language-Action Models. arXiv:2610.09940, 2026.

[13]Adapting Vision-Language-Action Models to Unknown Visual Disruptions During Execution (SALT). arXiv:2610.07946, 2026.

[14]PATCH: Action-Chunk-Conditioned Latent Patch Innovation Monitoring for Robot Manipulation. arXiv:2606.16690, 2026.

[15]Foresight: Failure Detection for Long-Horizon Robotic Manipulation with Action-Conditioned World Model Latents. arXiv:2606.23085, 2026.

[16]FARM: Reading Failure Signals from the Internal Predictive States of a Frozen Robotic World Model. arXiv:2609.11445, 2026.

[17]RESCUE: Is This Alarm Worth Acting On? Counterfactual Evaluation of VLA Runtime Monitors. arXiv:2610.13516, 2026.

[18]W. Han, L. Qu, Z. Li, L. Liang. The Premise Is the Problem: Exchangeability Failure in Self-Monitored Test-Time Adaptation. arXiv:2610.07038, 2026.

[19]M. Schirmer, M. Jazbec, C. A. Naesseth, E. Nalisnick. Monitoring Risks in Test-Time Adaptation. arXiv:2507.08721, 2025.

[20]H. Kim, J. Mok, H. Lee, J. Shin, S. Yoon. CANDI: Curated Test-Time Adaptation for Multivariate Time-Series Anomaly Detection Under Distribution Shift. AAAI 2026. arXiv:2604.01845.

[21]I. Gibbs, E. J. Candès. Adaptive Conformal Inference Under Distribution Shift. NeurIPS 2021. arXiv:2106.00170.

[22]R. Tumu, A. Singh, R. Mangharam. AdaptNC: Adaptive Nonconformity Scores for Conformal Prediction under Distribution Shift. arXiv:2602.01629, 2026.

[23]F. Hinder, V. Vaquet, B. Hammer. One or Two Things We Know about Concept Drift: A Survey on Monitoring in Evolving Environments. arXiv:2310.15826, 2023.

[24]STAMP: Outlier-Aware Test-Time Adaptation with Stable Memory Replay. arXiv:2407.15773, 2024.

[25]When Normal-Only Updates Are Not Enough: Test-Time Adaptation in Reconstruction-Based Time-Series Anomaly Detection. arXiv:2611.23761, 2026.

[26]A. N. Angelopoulos, S. Bates. A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. arXiv:2107.07511, 2021.
