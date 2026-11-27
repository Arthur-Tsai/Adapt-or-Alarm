# Adapt or Alarm? 口頭 Proposal 報告大綱

> 建議長度約 12 分鐘、14 張投影片。每一段寫的是「要講的話」，括號內是建議放的圖。
> 敘事主線：**WAM 會預測未來 → 預測誤差被兩派研究以相反的方式使用 → 兩者並存時會互相干擾 → 前例只發現問題、沒找到解法 → 我們在機器人上量測問題，並公平比較四種解法。**

---

## 第一幕：從 related work 看到的現象（約 3 分鐘）

### Slide 1｜標題
- Adapt or Alarm? Four Principles for Sharing One Foresight Residual in World Action Models
- 一句話開場：「當模型能預測未來，預測錯誤時，它應該學起來，還是發出警報？」

### Slide 2｜背景：機器人 policy 開始預測未來（Figure 1：VLA / WAM / world model 比較）
- VLA 只輸出動作；world action model（WAM）同時預測動作與動作執行後的未來觀測。
- 我們使用的 LiLa-WAM：凍結的 DINOv3 + 單一 DiT，0.5B 參數，RoboTwin 2.0 上 50 個任務平均成功率 90.48%，而且會輸出 20×15 個 patch 的未來特徵。
- 因此每一步都能得到一個「預測與現實的差距」，也就是 **foresight residual**。
- 白話：就像騎車轉彎前預期看到便利商店，轉過去卻看到工地圍籬時的違和感。

### Slide 3｜觀察一：同一個訊號，兩種相反的用途（Figure 2）
- **Failure monitoring**（Foresight、PATCH、FARM）：residual 升高就警報 → 需要 residual 保持敏感。
- **Test-time training**（T³VF、VANE、Juno）：residual 當作 loss，部署時更新模型 → 目標是把 residual 壓低。
- 讀這兩派文獻時我們發現：monitoring 論文都假設模型不會更新；TTT 論文都只看成功率，沒有人考慮 residual 同時被拿來監控。

### Slide 4｜觀察二：兩者並存時會出什麼事
- 部署時，benign shift（燈光變暗、桌布換色）和真正的失敗（沒夾到、物體掉落）常常同時發生，而 residual 只說「差很多」，不說差在哪裡。
- 只做 monitoring：benign shift 下大量誤報（PATCH 中全域 residual 在暫時遮擋下的 FPR 達 0.97）。
- 只做 TTT、不加區分：連失敗一起學進去（Juno 甚至刻意用含失敗的資料更新世界模型）。
- 兩者並存：TTT 把失敗的 residual 也壓低，警報因此失靈 → 我們稱為 **monitor blinding**。
- 補一句：TTT 的目的是改善動作，不是偵測失敗；兩者只是剛好用同一個 residual。

### Slide 5｜觀察三：其他領域已經看到這個問題，但沒有解法（Figure 3：Premise 論文）
- Han et al.（The Premise Is the Problem）在時間序列預測中發現：持續的變化發生後，凍結模型的 residual 在 45 次實驗中有 28 次觸發警報，adapter 的 residual 是 **0 次**。
- 他們試過的 gate 類補救方法全部沒有通過預設標準。
- 缺口：沒有機器人、沒有 closed-loop、沒有真實任務失敗，也沒有測試「凍結監控副本」或「依結果篩選學習資料」。
- 轉場：「所以問題確實存在，但在機器人上有多嚴重、該怎麼解，目前沒有答案。」

---

## 第二幕：研究問題（約 1.5 分鐘）

### Slide 6｜三個研究問題（Figure 4：兩個相反效應）
- **RQ1**：在機器人 WAM 上，naive TTT 會不會讓 failure monitor 失明？
  - TTT 有兩個相反的效應：吸收 benign shift 後背景變乾淨（**SNR gain**），但也會吸收失敗本身（**failure absorption**）。
  - H1：shift 與失敗同時存在時，後者較大，失敗偵測 AUROC 下降。
  - 我們分別量測兩個效應，所以無論淨效果的方向為何，結果都能解讀。
- **RQ2**：哪一種解法原則能在什麼情境下維持監控能力？預期沒有一種原則永遠最好。
- **RQ3**：維持監控要付出多少適應效益（成功率）？
- 一句話定位：**這是一個實證比較研究，不是提出單一新方法。**

---

## 第三幕：模型與四種原則（約 3.5 分鐘）

### Slide 7｜共同設定（Figure 7：LiLa-WAM 架構）
- 只更新 adapter 的 64 個 query（影像進入 action expert 的唯一入口），DINOv3 與 DiT 凍結。
- Foresight decoder 原本只在訓練時使用，我們在推論時保留它（已確認官方 checkpoint 含其權重：79 個 tensor、38.8M 參數）。
- Residual：把**實際執行過的動作**代入重算預測，再和實際觀測的 DINOv3 patch 特徵比 cosine 距離，避免「換計畫」的誤差被當成異常。
- 閾值：採 episode 層級的 split conformal（重疊預測窗口會讓逐步計算的保證失效，Premise 論文已證明）。
- Episode 串流：adapter 在一連串 episode 中持續保留，模擬真實的連續部署。

### Slide 8｜四種原則：都在決定「哪些 residual 拿來學、哪些拿來警報」（Figure 6）
- 兩個參考點：**No-TTT**（只監控）、**Naive-TTT**（不加區分地兩者都做）。
- 四個原則各自依據不同的資訊做決定，每個只有一條規則，結果可以直接歸因：

| 原則 | 依據 | 規則 | 主要假設 / 弱點 |
|---|---|---|---|
| **A 角色分離** | 模型結構 | Policy 照常 TTT；另留一份凍結副本負責監控（A1 固定閾值、A2 依每個 episode 成敗用 ACI 調閾值） | 不會失明，但 benign shift 下可能持續誤報 |
| **B 依時間分** | 時間 | EMA 基準線吸收慢變的偏移，快成分超過閾值才警報；延遲 D 次 replan 確認沒事才學 | 中途出現的偏移會被誤判；Premise 中類似方法失敗 |
| **C 依結果分** | 任務結果 | 只學「成功 episode 中被誤報的片段」，失敗 episode 一律不學（改編自 CANDI） | 需要成敗標籤；第一個 episode 無法受益 |
| **D 依空間分** | 空間位置 | 以 attention 串接找出夾爪與目標物附近的 patch；只在其他區域學習，只用這些區域的 residual 警報 | 偏移落在任務區域時失效 |

- 講者提示：A 是最簡單、也最難超越的對手；如果 A 就夠了，那本身就是答案。
- D 和 VANE 剛好相反（VANE 只在 attention 最高處學），兩者是同一個設計維度的兩端。

---

## 第四幕：實驗設計（約 2.5 分鐘）

### Slide 9｜兩階段實驗（Figure 10）
- **Offline replay**（回答 RQ1、RQ2）：先用凍結模型錄製 rollout，所有方法在完全相同的 episode 串流上重播，只有學習與警報規則不同 → 等同控制變因實驗。
  - Replay 中 TTT 會真的執行：前向傳播、反傳梯度、更新 adapter；量不到的只有 TTT 對動作的影響。
- **Closed-loop**（回答 RQ3）：規則定案後，在模擬器中實際執行，量成功率。
- **一致性檢查**：Naive-TTT、B、C、D 兩種設定都跑，確認 replay 的結論能不能代表真實部署。

### Slide 10｜平台、任務與情境（Table 3、Table 4）
- 主平台 LiLa-WAM：挑官方成功率 50–80% 的任務，確保有足夠的自然失敗；已重現 place_dual_shoes（70%）、stamp_seal（74%）、open_microwave（70%）。
- 第二平台 LeWorldModel（15M，只預測全域向量）：檢驗 RQ1 與 A、B、C，確認現象不限於單一架構。
- 四種情境（每任務 80 個 episode，共 1,280 個）：

| 情境 | 產生方式 | 預期最吃虧的原則 |
|---|---|---|
| Clean | 官方設定，自然失敗 | —（用於校準） |
| Shift | 從頭就有的全域影像擾動（色偏、模糊、雜訊） | A1 |
| Onset | 同樣擾動，但在 30–70% 時才出現 | B |
| Mixed | Shift + action noise，偏移與失敗同時發生 | Naive-TTT |

- RoboTwin 內建的 randomized 設定在訓練資料內，不算 benign shift，所以改用渲染後的影像擾動。

### Slide 11｜比較方法與指標（Table 5）
- 9 種方法：No-TTT、Naive-TTT、A1、A2、B、C、D，加上 T³VF-style gate 與 ActProbe-TCE 兩個外部 baseline。
- 指標：失敗偵測 AUROC、早期偵測 F1、false alarm rate、calibration drift、SNR gain / failure absorption、學習曲線、closed-loop 成功率、RESCUE 的 intervention value。
- 全部附 episode 層級 bootstrap 95% 信賴區間；closed-loop 用 paired seeds。
- **最終產出：一張 trade-off 圖**，橫軸是成功率提升，縱軸是失敗偵測 AUROC，每個方法在每個情境是一個點。

### Slide 12｜已知風險與停損點（Figure 13）
- LiLa-WAM 論文顯示：把整段動作換掉，預測特徵相似度仍約 0.85 → foresight 可能主要由畫面決定，residual 可能偵測不到失敗。
- 12/1 用離線資料判定兩個 stop-loss gate：
  - **G0**：No-TTT 在 Clean 的 AUROC ≥ 0.65；未過 → 改報告「residual 在此模型上不能當失敗訊號」。
  - **G2**：Mixed 中 Naive-TTT 比 No-TTT 的 AUROC 低 ≥ 0.05；未過 → RQ1 答案為否，改以 false alarm rate 比較四種原則。
- 重點：每一條路都有可報告的結論。

---

## 第五幕：時程、預期貢獻與結尾（約 1.5 分鐘）

### Slide 13｜時程與分工（Figure 14：甘特圖，11/27–12/18）
- 12/1 判定 G0、G2 → 12/8 凍結所有規則與超參數 → 12/14 結束實驗 → 12/15–12/18 撰寫報告。
- 分工：成員 A 擾動程式、原則 C、LeWM；成員 B 錄製與 closed-loop；成員 C offline replay、A1/A2/B/D 與統計。
- 延誤時的刪減順序：T³VF baseline → Local shift → 第二個 seed → LeWM 上的 B → closed-loop 的 Onset；四種原則的 replay 比較不刪。

### Slide 14｜貢獻與結語
- 貢獻：
  1. 首次在機器人 WAM、closed-loop、真實任務失敗上量測 monitor blinding，並分開報告兩個相反效應。
  2. 把解法整理成四個單一原則，在相同資料上公平比較。
  3. 測試前例沒測的凍結監控副本（A）與依結果篩選（C）。
  4. 提出 episode 串流 + episode 層級 conformal + replay/closed-loop 一致性檢查的評估協定。
- 誠實定位：方法新穎度中低，價值在問題本身、公平的比較設計，與每個原則適用條件的分析。
- 結語：「當適應與監控共用一個訊號時，應該依據什麼來決定哪些能學、哪些要警報？這是 WAM 真正部署時一定會遇到的問題。」

---

## 預想 Q&A

- **為什麼不直接用 A 就好？** A 可能就是答案；但凍結模型在 benign shift 下會持續誤報，這個代價有多大正是要量的。
- **為什麼不提出新方法？** Premise 論文的 gate 類方法全部失敗，在還不知道哪個方向有效之前，先公平比較比押寶單一方法更有資訊量。
- **Replay 中沒有真的執行新動作，結果可信嗎？** TTT 在 replay 中確實執行；對動作的影響由 closed-loop 補上，並用一致性檢查連結兩者。
- **G0 沒過怎麼辦？** 那就是一個重要的負面結果：foresight residual 在這個 WAM 上不能當失敗訊號，對 monitoring 與 TTT 兩派研究都有意義。
- **成敗標籤在真實部署拿得到嗎？** 多數任務有完成判斷；A1、B、D 不需要標籤，可以作為對照。
