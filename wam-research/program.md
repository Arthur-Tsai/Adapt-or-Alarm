# 研究計畫：Adapt-or-Alarm（人類撰寫；Claude 不可修改目標、指標、預算與停損條件）

> 背景與文獻查證見 `../research_assessment.md`。標 TODO 的地方要由人類在工作站上確認後填寫。
> **這份計畫依運算資源設計**：~~主要實驗是「一次蒐集 rollout，之後離線重播」，閉迴路實驗只保留最少量的確認實驗。~~ 2026-11-24 起：**H1 以 offline replay 為主要證據，H2 以 closed-loop 為主要證據**（見 B、C 項）。
> **2026-11-24 修訂（人類決定）**：改用三位成員的機器分工，時程固定 3 週（11/24–12/14）。模擬工作移出 meow，因此 A 項恢復 5 種情境、4 個任務，C 項擴大。見下方「運算資源與分工」與「三週時程」。本節以下若與舊段落衝突，以標註 2026-11-24 的內容為準。

## 研究問題
在 latent WAM 上，foresight 殘差（預測的未來特徵 vs. 實際觀測特徵）同時被當作**測試時訓練（TTT）的 loss** 和**失敗監控的警報訊號**。
- **H1（發現）**：naive foresight TTT 對失敗偵測有兩個**方向相反**的效應：
  - (a) **訊噪比提升（SNR gain）**：吸收良性偏移後，背景殘差下降，失敗更突出。
  - (b) **吸收失敗（failure absorption）**：在失敗轉移上也做更新，壓低失敗本身的殘差。
  
  H1 主張在偏移與失敗混合的情境下 (b) 大於 (a)，**淨效果**是 AUROC 下降。實驗要分別量測 (a) 與 (b)，不能只看淨值。
- **H2（方法）**：把 patch 級殘差分解成偏移成分（任務無關、持續存在）與失敗成分（任務相關、隨時間上升），分別路由到 TTT 與警報，並在 TTT loss 中遮掉任務相關 patch，就能兼顧適應與偵測。

## 運算資源與分工（2026-11-24 修訂）
| 成員 | 機器 | 可用性 | 負責的工作類型 |
|---|---|---|---|
| A | RTX 5090（32 GB）、4090（24 GB）、3090（24 GB） | 有搶到才能用 | 擾動情境程式、baselines、LeWorldModel；有空檔時加速錄製與 closed-loop；T³VF（加分項，需 5090） |
| B | RTX 3090（24 GB）**保證可用**；A6000（48 GB）不保證 | 3090 可連續跑一兩天，無配額倍數 | **所有正式錄製（A 項）與 closed-loop（C 項）**；A6000 有空時跑 T³VF |
| C（本人） | meow 工作站：3090、4090（24 GB），同時段 1–2 張 | 每日 24 GPU-hr，渲染 m ≈ 4.3、純 CUDA m ≈ 1.2 | **離線重播（B 項）**、方法實作、停損判定；不在 meow 上做正式錄製 |

**分配原則**：需要渲染的工作（錄製、closed-loop）放在 B 的 3090，因為在 meow 上配額消耗約 4 倍；不需要渲染的離線重播放在 meow，配額效率最高。

**前提假設（11/24 由人類確認）**：B 與 A 的機器沒有每日配額、可以長時間執行、可以做 Vulkan 無頭渲染。**磁碟空間尚未確認**（見 A 項的儲存方案）。

**跨機器規則**
- **同一個任務的所有情境都在同一台機器上錄製**，每筆結果記下 GPU 型號與驅動版本。不同機器的渲染可能有細微差異
- 每台新機器都要先做一次精簡版階段 0：匯入 meow 的 `wam` 環境（`conda env export`）、依該卡架構重新編譯 cuRobo（3090 = sm_86、4090 = sm_89、5090 = sm_120）、確認 `vulkaninfo`、用 20 個 episode 重現官方成功率（誤差 ±10 點內）
- meow 上已錄的 Clean 資料（place_dual_shoes、stamp_seal 各 50 個）**只用於第一週的停損 0 初判**；正式比較一律使用 B 機器上錄的資料
- `scripts/run_gpu.sh` 與 CLAUDE.md 的配額規則只適用於 meow；在 A、B 機器上執行時不受「每輪 ≤ 3 GPU-hr」限制，但仍需逐 episode 續跑

## 三週時程（2026-11-24 修訂）
| 期間 | A | B | C（本人） | 里程碑 |
|---|---|---|---|---|
| 11/24–11/25 | 擾動程式（global、local、mixed），在自己的 GPU 上確認擾動確實讓成功率下降 | 在 3090 上重現環境與官方成功率（4 個任務 × 20 episode） | 離線重播流程；用 meow 既有 Clean 資料初判停損 0 | 3090 環境可用 |
| 11/26–11/28 | LeWorldModel 環境與訓練 | 正式錄製 Clean、Mixed（4 個任務） | 停損 0 正式判定；Naive-TTT 重播 → 停損 2 | |
| 11/29–11/30 | Baselines 實作（ActProbe、-style 規則） | 錄製 Global、Local、Randomized | 停損 1 判定 | **11/30：三個停損關卡全部判定完** |
| 12/1–12/5 | Baselines 收尾、LeWM 實驗；若搶到 5090 則開始 T³VF | 錄製補跑；協助方法實作 | Adapt-or-Alarm 與所有離線比較、消融 | **12/5：方法與超參數凍結**（只用驗證切分） |
| 12/6–12/10 | 用自己的 GPU 分擔 closed-loop | closed-loop 主力 | 離線結果統計與圖表 | **12/10：所有實驗截止** |
| 12/11–12/14 | 報告與簡報 | 報告與簡報 | 報告與簡報 | 12/14：完成 |

**時程上的硬規則**：12/5 之後不再改方法；12/10 之後不再開新實驗。任何一項延誤時，先砍加分項（T³VF → Randomized 對照 → LeWM 的 TwoRoom），不砍主實驗。

## meow 的限制（只適用於 C 在 meow 上的工作）
- meow：6 張 GPU（4× RTX 4090、2× RTX 3090，各 24 GB），**全系共用**。快照顯示 6 張中有 4 張已被別人佔掉 13–21 GB，**實際可用的通常只有 1–2 張**。
- 每人每天 24 GPU-hr，以**持有 GPU context 的時間**計算；RAM 30 GB；CPU 1600%。
- 所有 GPU 剩餘記憶體都 < 3 GiB 時，用量最大的人會被砍掉 → **我們的單一程序 VRAM 目標 ≤ 10 GB**。
- 模擬器渲染也會佔用 GPU context（快照中別人的模擬評測，每個渲染 worker 約 0.9 GB）。

## ~~總預算：120 GPU-hr~~（2026-11-24 起只作為 meow 上的配額預算；A、B 機器以牆鐘時間規劃，見上方時程）
| 項目 | 上限 | 說明 |
|---|---|---|
| 階段 0：環境、量測、重現 | 15 | 人工 |
| A. Frozen 策略的 rollout 蒐集（一次性） | 25 | 所有離線實驗共用這份資料 |
| B. 離線重播實驗（H1、H2、消融、所有 baseline） | 30 | GPU 只用來跑模型 forward/backward，不跑模擬器 |
| C. 閉迴路確認（只跑 Naive-TTT 與 Adapt-or-Alarm） | 20 | |
| D. 第二個模型：LeWorldModel | 15 | 訓練 + 評測 |
| 緩衝 | 15 | |

- 單輪實驗上限：**3 GPU-hr**；每日上限：**16 GPU-hr**。
- 某一項用完上限就停止該項，在 notes.md 說明原因，**不可以挪用其他項目的預算**（要挪用需由人類修改本檔）。

## 測試平台
| 角色 | 模型 | 環境 | 狀態 |
|---|---|---|---|
| 主要 | LiLa-WAM 官方 RoboTwin 2.0 checkpoint（0.5B，推論約 85 ms/chunk @ 4090）→ `/tmp2/$USER/ckpt/lila_robotwin/` | RoboTwin 2.0 | ✓ 2026-11-22 確認：含 `future_feat_decoder`（79 個 tensor、38.8M 參數；300 個 query = 20×15 patch，為 patch 級預測）。checkpoint 為 epoch 4，可訓練參數共 212M，**不含 DINOv3 權重**，DINOv3 需另外下載 |

**已確認的實作細節**（來自官方 config，與論文筆記不同處以此為準）：
- DINOv3 取倒數第 12、8、4 層特徵（concat 融合）；foresight 監督目標是**倒數第 4 層**的 patch 特徵
- 影像 320×240，patch 16 → 20×15 = 300 個 patch；action chunk 32、執行 16、Δ = 32
- task condition 目錄為 `./data-500-taskcond`（以 checkpoint 附的 config.yaml 為準）
- meow1 連不到 ModelScope；權重改從官方 Google Drive 鏡像下載
| 第二（泛化） | LeWorldModel（15M，單 GPU 數小時可訓練） | PushT / TwoRoom（模擬器跑在 CPU） | TODO：確認官方程式碼 |
| 加分項（2026-11-24） | T³VF / Mantis（github.com/sangwu99/T3VF） | LIBERO-Plus | 只在 A 搶到 5090 或 B 的 A6000 有空時進行；**12/1 前沒有大 VRAM GPU 就放棄**。若完成，可同時作為第二個 policy 型平台與原作者實作的 T³VF baseline |

Foresight 取得方式（LiLa-WAM）：打開 `use_future_feat`，呼叫 `model.future_feat_decoder(cond_tokens)` 得到 patch 級預測，再與 Δ 步後的 DINOv3 特徵比較。

## 階段 0：量測（人工，決定後面所有的 N）
必須先量到下面四個數字，填進這裡：
- `T_ep`：單一 RoboTwin episode 的牆鐘時間（秒）= **約 50–130 秒，依任務而定**（2026-11-22 實測：stamp_seal 約 50、beat_block_hammer 約 49、place_dual_shoes 約 114、open_microwave 約 129；失敗的 episode 會跑滿 step 上限，所以比較慢）
- `C_ep`：跑一個 episode 時持有的 GPU context 數（模型 + 渲染）= **2 個**（所選 GPU 上 1 個 C+G，GPU 0 上 1 個 6 MiB 的 G）。**實測配額倍數 m ≈ 4.2–4.4**：純 CUDA 程序 m ≈ 1.2；只跑 SAPIEN 光追渲染、不載模型的程序 m ≈ 4.2。也就是說，倍數來自渲染程序本身，無法用減少 worker 數解決（細節見 notes.md）
- `VRAM`：模型 + 渲染的峰值 VRAM = **約 6.4 GB**（符合 ≤ 10 GB）
- `F_ep`：每個 episode 存下的特徵大小（MB）= TODO（確認 `df /tmp2` 放得下）

**Episode 數的換算**：可負擔的 episode 數 = 預算(GPU-hr) × 3600 ÷ (T_ep × m)，m ≈ 4.3。
實測後的估計：T_ep 取 80 秒時，每個 episode 約 0.1 GPU-hr，**A 項的 25 GPU-hr 約可跑 250 個 episode**（原本以 m = 1 估計的 1500 個不成立）。

**m ≈ 4.3 帶來的執行限制**
- 「單輪 ≤ 3 GPU-hr」換算成牆鐘時間約 **40 分鐘**：模擬類的實驗呼叫 `run_gpu.sh` 時 `<hours>` 一律設 **0.7**，靠逐 episode 續跑接著跑下一輪
- 「每日 ≤ 16 GPU-hr」換算成模擬牆鐘時間約 3.7 小時/天
- 開跑前先用 `ws-status` 確認剩餘配額；計算 GPU-hr 一律以 `ws-status` 的配額差為準，不用牆鐘時間

## A. Rollout 蒐集 —— 2026-11-24 修訂（在 B 的 3090 上錄製，取代下方 11-22 版的規模）
- **任務 4 個**：place_dual_shoes、open_microwave、stamp_seal，再加 1 個（從 place_a2b_left、move_stapler_pad 中選，先錄 20 個 episode 確認成功率在 50–80%）
- **情境 5 個**：Clean、Global shift、Local shift、Mixed（shift + action noise）各 **80** 個 episode；Randomized 分佈內對照組 **40** 個
- **總量**：4 × (4 × 80 + 40) = **1,440 個 episode**。以每個 episode 約 90 秒估算，一張 3090 約 36 小時；A 有空檔時可分擔一個任務
- **失敗數門檻恢復為每個情境至少 40 個**（跨任務合併）。成功率 60–75% 時，每個情境約有 80–130 個失敗
- **錄製順序**：Clean → Mixed → Global → Local → Randomized，讓停損 0、2、1 依序盡早判定
- **Seed 清單固定**：每個任務 × 情境的環境 seed 清單在錄製前產生並存檔（`collect/seeds.json`），C 項 closed-loop 的前 40 個 episode 必須使用同一份清單，No-TTT 才能和其他方法做配對比較
- **儲存方案（磁碟未確認）**：目前的 `collect_rollouts.py` 每個 episode 約 50 MB（img、feat、pred_last、pred_t1、cond、attention），1,440 個約 70 GB。若磁碟不夠，改用精簡模式：只存 `img`、`state`、`chunk_raw`、`chunk`、`dit_attn`、`adapter_attn`，並改用 `np.savez_compressed`；`feat` 與預測在重播時由 meow 重新計算（重播本來就要在每次 TTT 更新後重算預測）。精簡模式估計每個 episode 約 5–10 MB。**此改動需人類確認後再改程式**

## （舊版）A. Rollout 蒐集（Frozen 策略，一次性）—— 2026-11-22 依實測縮小（人類決定）
- **任務（3 個，階段 0 都已驗證與論文吻合）**：place_dual_shoes（實測 60%／論文 60%）、open_microwave（70%／66%）、stamp_seal（82%／72%，11 個 episode）
- **情境縮成 3 個**：Clean、偏移（全域與局部各佔一半）、混合（偏移 + 動作雜訊）。Randomized 分佈內對照組不另外蒐集
- **每格 episode 數 N**（每個任務 × 每個情境）= floor(22 × 3600 ÷ (9 × T_ep × m))。保留 3 GPU-hr 給特徵存檔的額外開銷和重跑。T_ep 必須在**空閒 GPU** 上用第一批 Clean 重新量（階段 0 的量測跑在別人佔 99% 的 GPU 上，可能高估）。T_ep = 80 秒時 N ≈ 25，總計約 225 個 episode
- **2026-11-22 實測與決定的 N**：蒐集程式 `collect/collect_rollouts.py` 只在策略要產生新 chunk 時渲染頭部相機。已驗證送進模型的影像與官方 `get_obs()` 逐像素相同（最大差 0），所以模型輸入完全不變。place_dual_shoes 跑 25 個 episode 用了 21 分鐘、1.21 GPU-hr（m ≈ 3.4），**每個 episode 約 175 秒配額 ≈ 0.049 GPU-hr（含專家預檢）**。代入公式得 **N = 50**（3 個任務 × 3 個情境 × 50 = 450 個 episode，約 22 GPU-hr）
- **分批蒐集，讓停損盡早觸發**：
  1. Clean（3 個任務 × N）→ 只用 CPU 算停損 0。不通過就 STOP，A 項剩下的預算不再花
  2. 混合（3 × N）→ 跑 B 項的 No-TTT 與 Naive-TTT 重播（只用 GPU 跑模型、不開模擬器），判定停損 2
  3. 偏移（3 × N）→ 判定停損 1
- **失敗數不足的處理**：目標是每個情境合計至少 30 個失敗（原本是 40）。不足時在 notes.md 記錄實際失敗數和 CI 寬度，**不可以自行加跑**，由人類決定要不要從緩衝挪預算
- C 項（20 GPU-hr）也會遇到同樣的 m，原本的 2 種方法 × 2 個情境 × 3 個任務 × 40 個 episode 跑不完。**待 A 項跑完後由人類決定 C 項怎麼縮**
- **重要修正**：LiLa-WAM 每個任務用 50 筆 clean + **500 筆 randomized** 示範訓練（Clean 90.48 vs Random 89.04），所以 **RoboTwin Randomized 是分佈內（in-distribution）**，不能當良性偏移。它改當作**分佈內對照組**。
- 良性偏移（OOD）改用渲染後的影像擾動，分成兩類：
  - **全域偏移（global）**：色溫/亮度、模糊、高斯雜訊。這類偏移落在與任務無關的區域，對殘差分解比較有利。
  - **局部偏移（local）**：目標物附近加入干擾物、目標物材質改變。偏移落在**任務相關區域**，是殘差分解的壓力測試，避免結果偏袒我們的方法。
- ~~情境 × 每個任務的 episode 數：Clean 100、全域 80、局部 80、混合 80~~（m ≈ 4.3，已由上方的 N 取代）
- **統計功效**：停損門檻不變（0.65、15%、0.05，全部用 95% CI）。報告時附上每個情境的失敗數和 CI 寬度
- 每個 chunk 存下：patch 級 foresight 預測、Δ 步後的實際特徵（fp16）、動作 chunk、action token 注意力、`cond_tokens`、成功/失敗與失敗時間點
- **輸出要能續跑**：一個 episode 一個檔案，程序被砍掉後可以從最後一個完成的 episode 接著跑
- 模型只載入一次，**模擬 worker = 1 個**（每個渲染程序都會產生約 4 倍的配額消耗，多開 worker 不會更省）
- `F_ep` 估計：每個 chunk 存 300 patch × 1024 維 × fp16 × 2（預測 + 實際）≈ 1.2 MB，每個 episode 約 25 個 chunk ≈ 30 MB，225 個 episode ≈ 7 GB。/tmp2 目前還剩 938 GB，放得下

## B. 離線重播（H1 的主要證據；H2 的消融與調參）
**定位（2026-11-24 修訂）**：Monitoring 論文（ActProbe、FIPER、PATCH、RESCUE）以錄製軌跡上的離線評估為標準。H1 問的是「TTT 是否讓監控變差」，replay 讓所有方法面對**完全相同的 episode**，才能把「監控變差」和「失敗種類改變」分開，因此 **replay 是 H1 的主要證據**，closed-loop 的 Naive-TTT vs. No-TTT 作為輔助。H2 則以 C 項 closed-loop 為主，replay 結果只用於消融、超參數選擇（只用驗證切分），以及只能離線比較的 baselines。

**做法**：沿著存下的 episode 串流依序做 TTT 更新（只更新 adapter queries），每次更新後重新計算後續 chunk 的殘差與監控分數。不同 episode 互相獨立，可以**批次平行**處理。

**為什麼可以這樣做**：Frozen 策略的狀態序列固定，只改變監控和 TTT 規則，等於是**控制變因的實驗**，正好用來量測 H1。缺點是看不到 TTT 改變動作之後的閉迴路效果，所以由 C 項補上。

**重播的已知偏差（必須在報告中說明）**
- 重播時動作是記錄下來的，**TCE 不會受 TTT 影響**。因此 TCE 閘門在離線結果中「天生免疫」，這是重播造成的，不是方法的優點。凡是 TCE 相關的結論，都要等 C 項閉迴路驗證後才能下。
- adapter 更新之後，策略原本會輸出的動作也會改變，但重播看不到這一點。
- 任務相關權重 w 一律用**未更新的原模型**計算，避免 TTT 改變注意力之後，相關性的定義跟著漂移。

比較的方法（全部在離線重播中執行）：
| 名稱 | TTT 規則 | 監控用的殘差 |
|---|---|---|
| No-TTT | 無 | 原模型 |
| Naive-TTT | 所有 patch、所有轉移 | 適應後的模型 |
| Frozen-Monitor（殺手 baseline） | 同 Naive-TTT | 不更新的原模型（額外成本：一次 adapter + DiT forward，約 0.2B 參數，不是兩倍） |
| T³VF-style gate | 動作變異數低於分位數才更新 | 適應後的模型 |
| VANE-style focus | 只用注意力最高的 32 個 token | 適應後的模型 |
| Juno-style dynamics | 全部轉移（含失敗） | 適應後的模型 |

T³VF、VANE、Juno 三者是**在 LiLa-WAM 上依論文描述重新實作的規則**，不是原始程式，報告中一律標為 "-style"。
| **Adapt-or-Alarm** | 只用低相關 patch；失敗分數超過閾值的轉移不進 buffer | 失敗成分 |
| **Adapt-or-Alarm + TCE 閘門** | 同上，再排除 TCE 超過閾值的轉移 | 失敗成分與 TCE 融合 |
| ActProbe-TCE（監控 baseline） | 不涉及（只是監控方式） | 無監督：TCE + split conformal |
| ActProbe-probe（監控 baseline） | 不涉及 | 有監督：TCE、ACM → LSTM–MLP 探針（用 A 項的成敗標籤，只用訓練切分） |

**TCE（來自 ActProbe）**：相鄰兩個 chunk 重疊段的動作 MSE。LiLa-WAM 的 chunk H=32、每次執行 s=16，重疊 16 步，可以直接計算。
- 用途 1：**跨訊號閘門**。TTT 更新的是 foresight 殘差，用殘差自己決定哪些片段能進 TTT 會形成循環；TCE 位在動作空間，TTT 不會直接壓低它。
- 用途 2：**警報融合**。TCE 擅長抓猶豫、抖動；殘差擅長抓動作平滑但語意錯誤的失敗。TCE 在下一次推論就能算，殘差要等 Δ=32 步。
- 用途 3：**第二個殺手 baseline**。如果 ActProbe 在良性偏移下就不太誤報、偵測也夠準，用 foresight 殘差發警報的必要性就會被質疑。
- 全部只需要 A 項存下的動作 chunk，**一律在 CPU 上計算**，不增加 GPU 預算。

消融（B 項）：
- TTT 閘門：只用殘差 · 只用 TCE · 兩者並用
- 警報來源：只用殘差失敗成分 · 只用 TCE · 兩者融合

- 每種設定跑 **3 個 seed**（TTT 的初始化與資料順序）
- 離線階段能量測的指標：失敗偵測 AUROC、F1@T-det≤0.3、良性偏移下的誤報率、校準漂移、**foresight 預測誤差（作為適應程度的代理指標）**
- C 項閉迴路另外量測 **TCE 的校準漂移**：TTT 會改變動作，TCE 的分佈也可能跟著改變

## 停損（全部用 A + B 判定，最多花約 40 GPU-hr 就能做出決定）
所有判定都要用 **episode 層級 bootstrap 的 95% 信賴區間**，不能只看點估計。
- **停損 0（監控本身可用）**：No-TTT 的殘差在 Clean 情境的失敗偵測 AUROC ≥ 0.65（CI 下界 > 0.5）？
  - 如果沒有：殘差本來就抓不到失敗，「失明」無從談起 → STOP。LiLa-WAM 論文圖 6 顯示，把動作整段換掉後預測特徵的 cosine 仍約 0.85，代表預測可能主要由視覺脈絡決定，這個風險是真實的
- **停損 1（Frozen-Monitor 誤報）**：在全域與局部偏移情境下，名目誤報率 5% 的閾值，實際誤報率是否 ≥ 15%？
  - 如果沒有：凍結副本就夠用，H2 的動機不成立 → 建立 STOP 檔，寫明數據
- **停損 2（H1 失明）**：在混合情境下，Naive-TTT 重播之後，失敗偵測 AUROC 是否比 No-TTT 下降 ≥ 0.05，**而且下降量的 95% CI 不含 0**？
  - 如果沒有：H1 不成立，這是有效的負面結果 → STOP。同時回報 SNR 提升與吸收失敗兩個效應各自的大小
- 三個都通過才能進入 C 項與 D 項

## C. Closed-loop 主實驗 —— 2026-11-24 修訂（H2 的主要證據；在 B 的 3090 上執行，A 有空檔時分擔）
**定位**：TTT 方法論文（T³VF、VANE、SALT）都以 closed-loop 成功率作為主要結果，所以 **H2「Adapt-or-Alarm 保住適應效益並維持偵測能力」必須以 closed-loop 結果為主**，replay 只作為消融與調參的依據。
- **4 種會改變 policy 的方法**：Naive-TTT、T³VF-style、Adapt-or-Alarm、Adapt-or-Alarm + TCE。No-TTT 沿用 A 項資料；**Frozen-Monitor 不改變 policy，直接用 Naive-TTT 的 closed-loop 資料計算**，不必另跑
- 情境：**Global shift、Local shift、Mixed**；4 個任務；每格 40 個 episode；**2 個 seed**
- **Paired seeds**：所有方法（含 A 項的 No-TTT）使用相同的環境 seed 清單，每個 episode 的初始場景一致；方法間比較用配對檢定（paired bootstrap），不用獨立樣本比較
- 總量：4 × 3 × 4 × 40 × 2 = **1,920 個 episode**。TTT 反傳約多 30% 時間，一張 3090 約 2.6 天；A 分擔時約 1.5 天
- 指標：成功率、失敗偵測 AUROC、F1@T-det≤0.3、benign shift 下的 false alarm rate、TCE 的校準漂移、介入價值（RESCUE 式，算進 false alarm 成本的淨成功率）
- 12/6 開始、12/10 截止。**12/5 方法凍結延誤一天，這裡就少一天**。時間不足時依序砍：第 2 個 seed → T³VF-style → Local shift 情境

### Replay 與 closed-loop 的一致性檢查（2026-11-24 新增）
- Naive-TTT 與 Adapt-or-Alarm 兩邊都有結果：比較 replay 量到的 AUROC 變化與 closed-loop 量到的是否一致（方向相同、差距在 CI 內）
- 報告中以一張表呈現。**若一致**，只在 replay 中比較的 baselines 與消融（VANE-style、Juno-style、ActProbe 等）可以據此引用；**若不一致**，報告中所有只有 replay 的結論都要標註為「僅離線」，不可推論到 closed-loop

## （舊版）C. 閉迴路確認（最少量）
- 只跑 Naive-TTT 與 Adapt-or-Alarm（No-TTT 直接沿用 A 項的資料）
- 情境：全域偏移、混合；每個任務各 40 個 episode（依 T_ep 縮放）；1 個 seed，用 episode 層級的 bootstrap 算信賴區間
- 必須在這裡驗證 TCE 閘門：閉迴路下 TTT 會改變動作，TCE 不再天生免疫
- 指標：成功率，以及閉迴路下的偵測 AUROC
- 論文中要寫清楚：其他 baseline 只做了離線重播（這是運算資源造成的限制）

## D. 第二個模型：LeWorldModel
- 在 PushT（必要時加 TwoRoom）訓練 LeWM，用 CEM 規劃產生成功與失敗
- 偏移：顏色、背景變化；TTT：用 latent 預測 loss 更新 predictor（AdaJEPA 式）
- 重做停損 2 的量測，以及 Naive-TTT vs. Frozen-Monitor vs. Adapt-or-Alarm 的比較
- 模擬器跑在 CPU，GPU 只用在模型上

## 允許自動迭代的範圍
- B 項中所有離線設定：殘差分解公式、時間視窗、相關權重來源、門檻、TTT 超參數（每個 baseline 給**相同的調參次數**）、conformal 設定
- 偏好 CPU：殘差分解與監控分數只需要存下來的特徵，**一律在 CPU 上計算**；只有 TTT 的 forward/backward 才用 GPU

## 不允許
- 在閉迴路下跑 A、C、D 以外的實驗
- 修改主幹權重（TTT 只能更新 adapter queries）
- 修改評估指標、測試集切分、停損門檻、預算
- 用測試集的成功/失敗標籤挑超參數（只能用另外切出的驗證 episode）
- 在 meow 上同時開兩個以上的 GPU 程序，或模擬 worker 超過階段 0 決定的數量（A、B 的機器不受此限，但每張卡只跑一個錄製程序）
- 12/5 之後修改方法或超參數；12/10 之後開新實驗

## 完成條件
- 任一停損觸發：STOP，寫明數據與建議
- 或者（2026-11-24 修訂）：完成以下各項，並在 notes.md 寫好結論草稿；T³VF 為加分項，不影響完成判定
  - H1：B 項 replay 比較表（5 種情境 × 10 種方法與監控 baseline × 3 seeds），分別報告 SNR gain 與 failure absorption
  - H2：C 項 closed-loop 主表（4 種方法 × 3 種情境 × 2 seeds，paired seeds）
  - Replay 與 closed-loop 的一致性檢查表
  - 消融表、D 項 LeWM 結果
