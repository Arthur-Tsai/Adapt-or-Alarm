# G0-Mixed decision criteria（pre-registered）

> **狀態**：成員 C 起草（2026-12-03）；**2026-12-08 修訂並定案**，A、B、C 同意（issue #9）。修訂內容見第 8 節。
> 修訂時尚未計算任何 Mixed 資料的 residual 或 AUROC（B 已錄好的 move_stapler_pad 只看了成敗、end_step 與 onset 時間點）。
> **規則**：本檔必須在看到任何 Mixed 錄製資料**之前**定案；commit 時間即為登錄時間。看到 Mixed 資料後，decision criteria、指標、window、門檻一律不得修改。若需修改，只能在看資料前修改，並在 `docs/decisions.md` 記錄原因。

## 1. 為什麼要重測
G0 在 Clean 上未通過（AUROC 0.481，見 `wam-research/results/g0_2026-12-03.md`）。exploratory 檢查顯示，Clean 的失敗多是「差一點就成功」：畫面與動作都和成功非常相似，連不依賴 residual 的 TCE 也是隨機水準。因此 Clean 上的 G0 無法區分兩種解釋：

- (a) foresight residual 本身不含失敗資訊；
- (b) Clean 的失敗本身就難以被任何監控方法偵測。

G0-Mixed 在**有明顯失敗事件**的資料上重測，用來區分 (a) 與 (b)。原本的 G0（Clean）結果保留為「未通過」，不會被覆蓋。

## 2. 資料
- **scenario**：proposal 4.3 節的 Mixed（Shift 的 image perturbation 加上 action noise），由成員 A 的 perturbation code 產生。
- **模型**：凍結的 LiLa-WAM（No-TTT），與 Clean 錄製相同的 checkpoint、config 與 OIDN 修正後的渲染。
- **任務與數量**：place_dual_shoes、stamp_seal、open_microwave，以及第四個任務（move_stapler_pad，A、B 已同意，C 確認後納入）。每任務 80 個 episode，seed 與同任務的 Clean 相同（錄製前複製 Clean 的 `progress.json`）。
- **錄製機器**：同一任務的所有 scenario 在同一台機器上錄。前三個任務在 C 的機器上錄（沿用 C 的 Clean）；move_stapler_pad 的四個 scenario 都在 B 的 RTX 3090 上錄（B 的 Clean）。
- **perturbation 參數**：image perturbation 與 action noise 的強度在錄製前寫進 `docs/decisions.md`，整批錄製固定不變。

## 3. 前提條件（不看 AUROC 就能檢查；不滿足就先補資料，不判定）
1. **失敗數 ≥ 40**（所有任務合計）。不足時，每個任務再加錄 40 個 episode，直到滿足為止。
2. **Mixed 的合計 success rate 比 Clean 低至少 10 個百分點**（各任務與自己的 Clean 比較後合計：前三個任務的 Clean 為 165/240 = 68.8%；納入 move_stapler_pad 後為 217/320 = 67.8%）。這是為了確認 action noise 真的造成額外的失敗，而不只是重現 Clean 那種「差一點就成功」的失敗。不滿足時，由 A 提高 action noise 強度並重錄；提高的幅度在看 AUROC 之前決定。

## 4. 主要指標與門檻（與原 G0 完全相同，只換資料）
- 程式：`wam-research/analysis/g0.py`，`--root` 指向 Mixed 資料。
- 分數：r_k = 1 − 所有 patch 平均 cos(pred_t1[k], feat[k+2])；episode 分數 = k = 0..10 的最大值。
- 失敗為正類的 AUROC；95% CI 用 2000 次 episode 層級 bootstrap（seed 0）。
- **通過條件（2026-12-08 修訂）：以下兩項都要成立。**
  1. pooled 主要指標：AUROC ≥ 0.65，且 95% CI 下界 > 0.5（與原 G0 相同）。
  2. **same-task、still-running AUROC 的 95% CI 下界 > 0.5**（定義見第 4.1 節）。
- 只有第 1 項通過、第 2 項未通過時，判定為**未通過**：表示 pooled 的偵測能力可能來自任務差異（task prior）或 episode 長度（clock confound），而不是 episode 內的失敗資訊。

### 4.1 same-task、still-running AUROC
程式：`wam-research/analysis/g0_same_task.py`（成員 A，PR #12），方法改編自 actprobe-revisited 的 pooled / within-task 評估。
1. **residual**：與 `g0.py` 相同，r_k = 1 − 所有 patch 平均 cos(pred_t1[k], feat[k+2])。
2. **各任務固定的 window W_g**（residual 個數）：W_g = min(11, ceil(Q1_g / 16) − 2)，Q1_g 為該任務 Clean 成功 episode end_step 的下四分位數，使 Clean 至少四分之三的成功 episode 被納入。
   - open_microwave **10**（Q1 = 189）、place_dual_shoes **11**（Q1 = 207）、stamp_seal **6**（Q1 = 127）：C 的 Clean 3 × 80。
   - move_stapler_pad **7**（Q1 = 135）：B 的 Clean 1 × 80。
   - 判定前，C 用原始資料以同一規則重算前三個任務的 Q1；數字若不同，以規則算出的值為準，並在計算任何 Mixed AUROC 之前記錄於 `docs/decisions.md`。
3. **still-running**：episode 至少有 W_g 個 residual（n_chunks ≥ W_g + 2）才納入；分數 = 前 W_g 個 residual 的最大值。
4. **AUROC**：只算同一任務內的 failure–success pair，Σ_g U_g / Σ_g（失敗數 × 成功數），平手算 0.5。只依賴任務的分數恰好得到 0.5。
5. **95% CI**：各任務內對 episode 有放回地重抽 2000 次（seed 0），重抽後再套用第 3 點的篩選，取百分位區間。
6. 一併報告（不影響判定）：pooled 主要指標中跨任務 pair 的比例、各任務 failure rate 查表的 pooled AUROC（task prior 的上限）、不套用 still-running 篩選的 same-task AUROC，以及同一套指標在已看過的 Clean 上的結果（僅供參考）。
7. **已知限制**：stamp_seal 的 W_g = 6 只涵蓋約前 128 步；若 action noise 造成的失敗較晚才出現，這項條件可能不過。這是條件本身的性質，事先接受。

## 5. 一併報告、但不影響通過與否的指標
1. 各任務的 AUROC。
2. 只看前 5 個 chunk（k = 0..4，且只納入每個 chunk 都存在的 episode）的 AUROC，用來排除 episode 長度差異。
3. 「照抄目前畫面」baseline（novelty）的 AUROC，以及 residual − novelty。
4. ActProbe 式 TCE、ACM（`analysis/tce_check.py`）。
5. 原則 D 的 H 區平均 residual（`analysis/g0_explore.py`）。
6. 每個任務 3 個失敗 episode 的畫面範例，比照 `g0_failure_examples.png`。

## 6. 事先寫定的解讀規則
| 結果 | 解讀 | 後續 |
|---|---|---|
| 通過（第 4 節兩項都成立），且 residual 的 AUROC 比 novelty 高 ≥ 0.05、差值的 95% CI 不含 0 | residual 含有「畫面變化」以外的失敗資訊；Clean 未通過主要是因為失敗難以監控（解釋 b） | 繼續 A–D 的比較，以 Mixed、Shift、Onset 為主；Clean 只用於 threshold 校準 |
| 通過，但 residual 沒有明顯高於 novelty | residual 能偵測明顯的失敗事件，但資訊主要來自畫面變化（回應助教的疑問） | 繼續比較，但報告中 residual 的意涵改述為「畫面偏離典型的成功過程」 |
| 通過，但 k = 0..4 的 AUROC < 0.55 | 偵測可能只發生在後段，或受 episode 長度影響 | 繼續比較，但結果標註此限制，並在報告中討論偵測時機 |
| 未通過，但 TCE 的 AUROC ≥ 0.65 | 失敗事件可被偵測，但 residual 偵測不到（解釋 a） | 轉為方向 (1)：報告 residual 不是失敗 signal 的負面結果，並以 TCE 作對照 |
| 未通過，TCE 也未達 0.65 | 在這個模型與任務上，失敗本身難以從畫面或動作監控 | 轉為方向 (1)，並在報告中說明監控本身的困難 |

## 7. 時程
- 判定在四個任務的 Mixed 都錄完、前提條件滿足後立即進行（原目標 12/6，已延後；新日期見 `docs/decisions.md`）；與 G2 使用同一批 Mixed 資料。
- 判定結果、數字與解讀寫進 `docs/decisions.md` 與 `wam-research/results/`。

## 8. 修訂紀錄
- **2026-12-08**：加入 same-task、still-running 條件（第 4 節第 2 項與第 4.1 節），並納入第四個任務與錄製機器的安排。
  - 理由：Mixed 下各任務的失敗率差異大（tuning 時 stamp_seal 下降多、place_dual_shoes 幾乎不變），pooled AUROC 可能只靠任務差異或 episode 長度就超過 0.65。依據 A 的 actprobe-revisited 分析。
  - 同意：A、B、C（issue #9；A 12/4、B 12/7、C 12/8）。
  - 修訂時尚未對任何 Mixed 資料計算 residual 或 AUROC。
