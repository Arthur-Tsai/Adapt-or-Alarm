# G0-Mixed decision criteria（pre-registered）

> **狀態**：成員 C 起草（2026-12-03），**待 A、B 確認是否採用待決定區的方向 (4)**。
> **規則**：本檔必須在看到任何 Mixed 錄製資料**之前**定案；commit 時間即為登錄時間。看到 Mixed 資料後，decision criteria、指標、window、門檻一律不得修改。若需修改，只能在看資料前修改，並在 `docs/decisions.md` 記錄原因。

## 1. 為什麼要重測
G0 在 Clean 上未通過（AUROC 0.481，見 `wam-research/results/g0_2026-12-03.md`）。exploratory 檢查顯示，Clean 的失敗多是「差一點就成功」：畫面與動作都和成功非常相似，連不依賴 residual 的 TCE 也是隨機水準。因此 Clean 上的 G0 無法區分兩種解釋：

- (a) foresight residual 本身不含失敗資訊；
- (b) Clean 的失敗本身就難以被任何監控方法偵測。

G0-Mixed 在**有明顯失敗事件**的資料上重測，用來區分 (a) 與 (b)。原本的 G0（Clean）結果保留為「未通過」，不會被覆蓋。

## 2. 資料
- **scenario**：proposal 4.3 節的 Mixed（Shift 的 image perturbation 加上 action noise），由成員 A 的 perturbation code 產生。
- **模型**：凍結的 LiLa-WAM（No-TTT），與 Clean 錄製相同的 checkpoint、config 與 OIDN 修正後的渲染。
- **任務與數量**：與 Clean 相同的任務（place_dual_shoes、stamp_seal、open_microwave；第四個任務若已選定則一併納入），每任務 80 個 episode，seed 從 100000 起，與 Clean 相同。
- **perturbation 參數**：image perturbation 與 action noise 的強度在錄製前寫進 `docs/decisions.md`，整批錄製固定不變。

## 3. 前提條件（不看 AUROC 就能檢查；不滿足就先補資料，不判定）
1. **失敗數 ≥ 40**（所有任務合計）。不足時，每個任務再加錄 40 個 episode，直到滿足為止。
2. **Mixed 的合計 success rate 比 Clean 低至少 10 個百分點**（Clean 合計為 68.8%，即 165/240）。這是為了確認 action noise 真的造成額外的失敗，而不只是重現 Clean 那種「差一點就成功」的失敗。不滿足時，由 A 提高 action noise 強度並重錄；提高的幅度在看 AUROC 之前決定。

## 4. 主要指標與門檻（與原 G0 完全相同，只換資料）
- 程式：`wam-research/analysis/g0.py`，`--root` 指向 Mixed 資料。
- 分數：r_k = 1 − 所有 patch 平均 cos(pred_t1[k], feat[k+2])；episode 分數 = k = 0..10 的最大值。
- 失敗為正類的 AUROC；95% CI 用 2000 次 episode 層級 bootstrap（seed 0）。
- **通過條件：AUROC ≥ 0.65，且 95% CI 下界 > 0.5。**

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
| 主要指標通過，且 residual 的 AUROC 比 novelty 高 ≥ 0.05、差值的 95% CI 不含 0 | residual 含有「畫面變化」以外的失敗資訊；Clean 未通過主要是因為失敗難以監控（解釋 b） | 繼續 A–D 的比較，以 Mixed、Shift、Onset 為主；Clean 只用於 threshold 校準 |
| 主要指標通過，但 residual 沒有明顯高於 novelty | residual 能偵測明顯的失敗事件，但資訊主要來自畫面變化（回應助教的疑問） | 繼續比較，但報告中 residual 的意涵改述為「畫面偏離典型的成功過程」 |
| 主要指標通過，但 k = 0..4 的 AUROC < 0.55 | 偵測可能只發生在後段，或受 episode 長度影響 | 繼續比較，但結果標註此限制，並在報告中討論偵測時機 |
| 主要指標未通過，但 TCE 的 AUROC ≥ 0.65 | 失敗事件可被偵測，但 residual 偵測不到（解釋 a） | 轉為方向 (1)：報告 residual 不是失敗 signal 的負面結果，並以 TCE 作對照 |
| 主要指標與 TCE 都未通過 | 在這個模型與任務上，失敗本身難以從畫面或動作監控 | 轉為方向 (1)，並在報告中說明監控本身的困難 |

## 7. 時程
- 判定在 Mixed 錄製完成、前提條件滿足後立即進行，目標日期 12/6；與 G2 使用同一批 Mixed 資料。
- 判定結果、數字與解讀寫進 `docs/decisions.md` 與 `wam-research/results/`。
