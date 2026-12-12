# G0-Inject decision criteria（pre-registered）

> **狀態**：成員 C 起草（2026-12-12），**待 A、B 同意**。三人同意並記入 `docs/decisions.md` 之後生效。
> **規則**：本檔必須在任何正式 Inject 錄製**之前**定案；commit 時間即為登錄時間。定案之後，指標、window、門檻、CI 的算法與解讀規則一律不得修改；若需修改，只能在計算任何 Inject 的 residual 或 AUROC 之前，並在 `docs/decisions.md` 記錄原因。
> **起草時已知的資料**：只有可行性檢查（`wam-research/results/inject_feasibility_2026-12-10.md`，每格 20 個 episode）的成敗、物理檢查與 episode 長度；**沒有對任何 Inject 資料計算過 residual、novelty 或 AUROC**。可行性檢查的資料不用於判定。
> **不改變任何已登錄的判定**：G0、G0-Mixed 維持未通過；G2-Mixed、D2、D5 的標準不受影響。

## 1. 要回答的問題
`docs/plan_revision_2026-12-10.md` 第 4 節：當失敗由明確的物理事件造成時，No-TTT 的 foresight residual 能不能在事件發生後偵測到？而且這個偵測要**超出「畫面變了」本身**。

通過 → 依計畫第 5 節，在 Inject 上做 RQ1（monitor blinding）與 RQ2（原則 A、B、D）。未通過 → 第三部分不做，結果併入第一部分的負面結論。

## 2. 資料
- **Inject**：`inject_config.yaml`（status: frozen，`docs/decisions.md` 2026-12-10 條目）。displace；open_microwave 為 `joint_reset`。事件在第 s 步的動作送進模擬器之前套用，s 與同 seed 的 Onset 開始步相同。
- **Clean**：已錄好的同任務 Clean，作為對照。
- **任務與數量**：place_dual_shoes、stamp_seal、open_microwave、move_stapler_pad，每任務 80 個 episode，錄製前複製同任務 Clean 的 `progress.json`，seed 與 Clean 相同。
- **機器（同機器規則）**：前三個任務的 Inject 在 C 的機器上錄，對照 C 的 Clean；move_stapler_pad 的 Inject 在 B 的 RTX 3090 上錄，對照 B 的 Clean。
- **四個任務都到齊才判定。** 只有部分任務時，結果標「初步」，不作判定。
- 模型：凍結的 LiLa-WAM（No-TTT），與 Clean、Mixed 相同的 checkpoint。

## 3. 定義
- **residual**：r_k = 1 − 300 個 patch 平均 cos(pred_t1[k], feat[k+2])，與 `g0.py`、G0-Mixed 相同（錄製時存的 `pred_t1`）。一個有 n 張畫面的 episode 只有 r_0 … r_{n−3}。
- **novelty**：nov_k = 1 − 300 個 patch 平均 cos(feat[k], feat[k+2])，即「預測畫面不變」的 baseline，與 `g0.py` 相同。
- **事件所在的 chunk**：k_e = floor(s / 16)，s 為 Inject episode meta 的 `event_step`。
- **Clean 的 s**：Clean 沒有事件，使用**同一個 seed** 的 Inject episode 的 `event_step`（兩者由同一個 seed 決定）。沒有同 seed Inject episode 的 Clean episode 不納入。
- **window**：r_{k_e − 1}、r_{k_e}、r_{k_e + 1}（W = 3）。r_{k_e − 1} 是第一個「預測在事件之前做出、目標畫面（第 k_e + 1 張）已看到事件」的 residual。
- **分數**：window 內 3 個 residual 的最大值；novelty 分數同樣是 window 內 3 個 nov 的最大值。

## 4. 納入規則
- **正類**：Inject 中失敗、`event_applied` 為真、而且**同 seed 的 Clean 成功**的 episode，也就是事件把成功變成失敗。
  - 理由一：事件沒有實際作用的 episode 不該算正類。open_microwave 的 `joint_reset` 在門還沒打開時什麼都不改變，但 `event_applied` 仍是真（可行性檢查 7/20）；這種 episode 與同 seed 的 Clean 逐步相同，它失敗就表示 Clean 也失敗，不是事件造成的。
  - 理由二：負類只取 Clean 成功的 seed，正類若包含 Clean 本來就失敗的 seed，兩邊的場景不同（可行性檢查的 72 個 Inject 失敗中有 23 個是這種 seed）。加上這個條件後，正類與負類來自同一批「沒有事件時會成功」的場景。
- **負類**：同任務 Clean 中成功的 episode。
- Inject 中成功的 episode（例如 open_microwave 事件發生時門還沒打開）、Clean 中失敗的 episode，以及同 seed 的 Clean 失敗的 Inject 失敗 episode **不參與判定**，只在第 7 節報告數量。
- **window 完整**：episode 至少要有 r_{k_e + 1}，也就是畫面數 n ≥ k_e + 4，且 k_e ≥ 1。不完整的 episode 不納入，並報告各任務被排除的數量。

## 5. 前提條件（不看 residual 就能檢查）
1. 四個任務合計，正類 ≥ 40 且負類 ≥ 40。
2. 不足時，每個任務用接下來的 seed 加錄 40 個（Inject 與 Clean 都要有同 seed），只看成敗決定。加錄一次後仍不足，記為 **inconclusive**，不做判定。

## 6. 主要指標與門檻
程式：`wam-research/analysis/g0_inject.py`（測試：`wam-research/tests/test_g0_inject.py`）。AUROC 與 pair 的算法直接呼叫 `analysis/g0_same_task.py` 的 `within_task`，未修改。

1. **AUROC（residual）**：只比較同一任務內的正類–負類 pair，Σ_g U_g / Σ_g（正類數 × 負類數），平手算 0.5。
2. **AUROC（novelty）**：同樣的 pair，分數換成 novelty。
3. **95% CI**：在各任務內，以 **seed** 為單位有放回地重抽 2000 次（numpy seed 0）；抽到的 seed 同時帶入它的 Inject 與 Clean episode，重抽後再套用第 4 節的納入規則。residual、novelty 與兩者的差值用**同一組重抽**，取 2.5 與 97.5 百分位。
4. **通過條件：以下兩項都要成立。**
   1. AUROC（residual）≥ **0.75**，且 95% CI 下界 > 0.5。
   2. AUROC（residual）− AUROC（novelty）≥ **0.05**，且差值的 95% CI 下界 > 0。
5. 兩項都成立 → **G0-Inject 通過**。其餘情況 → **未通過**。

## 7. 一併報告、不影響判定
1. 各任務的 AUROC（residual、novelty）與正類、負類、被排除的數量；Inject 成功、Clean 失敗的數量；因同 seed 的 Clean 失敗而不算正類的 Inject 失敗數量。
2. 不含 open_microwave（只有 displace）的三任務合計。open_microwave 的事件是 `joint_reset`，與物體位移不同，報告時分開呈現。
3. window 的敏感度：W = 1、2、4、5（同樣從 r_{k_e − 1} 起算），以及從 r_{k_e} 起算 W = 3；取平均而非最大值。
4. 事件前的對照：window 換成 r_{k_e − 4} … r_{k_e − 2}（目標畫面都在事件之前），兩組應接近 0.5；若明顯偏離 0.5，表示 Inject 與 Clean 在事件之前就不同，判定的解讀要附註。
5. residual 與 novelty 對事件時間的平均曲線（k − k_e = −4 … +4），正類與負類分開畫。
6. pred_last 的 residual（`g0.py` 的次要分數）。
7. **同 seed 配對**：對「Inject 是正類、而且同 seed 的 Clean 是負類」的 seed，算 Inject 的 window 分數減 Clean 的 window 分數（同一個 seed、同一個 window）。報告配對數、差值為正的比例與中位數，residual 與 novelty 各一組，並分任務列出。同一個 seed 的兩次執行在事件之前逐步相同，所以這個差值只反映事件的影響，不受場景差異或 residual 隨時間起伏的影響。
   - 同時報告事件前的對照 window（r_{k_e − 4} … r_{k_e − 2}）上兩次執行分數相同的比例。兩次執行在事件前一致時應為 100%；不是 100% 就表示 Inject 沒有重現同 seed 的 Clean，判定的解讀要附註。

## 8. 事先寫定的解讀規則
| 結果 | 解讀 | 後續 |
|---|---|---|
| 通過 | 失敗由明確的物理事件造成時，residual 能偵測，且超出畫面變化 | 依計畫第 5 節在 Inject 上做 RQ1、RQ2 |
| 第 1 項通過、第 2 項未通過 | residual 看得到事件，但資訊主要來自畫面變化，world model 的預測沒有提供額外資訊 | 第三部分不做；第一部分加上「明顯事件的偵測可由 novelty 取代」 |
| 第 1 項未通過 | 連明顯的物理事件都偵測不到 | 第三部分不做；第一部分的負面結論加強，配合 D1（動作依賴性）解釋原因 |
| inconclusive | 正類或負類不足 | 只報告數量與原因；第三部分不做 |

不論結果如何，D1–D5 的診斷照計畫進行。

## 9. 已知限制（事先接受）
1. **事件是人為的**：Inject 是受控的測試環境，回答「monitor 看得見時會怎樣」，不代表自然失敗。報告中明確說明。
2. **open_microwave 的事件不同**：`joint_reset` 是門被關回去，不是物體位移；事件發生時門還沒打開的 episode 不受影響、通常成功，不會進入正類。
3. **displace 的實際距離約 6–20 cm**：被夾住的物體要移較遠才離得開夾爪，可行性檢查已記錄。
4. **正類與負類來自不同 scenario**：負類是沒有事件的 Clean 成功 episode，正類是同一批場景（Clean 成功的 seed）加上事件後失敗的 episode，所以本指標量的是「有事件而失敗」對「無事件而成功」的區分，不是 Inject 內部的成敗區分（可行性檢查中 displace 的成功率是 0/60，後者做不出來）。
5. **novelty 條件的意義**：物體位移本身就會改變畫面，residual 必須比單純的畫面變化更能區分，才算 world model 的預測提供了資訊。
6. 只有一個 checkpoint、一組事件設定、1 個 policy seed（初步）。

## 10. 時程
- 本檔定案：12/12–12/13，Inject 錄製之前。
- 錄製：前三個任務 12/13–12/14（C 的機器）；move_stapler_pad（B 的 RTX 3090）。
- 判定：四個任務到齊後，目標 12/15。結果寫進 `docs/decisions.md`、`wam-research/results/` 與 `results.tsv`。

## 11. 指令
```bash
python collect/collect_rollouts.py --task <task> --scenario inject --n_episodes 80 --out_root <rollouts>
python analysis/g0_inject.py --clean_root <rollouts>/clean --inject_root <rollouts>/inject --confirm_registered --out results/g0_inject_<date>.txt
```
`g0_inject.py` 沒有 `--confirm_registered` 就只檢查第 4、5 節的數量，不計算 residual 或 AUROC。
