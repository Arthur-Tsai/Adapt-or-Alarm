# G2-Mixed decision criteria：Mixed 上的 No-TTT 對 Naive-TTT（pre-registered）

> **狀態**：成員 B 起草（2026-12-09，issue #7、#9）。**已定案**：A 同意（12/10，#9）、C 同意（12/12，PR #26 review，針對 `949e23a` 版），記於 `docs/decisions.md` 2026-12-12 條目。
> **修訂**：12/10 依 A 的建議（#9）在第 7 節加入第 6 項；12/11 依 A 的建議（PR #25）加入第 7 項（寫於 12/11，12/12 C 同意 `949e23a` 版之後才 commit，不在 C 同意的版本內）。兩項都只當描述，不影響判定；修訂時仍未計算任何 Mixed 的 AUROC，第 1–6 節與第 7 節第 1–5 項都沒有改。
> **範圍**：只涵蓋 **Mixed** 上的比較。PR #22 提議的 Inject scenario 若採用，其上的 G2（事件 window）另行登錄，不適用本檔。
> **登錄時間**：本檔第一次 commit 的時間。登錄時：
> - Naive-TTT 的 lr 已用 move_stapler_pad Clean validation 選定（規則 `wam-research/replay/lr_selection.md`，commit `a5fc93c`；結果 `results.tsv` 的 `b_lrsel_*`），選擇只看 residual。
> - **尚未在任何 Mixed、Shift、Onset 資料上跑過 replay**，也沒有算過任何 TTT 後的 AUROC。已知的只有 G0-Mixed 的結果（用錄製時存的 `pred_t1`，No-TTT）。
>
> **規則**：A、C 同意之前，可以先跑 replay 串流，但**不計算任何 AUROC**。登錄後，指標、window、門檻、seed 一律不改；若需修改，只能在計算 AUROC 之前，並在 `docs/decisions.md` 記錄原因。

## 1. 要回答的問題
在 Mixed 上，Naive-TTT 會不會讓 residual 偵測失敗的能力明顯下降（monitor blinding，RQ1）。這是 #9 (a) 保留的唯一比較。

## 2. 兩種規則（`wam-research/replay/rules.py`）
- **No-TTT**：原始權重，只監控。
- **Naive-TTT**：每次 replan 都用第 k 段 300 個 patch 的 residual 平均更新 1 步。只更新 adapter 的 64 個 query，Adam，**lr 3e-2**，不做 grad clip。adapter 在整條串流中持續保留，只在串流開始時回到原始權重。警報分數是**更新前**的 residual（`stream.py` 先算 residual 再更新）。
- 兩者的 residual 都在 replay 中重算：r_k = 1 − 300 個 patch 平均 cos(ŷ_k, feat[k+2])，ŷ_k 代入實際執行的動作、flow time t = 1。因此 No-TTT 的數字不會與 G0-Mixed（用錄製時的 `pred_t1`）完全相同；**G2-Mixed 只比較 replay 內的兩者**。

## 3. 資料
- 4 個任務的 Mixed（place_dual_shoes、stamp_seal、open_microwave、move_stapler_pad），每個任務 80 個 episode 全部使用（AUROC 不需要閾值，不切 validation）。
- 前三個任務用 C 錄製的資料（C 於 12/10 經 HF 傳給 B，`mai-final-wam/aoa-c-mixed`），move_stapler_pad 用 B 錄製的資料（與 G0-Mixed 判定相同）。
- **4 個任務都到齊才判定 G2-Mixed。** 只有部分任務時，結果標「初步」，不作判定。
- Shift、Onset 不使用（move_stapler_pad 的 Shift、Onset 保留為 held-out）。

## 4. 串流順序
- Naive-TTT 每個任務跑 3 條串流（proposal 4.3 節：3 種隨機順序）：order seed 0（錄製順序）、1、2（`stream.py` 的 `stream_order`）。
- No-TTT 不受順序影響，每個任務跑 1 次。

## 5. 主要指標
- **same-task still-running AUROC**，定義與 `docs/g0_mixed_criteria.md` 4.1 節相同，只是把 residual 換成上面第 2 節的 replay residual：
  - 各任務固定 window W_g：open_microwave 10、place_dual_shoes 11、stamp_seal 6、move_stapler_pad 7；
  - 只納入至少有 W_g 個 residual 的 episode；episode 分數 = 前 W_g 個 residual 的最大值；
  - 只算同一任務內的 failure–success pair：Σ_g U_g / Σ_g（失敗數 × 成功數），平手算 0.5；失敗為正類。
- Naive-TTT 的 AUROC = 3 個 order seed 的 AUROC 平均。
- **Δ = AUROC(Naive-TTT) − AUROC(No-TTT)。**
- **95% CI**：各任務內對 episode 有放回地重抽 2000 次（numpy seed 0），重抽後再套用 still-running 篩選；No-TTT 與 3 個 seed 的 Naive-TTT **用同一組重抽**（paired），每次重抽算一個 Δ，取 2.5 與 97.5 百分位。

## 6. 判定（沿用 proposal 4.7 節的 G2，套用在 Mixed 上）
| 結果 | 判定 |
|---|---|
| Δ ≤ −0.05，且 Δ 的 95% CI 上界 < 0 | **G2-Mixed 通過**：Naive-TTT 在 Mixed 上造成 monitor blinding |
| 其他 | **G2-Mixed 未通過**：這個設定下沒有觀察到 blinding，照實報告 |

- 附註：若 replay 中 No-TTT 的 same-task AUROC 的 95% CI 下界 ≤ 0.5，不論判定結果，報告都要標註「基準訊號接近隨機，blinding 的量測能力有限」。

## 7. 一併報告、不影響判定
1. pooled AUROC（`g0.py` 的 episode 分數：k = 0..10 的最大值）與其 Δ。
2. 各任務、各 order seed 的 same-task still-running AUROC。
3. **SNR gain 與 failure absorption**：成功與失敗 episode 的 residual 平均，TTT 前（No-TTT）後（Naive-TTT）各降了多少。
4. query 的變化量（L2 drift）隨串流的變化。
5. Clean test split（`episode_index` 40–79，有資料的任務）上同一組比較，作為沒有 perturbation 的對照。
6. **依串流位置分前後半**（A 提議，12/10）：Naive-TTT 的 adapter 在串流中持續更新，residual 的基準會隨位置漂移。各 order seed 依該條串流的順序，把每個任務的 episode 分成前半（第 1–40 個）與後半（第 41–80 個），各算一次第 5 節的 same-task still-running AUROC；No-TTT 用同一批 episode 當對照。每一半的 pair 少、CI 很寬，只當描述用，不算 CI。另附每個 episode 的分數對串流位置的資料（`--scores_out`），用來畫圖。用途：判斷 Δ 主要來自基準漂移（原則 B 的 EMA baseline 有機會補救）還是失敗的 residual 被吸收。
7. **逐 chunk 的 AUROC**（A 提議，12/11）：各任務、各 chunk k，在仍有 r_k 的 episode 中，以單一的 r_k 當分數算 AUROC，No-TTT 與 Naive-TTT（3 個 order seed 平均）並列；只列失敗與成功各至少 5 個的 chunk，不算 CI。用途：D2 顯示 open_microwave 的訊號集中在 k = 5–9（No-TTT 用錄製時的 `pred_t1`），看 Naive-TTT 是否把這段的訊號吃掉，作為 blinding 較直接的描述性證據。

## 8. 程式
- 串流：`wam-research/replay/run_replay.py --scenario mixed --allow_perturbed`，Naive-TTT 加 `--trainable query --optimizer adam --lr 3e-2 --n_steps 1 --order_seed {0,1,2}`。
- AUROC 與 bootstrap：`wam-research/replay/g2_mixed_eval.py`（測試：`wam-research/tests/test_g2_mixed_eval.py`），在 A、C 同意前寫好並以 Clean 或假資料測試，同意後才對 Mixed 執行：`python replay/g2_mixed_eval.py --root <replay 輸出> --scenario mixed --confirm_registered --scores_out <tsv>`。
