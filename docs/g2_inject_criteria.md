# G2-Inject decision criteria：Inject 上的 No-TTT 對 Naive-TTT（pre-registered）

> **狀態**：成員 B 起草（2026-12-11，issue #7、#9），**待 A、C 同意**。
> **範圍**：RQ1 在 Inject scenario 上的比較（`docs/plan_revision_2026-12-10.md` 第 5 節）。Mixed 上的比較見 `docs/g2_mixed_criteria.md`，兩者分開判定。
> **依附**：事件 window、正負類、still-running 的處理**一律以 G0-Inject 判定標準檔為準**（`docs/g0_inject_criteria.md`，C 起草；12/12 A、B 已同意原案，並在 PR #31 提議／採納「正類需同 seed 的 Clean 成功」，待 C 回覆後登錄）。本檔只規定 G0-Inject 沒有涵蓋的部分：replay 串流、兩種規則的比較、判定與一併報告的項目。G0-Inject 的定義若在錄製前修改，本檔跟著適用，不另行修改。
> **登錄時間**：本檔第一次 commit 的時間，**必須在任何 Inject episode 錄製之前**。登錄時沒有任何 Inject 資料。
>
> **規則**：本檔與 G0-Inject 判定標準檔都 commit 之前，不錄 Inject。登錄後，指標、window、門檻、seed 一律不改；若需修改，只能在計算任何 Inject 的 Naive-TTT 結果之前，並在 `docs/decisions.md` 記錄原因。

## 1. 要回答的問題
在 residual 看得見的受控失敗上（G0-Inject 通過），Naive-TTT 會不會讓 residual 偵測失敗的能力明顯下降（monitor blinding，RQ1）。

**前提**：只有 G0-Inject 通過才判定 G2-Inject。G0-Inject 未通過時，依計畫修訂第 4.2 節，第三部分改為只做診斷；replay 串流仍可跑，但結果只當 exploratory 報告，不作 G2-Inject 判定。

## 2. 兩種規則（與 `docs/g2_mixed_criteria.md` 第 2 節相同）
- **No-TTT**：原始權重，只監控。
- **Naive-TTT**：每次 replan 用第 k 段 300 個 patch 的 residual 平均更新 1 步；只更新 adapter 的 64 個 query，Adam，**lr 3e-2**（`wam-research/replay/lr_selection.md`），不做 grad clip。adapter 在整條串流中持續保留，只在串流開始時回到原始權重。警報分數是**更新前**的 residual。
  - 同一個 episode 內，事件 window 的前一個 chunk 更新後才算下一個 residual，所以 window 內的吸收也包含在比較裡。
- residual 都在 replay 中重算（代入實際執行的動作、flow time t = 1）。No-TTT 的數字不會與 G0-Inject（用錄製時的 `pred_t1`）完全相同；**G2-Inject 只比較 replay 內的兩者**。

## 3. 資料
- 4 個任務（place_dual_shoes、stamp_seal、open_microwave、move_stapler_pad），每個任務：
  - Inject 80 個 episode（`inject_config.yaml` 凍結的設定；open_microwave 是 `joint_reset`）；
  - 同 seed 的 Clean 80 個 episode（已登錄的 Clean：前三個任務是 C 錄的，move_stapler_pad 是 B 錄的）。
- 串流由 B 在自己的 RTX 3090 上跑：前三個任務的 Clean 與 Inject 由 C 經 HF 傳給 B（與 Mixed 相同的方式，下載後核對 sha256）。replay 在 B 的機器上重算 residual，No-TTT 與 Naive-TTT 用同一套重算，所以兩者的比較不受錄製機器影響。
- **4 個任務都到齊才判定 G2-Inject。** 只有部分任務時，結果標「初步」。
- 各任務的 AUROC 分開列出；open_microwave 的事件不同，報告時標明。

## 4. 串流
- 每個任務一條串流，包含該任務的 160 個 episode（80 Clean + 80 Inject），依 order seed 隨機交錯：`numpy.random.default_rng(s).permutation`，對 (scenario, seed) 排序後的清單取排列。
- order seed：**1、2、3**（3 條；沒有「錄製順序」可用，所以不用 seed 0）。
- No-TTT 不受順序影響，每個任務跑 1 次。
- Naive-TTT 每個 order seed 一條串流，adapter 只在串流開始時重設。

## 5. 主要指標
- **事件 window AUROC**：正類、負類、window、episode 分數、只比同一任務內的 pair、still-running 的處理，都照 G0-Inject 判定標準檔；只把 residual 換成上面第 2 節的 replay residual（Naive-TTT 用更新前的分數）。
- Naive-TTT 的 AUROC = 3 個 order seed 的 AUROC 平均。
- **Δ = AUROC(Naive-TTT) − AUROC(No-TTT)。**
- **95% CI**：各任務內對 **seed** 有放回地重抽 2000 次（numpy seed 0），同一個 seed 的 Clean 與 Inject episode 一起抽；重抽後再套用 G0-Inject 的篩選。No-TTT 與 3 個 order seed 的 Naive-TTT **用同一組重抽**（paired），每次重抽算一個 Δ，取 2.5 與 97.5 百分位。

## 6. 判定（沿用 proposal 4.7 節的 G2）
| 結果 | 判定 |
|---|---|
| G0-Inject 通過，Δ ≤ −0.05，且 Δ 的 95% CI 上界 < 0 | **G2-Inject 通過**：Naive-TTT 在 Inject 上造成 monitor blinding |
| G0-Inject 通過，其他 | **G2-Inject 未通過**：這個設定下沒有觀察到 blinding，照實報告 |
| G0-Inject 未通過 | 不判定，結果只當 exploratory |

- 附註：若 replay 中 No-TTT 的事件 window AUROC 的 95% CI 下界 ≤ 0.5，不論判定結果，報告都要標註「基準訊號接近隨機，blinding 的量測能力有限」。

## 7. 一併報告、不影響判定
1. 各任務、各 order seed 的事件 window AUROC。
2. **SNR gain**：串流中 Clean episode 的 residual 平均，Naive-TTT 比 No-TTT 低多少（全部 Clean、Clean 成功分開列）。
3. **failure absorption**：Inject 失敗 episode 的 episode 分數（Naive − No-TTT），對「這是串流中第幾個 Inject episode」作圖並算線性斜率（各任務、各 order seed）；斜率為負表示同一種事件重複出現時，反應越來越小。
4. **依串流位置分前後半**：與 `g2_mixed_criteria.md` 第 7.6 項相同，各 order seed 把串流分成前 80 個與後 80 個 episode，各算一次事件 window AUROC，No-TTT 用同一批 episode 當對照；只當描述。
5. query 的變化量（L2 drift）隨串流的變化。
6. 只用 `event_applied` 為 true 的 Inject episode 重算的事件 window AUROC（若 G0-Inject 判定標準檔的主要指標沒有排除它們）。
7. **逐 chunk 的 AUROC**：以事件 chunk 為基準（k − k_e = −3 … +6），Inject 失敗對同 seed Clean 成功，以單一的 r_k 當分數，No-TTT 與 Naive-TTT 並列；只列兩類各至少 5 個的位置，不算 CI。與 `g2_mixed_criteria.md` 第 7.7 項對應。

## 8. 程式
- 串流：`python replay/run_replay.py --task <task> --scenario clean,inject --allow_perturbed --rule no_ttt`；Naive-TTT 加 `--rule naive_ttt --trainable query --optimizer adam --lr 3e-2 --n_steps 1 --order_seed {1,2,3}`（參數與 Mixed 相同）。episode key 是 `<scenario>_<seed 補到 8 位>`，排序即為第 4 節的 (scenario, seed)；輸出在 `<out_root>/<rule>/clean+inject/<task>/order<s>/`。會訓練的規則拒絕 order seed 0。12/12 實作。
- AUROC 與 bootstrap：`python replay/g2_inject_eval.py --root <replay 輸出> --g0_inject {pass,fail,pending} --confirm_registered --scores_out <tsv>`（測試：`wam-research/tests/test_g2_inject_eval.py`）。正負類、window、episode 分數直接呼叫 `analysis/g0_inject.py` 的 `roles`、`window_score`、`MAIN`，所以 G0-Inject 登錄的版本（含 PR #31 若採納）自動適用。沒有 `--confirm_registered` 只印數量。12/12 實作，在任何 Inject 資料錄好之前以假資料測試（9 個測試，在 main 與 PR #31 兩個版本的 `g0_inject.py` 上都通過），並在 B 的 3090 上用 3 個 Clean + 3 個 Mixed 代替 Inject 跑過交錯串流（`results.tsv` 的 `b_g2_inject_smoke`）。
