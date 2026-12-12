# 成員 B 進度

**負責**：所有正式錄製（4 任務 × 4 scenario × 80 episode）、T³VF-style 與 ActProbe baseline、closed-loop 主實驗。
**12/10 起（計畫修訂，`docs/plan_revision_2026-12-10.md`）**：offline replay 框架；RQ1（No-TTT 對 Naive-TTT，Mixed 與 Inject）；move_stapler_pad 的 Inject 錄製。closed-loop、T³VF-style 已刪除。
**機器**：RTX 3090（保證可用）、A6000（不保證）。

## 第一週 issues（11/28–12/4）
- [#3 3090 環境重現與第四個任務](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/3)
- [#4 正式錄製：Clean 與 Mixed（G0、G2 用）](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/4)

## 下一步（交接時的初始狀態）
- 在 3090 上重現環境與官方 success rate（4 個任務 × 20 episode，誤差 ±10 點內）；步驟參考 `wam-research/notes.md` 的「環境問題與解法」與 `wam-research/scripts/setup_workstation.sh`。
- 錄製程式：`wam-research/collect/collect_rollouts.py`。同一任務的所有 scenario 在同一台機器上錄製，並記錄 GPU 型號與驅動版本。

## 紀錄
（新的寫在最上面）

### 2026-12-11（凌晨）｜PR #25 重跑、b/replay 開 PR、G2-Inject 草稿
- PR #25（D2）：用 A 的新版 `fd567e9` 在 Mixed 上重跑，原本的表逐字相同，新增逐 chunk 與 window 最大值位置兩張表，貼在 PR 上（exploratory）。
- **PR #26**：`b/replay` 合併 main（`results.tsv` 保留兩邊）後開 PR 合併進 main，A 或 C 任一位 review 即可；合併不代表同意 G2-Mixed 標準。
- **G2-Inject 判定標準草稿**：`docs/g2_inject_criteria.md`，**只在本機，尚未 commit**。window、正負類依附 G0-Inject 判定標準檔；串流為 80 Clean + 80 Inject 交錯、order seed 1–3；判定沿用 G2。待決定：登錄時機（建議錄 Inject 前）、order seed 數、前三個任務的資料怎麼取得（建議 C 經 HF 傳）。
- **下一步**：決定上面三點後 commit 草稿並在 #9 請 A、C 確認；C 回覆 #9 後算 G2-Mixed；實作 replay 的兩 scenario 交錯與 `g2_inject_eval.py`。

### 2026-12-08～12-10｜replay 框架、lr 選擇、G2-Mixed 登錄與串流、確定性檢查
- **replay 框架**（`wam-research/replay/`，分支 `b/replay`，#7）：No-TTT 與 Naive-TTT 的 offline replay。residual 代入實際執行的動作、flow time t = 1 重算；Naive-TTT 的分數是更新前的 residual。測試 `tests/test_replay.py`（7 個）。
  - 檢查（`results.tsv` 的 `b_replay_check`、`b_ttt_probe`、`b_replay_smoke`）：重算的特徵與錄製時一致（cos 1.00000）；adapter 全部更新時 lr ≥ 1e-3 會發散，改成只更新 64 個 query。
  - exploratory（`b_novelty_length`，1 個任務、初步）：max r − novelty 在固定 window 下由 Clean 0.981 → 0.432、Mixed 0.825 → 0.411，判斷是 episode 長度造成的假象。
- **Naive-TTT 的 lr**：先 commit 選擇規則（`replay/lr_selection.md`，`a5fc93c`）再跑。只用 move_stapler_pad Clean validation（episode_index 0–39），只看 residual。選中 **lr 3e-2**（`b_lrsel_*`；gain 1e-3 0.0042、3e-3 0.0083、1e-2 0.0115、3e-2 0.0139、1e-1 0.0108，都沒有發散）。
- **G2-Mixed 判定標準**（`docs/g2_mixed_criteria.md`，`383594a`，#9）：主要指標 same-task still-running AUROC，Δ = Naive − No-TTT ≤ −0.05 且 paired bootstrap CI 上界 < 0，四個任務都到齊才判定。**A 已同意（12/10），待 C。** 12/10 依 A 的建議加入第 7.6 項（串流前半 / 後半，只當描述），修訂時尚未計算任何 Mixed AUROC，記在 `decisions.md` 待決定區。
- **Mixed 資料與串流**：前三個任務的 Mixed 由 C 經 HF 傳來，大小與 sha256 都核對過，HF 上的 repo 已刪。4 任務 × (No-TTT 1 條 + Naive-TTT 3 條 order seed) = 16 條串流全部完成（`b_g2_mixed_streams`，約 1.2 GPU 小時）。**依登錄規則，Mixed 的 AUROC 還沒算。**
- **分析程式** `replay/g2_mixed_eval.py`、`tests/test_g2_mixed_eval.py`（7 個測試）：Mixed 需要加 `--confirm_registered` 才會計算。Clean 試跑（`b_g2_eval_check`，1 個任務、1 個 seed，只是程式檢查）：No-TTT 0.532、Naive 0.477、Δ −0.056 [−0.181, +0.057]；串流前半 / 後半 Naive − No-TTT 為 +0.011 / −0.188（各約 18 個 episode）。
- **#3 確定性檢查**（`b_determinism`，`analysis/compare_rollouts.py`）：在同一台 3090 用同 seed、沿用原本的 `progress.json` 重錄 move_stapler_pad Clean 前 10 個 episode，npz 的 13 個陣列都逐位元相同，成敗也一致，10/10。沒有跨機器比對。12/7 記的「試跑 11/20、正式 10/20」和這次不同，當時兩次的設定是否完全相同沒有核對。#3 已關閉。
- **表態與協作**：
  - 同意 Claude 自主權規則（PR #17，12/9），要等 `docs/autonomy.md` 標為生效才適用；
  - PR #22（計畫修訂）以 review approve 同意；
  - PR #25（A 的 D2 評估陷阱）用四個任務的 Mixed 跑過，兩格檢查點與 G0-Mixed 一致（0.602、0.580），表格貼在 PR 上；Clean 的部分沒跑（我只有 move_stapler_pad 一個任務的 Clean）。
- **卡住**：等 C 回覆 #9 的三件事：G2-Mixed 標準、PR #24（Inject 設定凍結）、G0-Inject 的 window 起點。
- **下一步**：
  - C 同意後算 G2-Mixed，12/12 前在 #7 回報；
  - 把 `b/replay` 開 PR 合併進 main（C 的 D1 要用 replay）；
  - 起草 Inject 上的 G2 判定標準；
  - PR #24 合併後，12/13–14 錄 move_stapler_pad 的 Inject。

### 2026-12-07｜3090 環境建好並重現；第四個任務 move_stapler_pad 的 4 個 scenario × 80 錄完
- **表態**（#1、#9）：同意 12/4 的 perturbation 強度；同意 G0 後採方向 (4)、在錄 Mixed 前加上 same-task（still-running）條件（#12 的定義）、前三個任務的 Mixed 在 C 的機器上錄。在 #9 提出「前三個任務的 Shift / Onset 由誰錄」，A 傾向 C 的機器，待 C。
- **環境**（#3）：RTX 3090（driver 595.71.05），conda 環境 `wam`，版本與 A、C 相同（RoboTwin 264b426、LiLa-WAM 339860f、torch 2.7.1 cu128、sapien 3.0.0b1、scipy 1.15.3、cuRobo v0.7.8 以 sm_86 編譯）。CUDA 12.8 編譯工具用 conda 裝在環境內（系統只有 11.7）；沒裝 pytorch3d（只用於點雲）。權重：ModelScope `checkpoint.pt`（epoch 4，`checkpoint_epoch_4.pt` 連結）、DINOv3 vitl16；`config.yaml` 的 task_cond 與 DINOv3 路徑改為絕對路徑。環境、資料、log 都放在本機 `/scratch2`，不在 repo。
- **冒煙測試**（`results.tsv` 的 `b_smoke`）：stamp_seal 2/2；無 OIDN 錯誤（3090 用 sapien 內建 OIDN 即可）；快速擷取畫面與 `get_obs()` 差值 0；`pred_t1` vs 兩個 chunk 後 `feat` 的 cos 0.80（複製目前畫面 0.60）。
- **重現**（`b_clean_repro`，各 20 個，初步）：place_dual_shoes 55%、stamp_seal 80%、open_microwave 70%（論文 60 / 72 / 66，皆在 ±10 點內；C 的前 20 個 seed 為 14 / 17 / 14）。
- **第四個任務**（`b_task4_select`）：place_a2b_left 80%、move_stapler_pad 55%（各 20 個）；提議 move_stapler_pad，A 同意，待 C。
- **move_stapler_pad 正式錄製**（`b_clean_msp`、`b_shift_msp`、`b_onset_msp`、`b_mixed_msp`；各 80 個，seed 與 Clean 相同）：Clean 65.0%、Shift 51.2%、Onset 63.8%、Mixed 45.0%。Onset `ref_steps` 144（IQR 135–148）、`W_g` 7，已加進 `perturb_config.yaml` 與 `decisions.md` 待決定區（PR #15）。Onset 的 onset step 44–101，`pert_on` 正確。**只看成敗、end_step、onset 時間點，未計算任何 residual / AUROC**，G0-Mixed 判定標準定案前不算。
- **觀察**：同一台機器、同一個 seed，重跑的成敗不一定相同（move_stapler_pad 前 20 個 seed：試跑 11/20、正式 10/20）；Shift / Mixed 中有 10–12 個 seed 是 Clean 失敗但加 perturbation 後成功。分析 perturbation 的影響時要考慮 policy 本身的隨機性。
- **PR**：#14（重現結果）、#15（第四個任務；接在 #14 之後，先合併 #14）。
- **卡住**：等 C 確認第四個任務、#4 的範圍調整（B 只錄第四個任務）、前三個任務的 Mixed / Shift / Onset 由誰錄，以及第四個任務資料（約 11 GB）的傳輸方式。C 自 12/4 後在 issue 上沒有回覆。
- **下一步**：和 C 約資料傳輸；開始 T³VF-style gate 與 ActProbe-TCE baseline；準備 closed-loop（Naive-TTT、B、C、D 會改變 policy）；C 若需要，幫忙跑 offline replay。
