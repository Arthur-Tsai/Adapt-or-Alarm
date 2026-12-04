# 成員 A 進度

**負責**：perturbation code（Shift、Onset、Mixed，含 Local shift 加分 scenario）、原則 C 的跨 episode 實作、LeWorldModel；有空檔時分擔 closed-loop。
**機器**：RTX 5090（32 GB）、4090、3090（需搶用）。

## 第一週 issues（11/28–12/4）
- [#1 perturbation code：Shift、Onset、Mixed（11/30 前交付）](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/1)
- [#2 LeWorldModel：環境與 residual 定義](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/2)

## 下一步（交接時的初始狀態）
- 第一週：寫好 image perturbation（色溫與亮度、模糊、Gaussian noise），在自己的 GPU 上確認 perturbation 確實讓 success rate 下降，參數交給全組確認後記入 `docs/decisions.md`。
- 確認 LeWorldModel 官方程式碼與訓練流程。

## 紀錄
（新的寫在最上面）

### 2026-12-04｜perturbation 強度 tuning 完成並提出強度；LeWorldModel 跑通（CPU）
- **issue #1**：DINOv3 取得後，在 RTX 4090 上跑了 3 任務、共 28 個條件 × 20 episode（`results.tsv` 的 `a_perturb_tune`，約 5.9 GPU-hr）。perturbation 確實降低 success rate（合計 Clean 73%、Shift L3 62%、Mixed L3 + 0.01 55%、Mixed L3 + 0.02 17%），但效果依任務而定。提議 image L3 + action noise sigma 0.01，寫在 `docs/decisions.md` 待決定區，細節在 `wam-research/results/perturb_tuning_2026-12-04.md`。只看了成敗，沒算 residual。
- **更正 12/3 的說法**：同一個 seed 的場景與 pixel noise 可重現（已用實際 rollout 驗證，20/20），但指令文字每次不同（不影響模型）；另外 expert 預檢在兩個任務上不是確定性的，錄製時要沿用 Clean 的 `progress.json`。
- **issue #2**：LeWorldModel 官方 checkpoint 在 CPU 上重現（Push-T 48/50、Two-Room 44/50；`results.tsv` 的 `a_lewm_repro`），residual 蒐集程式、TTT 成本量測在分支 `a/lewm` 的 `wam-research/lewm/`。TTT 更新範圍與 residual 的待定事項寫在 `docs/decisions.md` 待決定區。**沒做**：官方 `eval.py` 原檔、Cube、GPU 上的訓練 smoke run 與 GPU 計時；RQ1 與原則 A、B、C 的時間（CPU 約 2 小時 / 3 scenario × 3 seed）是外推。
- **12/4 後續**：C 同意強度並提供 Onset 的 `ref_steps`，`perturb_config.yaml` 已改為 frozen，決定寫進 `docs/decisions.md` 已定案區（B 尚未回覆）。open_microwave 的 19/20：C 的 Clean 前 20 個 seed 是 14/20，三個任務合計 75%（我的 73%），判斷是抽樣差異。應 C 的要求，把 same-task、still-running 的 AUROC 寫成 `wam-research/analysis/g0_same_task.py`（分支 `a/g0-same-task`，只用合成資料測過）。
- **Onset 試跑**（stamp_seal，5 個 episode，凍結後的設定，同一台 RTX 4090）：perturbation 在抽到的 onset step 之後的第一個 chunk 開始（onset step 62–74，對應第 4 或第 5 個 chunk）；onset 之前每個 chunk 的影像與 `act_exec` 和同 seed 的 Clean 完全相同（差值為 0），onset 之後才分開。成功 3/5（同樣 5 個 seed 的 Clean 也是 3/5，其中 2 個 seed 的成敗互換）。只有 5 個 episode，只用來確認程式行為，不能用來估計 success rate。
- **下一步**：強度確認後交給 C 錄 Mixed；原則 C 的跨 episode 實作；LeWorldModel 的 perturbation 與 GPU 確認。

### 2026-12-03｜perturbation code 完成（未驗證 success rate）；環境建好，卡在 DINOv3 授權
- **程式**（分支 `a/perturbation`，尚未 commit / 開 PR）：
  - `wam-research/collect/perturb.py`：Shift / Onset / Mixed 的 image perturbation（色溫與亮度 → Gaussian blur → Gaussian noise）與 action noise（手臂 12 個關節目標加 Gaussian noise，gripper 不加）。不動全域 RNG，同一 seed 在各 scenario 的場景與指令相同。
  - `wam-research/collect/collect_rollouts.py`：`--scenario` 支援 clean / shift / onset / mixed；每個 chunk 多存 `act_exec`（實際送進模擬器的動作）與 `pert_on`；meta 記錄 perturbation 參數；同一輸出資料夾不允許混用不同參數。
  - `wam-research/collect/perturb_config.yaml`：5 級 image 強度與 action noise 的候選值，狀態為 provisional。
  - `wam-research/tests/test_perturb.py`：10 個 CPU 單元測試通過。
  - 工具：`collect/preview_perturb.py`（各級強度的對照圖）、`analysis/success_rate.py`（success rate、Wilson CI、與 Clean 逐 seed 配對的差值）、`scripts/tune_perturb.sh`（依序跑各條件的佇列）。
- **環境**：RTX 4090 機器上建好（RoboTwin 264b426、LiLa-WAM 339860f、torch 2.7.1 cu128、sapien 3.0.0b1、cuRobo v0.7.8、scipy 1.15.3）。expert 在 beat_block_hammer、stamp_seal 各跑通 1 個 seed，ray tracing 渲染正常，日誌無 OIDN 錯誤。尚未跑過任何 policy rollout。
- **卡住**：DINOv3 權重需要本人在 Hugging Face 同意授權後下載，還沒做，所以模型載不起來；success rate 是否下降、同 seed 是否真的配對，都還沒驗證。
- **需要全組回覆**：`docs/decisions.md` 待決定區新增三項（perturbation 的實作與強度、Mixed 的 residual 代入哪一份動作、Onset 的時間基準）。
- **下一步**：拿到 DINOv3 後先跑 Clean 20 個 episode 確認本機重現，再跑 `scripts/tune_perturb.sh`（stamp_seal，Shift 3 級與 Mixed 3 種 sigma，各 20 個 episode），依結果提出強度並寫進 `docs/decisions.md` 請全組確認。
