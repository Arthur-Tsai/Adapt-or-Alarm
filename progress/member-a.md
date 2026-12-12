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

### 2026-12-13｜D2 確認實驗判定：重現；D5 的標準已登錄，開始錄製
- **登錄**：B、C 都同意後（PR #27、#28，12/12），把 D2 確認實驗與 D5 的判定標準記進 `docs/decisions.md`（commit `2251d82`），兩份標準檔的狀態改為定案，內容沒有修改。
- **D2 確認實驗**（照登錄的標準判定，`wam-research/results/d2_confirm_2026-12-13.md`）：新 seed 的 Mixed 上 `late_mean` 的 same-task AUROC 是 0.675 [0.618, 0.734]，同一批 episode 的最大值分數是 0.583 [0.520, 0.647]，差值 +0.092 [+0.033, +0.147]。判定為「重現，且優於最大值」。
  - G0-Mixed 的判定不變（未通過）。依登錄的解讀規則，第一部分的結論改寫為「登錄的最大值分數偵測不到；考慮時間位置的平均在後段有訊號」。
  - 要保留的但書：比登錄資料上的 0.711 低；主要來自 open_microwave（0.830），其餘三個任務合計 0.625，move_stapler_pad 只有 0.560；沒有量 detection delay，不能說能提早預警。
  - `eval_pitfalls.py` 在新資料上的完整輸出一併附上：對照分數與登錄的兩格都和登錄資料上的結果一致（0.605 對 0.602、0.583 對 0.580）。
  - 還沒做：Clean、Shift、Onset 上的同一個分數（標準第 5.4 點，只當對照；資料在 C、B 的機器上）。標準已登錄，先前「請先不要在這三個 scenario 上跑新版程式」的請求解除。
- **D5**：12/13 00:26 開始錄製（Push-T 1000、Two-Room 400，seed 1）。**改在 CPU 上錄**：這台機器的 GPU 當時有其他使用者的工作在跑，依「一次一張 GPU、不動別人的工作」沒有使用；pilot 也是在 CPU 上錄的，標準只要求同一個環境的 episode 用同一種裝置。錄完先只看成敗數是否滿足前提，判定照標準排在 12/16–12/18。
- **G0-Inject**：對 C 的標準草案（PR #29）同意原案，另提兩點修改建議（PR #31：正類要求同 seed 的 Clean 成功；一併報告同 seed 配對的差值）。B 已採納，等 C 回覆。
- **下一步**：三人決定 D2 確認結果之後要不要調整後續實驗；D5 錄完後檢查前提；G0-Inject 標準定案後配合錄製與判定。

### 2026-12-12｜D2 完成（Mixed）；確認實驗與 D5 的判定標準已提出；新 seed 的 Mixed 已錄好
- **D2 評估陷阱**（PR #25，exploratory）：`analysis/eval_pitfalls.py` + `tests/test_eval_pitfalls.py`（10 個 CPU 測試）。B 在登錄的 Mixed 上跑了三次（`6e72d46`、`fd567e9`、`9b35c46`），結果寫在 `wam-research/results/eval_pitfalls_2026-12-11.md`，`results.tsv` 的 `a_eval_pitfalls`。
  - 只看 residual 個數的 AUROC 是 0.993；純雜訊取最大值在整個 episode 上是 0.773、前 11 個是 0.549、固定 W_g 才回到 0.502。登錄的兩格與 G0-Mixed 結果檔一致。
  - post hoc：固定 W_g 後半的平均 residual（`late_mean`）是 0.711 [0.653, 0.766]，登錄的最大值是 0.580。看過逐 chunk 的表之後才定義，不能當結論，G0-Mixed 的判定不變。
  - Clean 還沒跑；在 PR #27 定案前請不要在 Clean、Shift、Onset 上跑新版程式。
- **D2 確認實驗**（PR #27，本人確認後提出）：`docs/d2_confirm_criteria.md`、`analysis/d2_confirm.py`、`tests/test_d2_confirm.py`（8 個測試）。用新 seed 的 Mixed 檢驗 `late_mean`，門檻與 G0 相同。**C 已同意（12/12），等 B。**
  - 新 seed 的 Mixed 已在 RTX 4090 上錄好（12/11 19:18–21:57，4 任務 × 80，`--seed 1`，episode seed 從 200000 起，repo commit `163da8b`，凍結的 `perturb_config.yaml`）。
  - 只看成敗與長度：失敗 / 成功為 move_stapler_pad 45 / 35、open_microwave 29 / 51、place_dual_shoes 34 / 46、stamp_seal 42 / 38；window 內合計 150 / 166，前提條件已滿足。**沒有開啟特徵，沒有算 residual 或 AUROC。**
- **D5 LeWorldModel**（PR #28，本人確認後提出）：`docs/d5_lewm_criteria.md`、`lewm/g0_lewm.py`、`tests/test_g0_lewm.py`（7 個測試）。Push-T 1000 個、Two-Room 400 個 episode，window 4 與 1，門檻與 G0 相同。**C 已同意（12/12），等 B。** 定案前不錄製；只跑過 12 個不納入判定的 episode 確認流程（RTX 4090 上每個約 0.6 秒）。
- **其他**：PR #24（凍結 Inject 設定）12/12 由 C 合併；PR #26（B 的 replay 與 G2-Mixed 標準）本人 12/11 approve；G0-Inject 的判定標準（PR #29，C 起草）待本人回覆。
- **下一步**：B 同意後把 PR #27、#28 的標準記進 `docs/decisions.md`，照登錄的標準判定 D2 確認實驗；D5 定案後錄製，12/16–12/18 判定。

### 2026-12-10（晚）｜PR #22、#23 已合併；提出凍結 Inject 設定
- 計畫修訂（PR #22）與 Inject 程式、可行性檢查（PR #23）已合併進 main。
- A 對可行性檢查 4 個待決定事項的意見（displace、open_microwave 用 `joint_reset`、距離做法、window 從 r_{k_e − 1} 起算）已在 PR #22 表態，B 同意。
- 分支 `a/inject-freeze`：`inject_config.yaml` 改為 frozen，事件設計寫進 `docs/decisions.md` 已定案區。**等 C 同意後才合併**；合併前不要開始正式錄製。

### 2026-12-10｜Inject scenario 的程式與可行性檢查；12/5–12/9 的補記
- **計畫修訂**（`docs/plan_revision_2026-12-10.md`，PR #22）：本人同意修訂內容、分工與時程；G0-Inject 的 window 起點另提了對齊問題（見下）。依修訂，A 的工作是 Inject 的事件實作與可行性檢查、D2 評估陷阱、D5 LeWorldModel 檢查，有空才做原則 C。
- **Inject 程式**（分支 `a/inject`）：`collect/inject.py`（displace：水平瞬移任務物體；release：強制張開夾爪 16 步；時間與同 seed 的 Onset 相同）、`collect/inject_config.yaml`（provisional）、`collect_rollouts.py --scenario inject`、`tests/test_inject.py`（9 個 CPU 測試通過）。沒有改動已凍結的 `perturb_config.yaml`。
- **可行性檢查**（RTX 4090，4 任務 × 20 episode，`results.tsv` 的 `a_inject_feasibility`，細節在 `wam-research/results/inject_feasibility_2026-12-10.md`）：Clean 57/80、displace 8/80、release 43/80。displace 在四個任務都比 Clean 低 ≥ 30 個百分點；release 只有 place_dual_shoes 符合。**只看了成敗與物理，沒算 residual。**
  - 第一版 displace 在 place_dual_shoes 有 16/20 個 episode 鞋子被彈飛（鞋子在閉合的夾爪裡，移 5–10 cm 仍和夾爪重疊）。改成用 bounding box 檢查落點後重跑，四個任務都沒有彈飛；代價是實際距離變成 6–20 cm。
  - open_microwave 沒有可移動的物體，跑的是替代做法 `joint_reset`（把門設回初始角度），其中 7/20 在事件發生時門還沒開、事件沒有效果。
  - **待全組決定**：事件選擇、open_microwave 的處理、距離範圍、G0-Inject 的 window 起點（r_{k_e − 1} 是第一個目標畫面已看到事件的 residual；從 r_{k_e} 起算 3 個時，部分 Clean 成功 episode 湊不滿）。
- **12/5–12/9 補記**：
  - `analysis/g0_same_task.py`（same-task、still-running 的 AUROC）合併進 main，並加上 `--score`（同一個固定 window 下比較 mean_t1、max_last、novelty 等，exploratory）。max_t1 − novelty 在固定 window 下由 0.723 降到 0.526（C 以實際資料計算），確認是 episode 長度造成的。
  - 同 seed 重跑的確定性（RTX 4090）：Clean 重跑 10 個 episode，逐 chunk 的影像與動作完全相同（10/10）；這次 open_microwave 的兩輪注入也是 20/20 相同。B 的 3090 上沒有驗證。
  - move_stapler_pad 的 Clean 成功數與 B 的資料不一致的疑問（#20）：C 確認第一版判定用了另錄的資料，已用登錄的資料重算（PR #21），結論不變。
  - 同意 Claude 自主權限規則（`docs/autonomy.md`，PR #17）。
- **下一步**：全組決定 Inject 設計後凍結 `inject_config.yaml`；D2 評估陷阱的整理；D5 LeWorldModel 的 G0 式檢查（跑之前先把判定方式寫進 `decisions.md`）。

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
