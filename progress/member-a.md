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
