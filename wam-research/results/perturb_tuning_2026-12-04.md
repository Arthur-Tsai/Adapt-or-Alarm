# Perturbation 強度 tuning（2026-12-04，成員 A）

**性質**：為了選 Shift / Mixed 的強度而做的 tuning，全部是初步結果（每個條件 20 個 episode、1 個 seed 序列）。
**只看了 success rate**：沒有對這批資料計算 residual、AUROC 或任何監控指標；這批資料不用於 G0-Mixed / G2。
**機器**：RTX 4090（driver 535.309.01），與 C 錄 Clean 的機器不同。資料約 35 GB，放在該機器的本機磁碟，不 commit。
**程式**：分支 `a/perturbation`，`scripts/tune_perturb.sh` + `analysis/success_rate.py`。模型為凍結的 LiLa-WAM（No-TTT）。

## 條件
- image 強度（`collect/perturb_config.yaml` 的 `image_levels`）：L2 = 色溫 0.10、亮度 0.8、blur 1.0 px、noise 0.02；L3 = 0.15、0.7、1.5 px、0.04；L4 = 0.20、0.6、2.0 px、0.06。
- action noise：每個 control step 在 12 個手臂關節目標加上獨立的 Gaussian noise，sigma 單位 rad；gripper 不加。
- 每個條件從 seed 100000 起取前 20 個通過 expert 預檢的 seed。

## Success rate（成功數 / 20）

| 條件 | stamp_seal | place_dual_shoes | open_microwave | 合計 |
|---|---|---|---|---|
| Clean | 14 | 11 | 19 | 44/60 = 73% |
| Shift L2 | 11 | 13 | 19 | 43/60 = 72% |
| Shift L3 | 9 | 9 | 19 | 37/60 = 62% |
| Shift L4 | 7 | — | — | — |
| Mixed L2 + 0.005 | 12 | 11 | 16 | 39/60 = 65% |
| Mixed L2 + 0.01 | 6 | 11 | 13 | 30/60 = 50% |
| Mixed L3 + 0.005 | 7 | 12 | 17 | 36/60 = 60% |
| Mixed L3 + 0.01 | 6 | 11 | 16 | 33/60 = 55% |
| Mixed L3 + 0.02 | 2 | 6 | 2 | 10/60 = 17% |
| Mixed L3 + 0.03 | — | 4 | 2 | — |
| Mixed L3 + 0.05 | 1 | — | — | — |

「—」= 沒有跑。n = 20 時單一比例的 95% CI 約 ±20 個百分點；逐條件的 Wilson CI 在 `analysis/success_rate.py` 的輸出。

## 觀察
1. **效果高度依任務而定**。image perturbation 只明顯影響 stamp_seal（Clean 14 → L3 9 → L4 7）；open_microwave 在 L2、L3 下完全不變（19/20）；place_dual_shoes 在 n = 20 下看不出趨勢。
2. **action noise 在 0.01 與 0.02 之間有一個陡降**：合計 55% → 17%，open_microwave 從 16/20 掉到 2/20。0.015 沒有測。
3. **Mixed L3 + 0.01 的合計 success rate 比 Clean 低 18 個百分點**（55% vs 73%），達到 `docs/g0_mixed_criteria.md` 前提條件 2 的 10 個百分點；但下降幾乎全部來自 stamp_seal 與 open_microwave，place_dual_shoes 沒有變（11/20）。
4. **open_microwave 的 Clean 是 19/20 = 95%**（Wilson 95% CI 76%–99%），高於 C 的 66.3%（53/80）與論文的 66%。原因未查明；兩台機器的 GPU 與 OIDN 路徑不同（C 的機器替換過 OIDN），也可能只是前 20 個 seed 偏容易。stamp_seal 70%（C 77.5%）與 place_dual_shoes 55%（C 62.5%）在區間內。
5. **日誌**：所有條件都沒有 OIDN 錯誤或 Traceback。

## 配對（同一個 seed 是否對應同一個 episode）
- 同一個 seed 在分開執行的 Shift L3、Mixed L3 + 0.01、Mixed L3 + 0.02 下，第一張輸入畫面與初始 proprio state 完全相同（stamp_seal，20/20）：場景與 pixel noise 可重現。
- **指令文字每次執行都不同**：RoboTwin 的 `generate_episode_descriptions` 使用沒有設 seed 的 Python `random`。LiLa-WAM 不讀指令，對模型沒有影響，但 meta 裡的 `instruction` 不能拿來配對。
- **expert 預檢在 place_dual_shoes、open_microwave 上不是確定性的**：同一個 seed 這次通過、下次可能不通過（Clean 預檢 34 個 seed 過 20、33 個過 20），因此各條件選到的 20 個 seed 只有 11–16 個與 Clean 相同；stamp_seal 是 20/20。上表的合計因此不是完全配對的比較。
  **正式錄製時**，要先把 Clean 那批的 `progress.json`（預檢結果的快取）複製到新 scenario 的輸出資料夾再開始錄，seed 才會與 Clean 一致。`scripts/tune_perturb.sh` 已改為自動這樣做。

## 提議的強度（待全組確認，見 `docs/decisions.md` 待決定區）
- **image：L3**（色溫 0.15、亮度 0.7、blur 1.5 px、noise 0.04）。
- **action noise：sigma = 0.01 rad**，rho = 0，gripper 不加。
- 依據：合計 success rate 約 55%，成功與失敗數量接近，240 個 episode 預期約 100 個失敗（前提條件 1 要求 ≥ 40）；0.02 會讓成功只剩約 17%。
- 風險：只有 20 個 episode、非完全配對、在不同機器上量的；C 的機器上 open_microwave 的 Clean 明顯較低，Mixed 的實際 success rate 可能比這裡更低。
