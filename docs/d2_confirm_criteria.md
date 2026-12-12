# D2 確認實驗：`late_mean` 在新 seed 的 Mixed 上 — decision criteria（pre-registered）

> **狀態**：**定案（2026-12-13 登錄）**。成員 A 提議（2026-12-11，PR #27）；同意：C（12/12）、B（12/12），都在 PR #27。本檔自提議以來內容沒有修改，只改了這一行。
> **登錄時的狀態**：新 seed 的 Mixed 已錄好（12/11）；只看過成敗與 episode 長度（window 內失敗 150、成功 166，前提條件已滿足），沒有開啟特徵，沒有計算 residual、AUROC 或任何監控指標。
> **規則**：定案之前，不對新錄的資料計算 residual、AUROC 或任何監控指標；定案之後，分數、window、門檻與解讀規則一律不得修改。
> **不改變任何已登錄的判定**：G0-Mixed 依登錄的分數為「未通過」，不論本檔的結果如何都不變。G0-Inject、G2-Mixed 的標準也不受影響。

## 1. 背景與要檢驗的假設
D2（`wam-research/results/eval_pitfalls_2026-12-11.md` 第 4.5 節）在登錄的 Mixed 資料上看到：

| 分數（同任務、固定 W_g、只納入還在執行的 episode） | AUROC（95% CI） |
|---|---|
| 登錄的分數：window 內的最大值（max_t1） | 0.580 [0.511, 0.647] |
| window 後半的平均（`late_mean`） | 0.711 [0.653, 0.766] |

`late_mean` 是 post hoc：看過逐 chunk 的表之後才定義，一共試了 4 個分數，定義與評估用同一批 320 個 episode。所以 0.711 不能當作結論。

**假設**：Mixed 下，window 後半的平均 residual 能在同任務內區分失敗與成功；取最大值會把這個訊號蓋掉。本檔用沒有參與定義的 episode 檢驗它。

## 2. 資料
- **scenario**：Mixed，`wam-research/collect/perturb_config.yaml`（status: frozen），與登錄的 Mixed 相同。模型是凍結的 LiLa-WAM（No-TTT），同一個 checkpoint。
- **episode**：4 個任務各 80 個，`collect_rollouts.py --scenario mixed --seed 1`。episode seed 從 200000 起；登錄的資料用 100000 起的 seed，兩者不重疊。
- **機器**：A 的 RTX 4090，四個任務都在這一台錄。登錄的 Mixed 是在 C 的機器（三個任務）與 B 的 RTX 3090（move_stapler_pad）上錄的。
- **錄製程式**：repo commit `163da8b`。
- **錄製時間**：12/11 晚上開始，早於本檔定案。定案前對這批資料只看成敗與 episode 長度（檢查第 3 節的前提條件），不讀取特徵。

## 3. 前提條件（不看 residual 就能檢查）
四個任務合計，window 內（第 4 節）要有**至少 40 個失敗與 40 個成功**。

不足時，每個任務用接下來的 seed 加錄 40 個（`--n_episodes 120`），只看成敗來決定。加錄一次後仍不足，記為 **inconclusive**，不做判定。

## 4. 指標與門檻
程式：`wam-research/analysis/d2_confirm.py`。分數直接呼叫 `eval_pitfalls.py` 的 `time_aware_scores`（commit `9b35c46` 之後沒有改過），算出來的就是該程式 post hoc 表中 `late_mean` 的「all tasks」那一格。

1. **residual**：r_k = 1 − 所有 patch 平均 cos(pred_t1[k], feat[k+2])，與 `g0.py` 相同。
2. **window**：G0-Mixed 登錄的 W_g，不重新計算。至少有 W_g 個 residual 的 episode 才納入。
3. **分數**：`late_mean` = k = floor(W_g / 2) 到 W_g − 1 的平均 residual。

   | 任務 | W_g | 後半 |
   |---|---|---|
   | open_microwave | 10 | k = 5–9 |
   | place_dual_shoes | 11 | k = 5–10 |
   | move_stapler_pad | 7 | k = 3–6 |
   | stamp_seal | 6 | k = 3–5 |
4. **AUROC**：失敗為正類，只比較同任務的 failure–success pair，四個任務的 pair 合計，平手算 0.5。
5. **95% CI**：各任務內對 episode 有放回地重抽 2000 次（seed 0），與 G0-Mixed 的 same-task 指標相同。
6. **判定**：
   - **重現**：AUROC ≥ 0.65，且 CI 下界 > 0.5（門檻與 G0 相同）。
   - **高於隨機但未達門檻**：CI 下界 > 0.5，但 AUROC < 0.65。
   - **未重現**：CI 下界 ≤ 0.5。
7. **「優於最大值」**：同一批 episode、同一組重抽下，`late_mean` 的 AUROC 減 max_t1 的 AUROC，差值的 CI 下界 > 0。

## 5. 一併報告、但不影響判定的數字
1. 各任務的 `late_mean` 與 max_t1，以及各任務 window 內的失敗與成功數。
2. novelty（相鄰畫面特徵的變化）在 window 後半的平均，以及它與 `late_mean` 的差值。
3. `eval_pitfalls.py` 在這批資料上的完整輸出（其他分數、對照分數、逐 chunk 的表）。
4. 同一個分數在已錄好的 Clean、Shift、Onset 上的結果。這三個 scenario 的失敗類型與 Mixed 不同，只當對照，不用來支持或否定第 1 節的假設。**本檔定案之後才跑。**

## 6. 事先寫定的解讀規則
| 結果 | 解讀 | 報告的寫法 |
|---|---|---|
| 重現，且優於最大值 | 假設成立：失敗的訊號在 window 後段，取最大值會蓋掉它 | G0-Mixed 維持「依登錄的分數未通過」。另外報告：事後定義、並在新 seed 上確認的分數達到多少。第一部分的結論由「residual 偵測不到失敗」改為「登錄的最大值分數偵測不到；考慮時間位置的平均在後段有訊號」 |
| 重現，但沒有優於最大值 | 後半的平均在新資料上達到門檻，但沒有證據顯示它比最大值好 | 兩個數字並列，不寫「最大值把訊號蓋掉」 |
| 高於隨機但未達門檻 | 有訊號，但弱於 G0 的門檻 | 照實報告，結論維持負面結果，附註這個弱訊號 |
| 未重現 | 0.711 來自事後挑選 | 寫進 D2，作為「事後挑分數會高估」的例子；結論維持負面結果 |
| inconclusive | 失敗或成功數不足 | 只報告成敗數與原因 |

不論結果如何，**後續實驗的安排（Inject、RQ1、RQ2、診斷）不因本檔自動改變**；要調整的話另行由三人決定。

## 7. 已知限制（事先接受）
1. **機器不同**：這是「新 seed 加上另一台機器」的重現。未重現時，無法區分是分數本身不成立，還是機器造成的差異。
2. **各任務的失敗率可能與登錄的資料不同**：tuning 時（相同設定、與登錄資料同一個 seed 範圍的前 20 個 episode），open_microwave 在這台機器上是 16/20 成功，登錄的資料是 30/80 成功。登錄資料上的 0.711 主要來自 open_microwave（0.890），其餘三個任務依 pair 數加權是 0.651。這台機器上 open_microwave 的失敗若偏少，合計的數字會主要反映其餘三個任務。
3. W_g 來自 C、B 機器上的 Clean，沒有用這台機器重算。
4. 只有一個 checkpoint、一組 perturbation 強度。
5. 「後半」的切法是在登錄的資料上挑的；本檔只檢驗這一個切法，不再嘗試其他切法。

## 8. 時程
- 錄製約 3 小時（12/11 晚上到 12/12）。
- B、C 同意並登錄後立即判定；希望在 12/15（G0-Inject 判定日）之前完成。結果寫進 `docs/decisions.md`、`wam-research/results/` 與 `results.tsv`。

## 9. 指令
```bash
python collect/collect_rollouts.py --task <task> --scenario mixed --n_episodes 80 --seed 1 --out_root <local disk>/holdout_mixed_s1
python analysis/d2_confirm.py --root <local disk>/holdout_mixed_s1/mixed --confirm_registered --out results/d2_confirm_<date>.txt
```
`d2_confirm.py` 沒有 `--confirm_registered` 就不計算 AUROC，也拒絕 seed 小於 200000 的 episode。
