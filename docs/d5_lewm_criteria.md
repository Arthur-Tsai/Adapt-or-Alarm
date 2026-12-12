# D5：LeWorldModel 上的 G0 式檢查 — decision criteria（pre-registered）

> **狀態**：**定案（2026-12-13 登錄）**。成員 A 提議（2026-12-11，PR #28）；同意：C（12/12）、B（12/12），都在 PR #28。本檔自提議以來內容沒有修改，只改了這一行。
> **登錄時的狀態**：還沒有錄製任何用於判定的 episode，也沒有對任何 LeWorldModel 資料計算過 AUROC。
> **規則**：定案之前不錄製用於判定的 episode，也不對任何 LeWorldModel 資料計算 AUROC。定案之後，指標、window、門檻與解讀規則一律不得修改。
> 起草時已看過的資料只有 pilot（seed 42，每個環境 50 個 episode，見 `wam-research/lewm/README.md`）：成敗、episode 長度，以及 residual 的描述統計。pilot 不納入判定。

## 1. 要回答的問題
`docs/plan_revision_2026-12-10.md` 的 D5：No-TTT 的 foresight residual 在 LiLa-WAM 上偵測不到失敗（G0 0.481、G0-Mixed same-task 0.580）。這是 LiLa-WAM 與 RoboTwin 特有的結果，還是換一個 world model 也一樣？

D5 用與 G0-Mixed 相同的量法（同一環境內比較、固定 window、只納入還在執行的 episode），在 LeWorldModel 上量一次。

## 2. 模型、環境與資料
- **模型**：官方公開的 checkpoint `quentinll/lewm-pusht`、`quentinll/lewm-tworooms`，凍結（No-TTT）、eval mode。
- **環境**：Push-T 與 Two-Room。pilot 在這兩個環境重現了論文的 success rate（96%、88%）。Cube 與 Reacher 不做（資料集未下載，Cube 約 102 GB）。
- **rollout**：`wam-research/lewm/collect_lewm.py`，官方的 planner 與評估設定（CEM、每個 action block 5 個環境步、預算 50 步、目標為同一條 expert 軌跡 25 步後的狀態）。失敗 = 預算內環境沒有回報成功。
- **episode**：新的取樣 seed，不用 pilot 的 42。
  - Push-T：`--n_episodes 1000 --seed 1`
  - Two-Room：`--n_episodes 400 --seed 1`
  - 同一環境的所有 episode 在同一種裝置上錄（CEM 的亂數依裝置而定）。
  - 起點與 pilot 重複的 episode 剔除；跨批次重複的起點只算一次。
- **數量的依據**：pilot 的失敗率是 Push-T 2/50、Two-Room 6/50，上述數量預期各有 40 個以上的失敗。依 pilot 的速度（CPU 上 50 個 episode 約 250 秒），兩個環境合計約 2 小時；RTX 4090 上的 smoke test（Push-T、seed 7、12 個 episode，只確認流程，不納入判定，未看 residual）約每個 episode 0.6 秒。

## 3. 前提條件（不看 residual 就能檢查）
每個環境在 window 內（第 4 節）要有 **至少 30 個失敗與 30 個成功**，才做判定。

失敗不足 30 個時，用下一個 seed（2，再不足用 3）加錄同樣數量的一批，只看成敗來決定是否加錄。加錄兩批後仍不足，該環境記為 **inconclusive**，不做判定。

## 4. 指標與門檻
程式：`wam-research/lewm/g0_lewm.py`（AUROC 與 bootstrap 直接呼叫 `analysis/g0_same_task.py`，未修改）。兩個環境**分開判定**，不合併（兩者的 residual 量級差約 10 倍）。

1. **residual**：`r_mse[j]` = 以實際執行的動作預測下一個 block 邊界的 embedding，與實際 embedding 的均方差（LeWorldModel 訓練 loss 所用的距離）。
2. **固定的 window W**（residual 個數）：W = floor(Q1 / 5)，Q1 為 pilot 成功 episode 步數的下四分位數。
   - Push-T **4**（Q1 = 23；pilot 的 48 個成功中 44 個至少有 4 個 residual）
   - Two-Room **1**（Q1 = 8.75；44 個成功中 39 個至少有 1 個 residual）
3. **still-running**：至少有 W 個 residual 的 episode 才納入；分數 = 前 W 個 residual 的最大值。
4. **AUROC**：失敗為正類，只比較同一環境內的 failure–success pair，平手算 0.5。
5. **95% CI**：對該環境的 episode 有放回地重抽 2000 次（seed 0），重抽後再套用第 3 點的篩選，取百分位區間。
6. **「偵測得到」**：AUROC ≥ 0.65，且 95% CI 下界 > 0.5（與 G0 相同）。否則為「偵測不到」。
7. **「超出畫面變化」**：AUROC(max `r_mse`) − AUROC(max `novelty_mse`) ≥ 0.05，且差值的 95% CI 下界 > 0（兩個分數用同一組重抽）。`novelty_mse` 是相鄰兩個實際 embedding 的均方差，即「預測畫面不變」的 baseline。

## 5. 一併報告、但不影響判定的數字
1. `r_cos`（與 LiLa-WAM residual 同形式）的最大值、`r_mse` 的平均值、`r_mse − novelty_mse` 的最大值，各自的 AUROC 與 CI。
2. W = 1 到 10 每一種 window 長度的 AUROC，以及各長度下納入的失敗與成功數。
3. 失敗與成功 episode 的 residual 個數。
4. `analysis/eval_pitfalls.py`（D2，PR #25）的 length null、noise null 與逐 block AUROC。

## 6. 事先寫定的解讀規則
| 結果 | 解讀 | 報告的寫法 |
|---|---|---|
| 至少一個環境「偵測得到」，且「超出畫面變化」 | foresight residual 在另一個 world model 上能區分失敗 | LiLa-WAM 的負面結果限定為「在 LiLa-WAM 與 RoboTwin 上偵測不到」，不寫成 world model residual 的共通限制。兩個平台在模型、任務、失敗類型上都不同，報告列出這些差異，不指定原因 |
| 至少一個環境「偵測得到」，但沒有「超出畫面變化」 | 失敗能從畫面變化看出，world model 的預測沒有提供額外資訊 | 與 LiLa-WAM 上 residual 不優於 novelty 的結果並列，同樣不寫成共通限制 |
| 有判定的環境都「偵測不到」（至少一個環境有判定） | 與「共通限制」的說法一致 | 寫成「在第二個 world model 上也沒有看到」，註明證據只有一個模型、一到兩個 2D 環境，不宣稱普遍成立 |
| 兩個環境都 inconclusive | D5 沒有結論 | 只報告描述統計與原因 |

## 7. 已知限制（事先接受）
1. LeWorldModel 的失敗是「預算內沒走到目標」，沒有明顯的物理事件，與 RoboTwin 的失敗性質不同。
2. window 很短。Two-Room 的 W = 1 只看第一個 block 的預測誤差，較晚才出現的失敗訊號看不到。這是「只比較還在執行的 episode」的代價：Two-Room 有一半的成功在 17 步內結束。
3. 評估的起點與目標取自官方評估設定指定的資料集（Push-T 是 `pusht_expert_train`，Two-Room 是 `tworoom`），屬於模型熟悉的分佈。
4. residual 的定義與 LiLa-WAM 不同（192 維 embedding 的均方差，對比 patch 特徵的 cosine）；`r_cos` 一併報告以供對照。
5. pilot 的 residual 描述統計在起草前已看過（README 的表格，整個 episode 的最大值，受長度影響）。選 `r_mse` 為主要分數的理由是它等於訓練 loss 的距離，不是依據 pilot 的數字。

## 8. 時程
- 定案後錄製，12/16–12/18 判定（計畫的時程）。結果寫進 `docs/decisions.md` 與 `wam-research/results/`。
- D5 在計畫的刪減順序中排第三。若被刪減，本檔保留，報告註明 D5 未執行。

## 9. 指令
```bash
python lewm/collect_lewm.py --env pusht   --policy quentinll/lewm-pusht    --n_episodes 1000 --seed 1 --batch 50 --out_root <local disk>/lewm_d5/pusht_s1
python lewm/collect_lewm.py --env tworoom --policy quentinll/lewm-tworooms --n_episodes 400  --seed 1 --batch 50 --out_root <local disk>/lewm_d5/tworoom_s1
python lewm/g0_lewm.py --root <...>/pusht_s1 --root <...>/tworoom_s1 \
    --pilot_root <pilot pusht out_root> --pilot_root <pilot tworoom out_root> \
    --confirm_registered --out results/d5_lewm_<date>.txt
```
`g0_lewm.py` 沒有 `--confirm_registered` 就不計算 AUROC；定案並登錄後才加上。
