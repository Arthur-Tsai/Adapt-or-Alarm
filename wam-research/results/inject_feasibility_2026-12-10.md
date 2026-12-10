# Inject scenario 可行性檢查（2026-12-10，成員 A）

**性質**：`docs/plan_revision_2026-12-10.md`（PR #22）4.1 節指定的 1 天可行性檢查，全部是初步結果（每格 20 個 episode、1 個 seed 序列）。
**只看了成敗與物理是否合理**：沒有對這批資料計算 residual、novelty、AUROC 或任何監控指標；這批資料不用於 G0-Inject。第 4 節只用到 episode 的長度。
**機器**：RTX 4090（driver 535.309.01）。資料約 18 GB，放在該機器的本機磁碟，不 commit。
**程式**：分支 `a/inject`（`collect/inject.py`、`collect/inject_config.yaml`、`scripts/tune_perturb.sh` 的 `inject:<event>` 條件）。模型為凍結的 LiLa-WAM（No-TTT）。設定狀態為 provisional。

## 1. 條件
- 在 Clean 條件下，於第 s 步發生一次事件；s 與同 seed 的 Onset 開始步相同（`perturb_config.yaml` 的 `onset` 區塊，u ~ U(0.3, 0.7) × `ref_steps`）。事件在該步的動作送進模擬器之前套用，policy 當下看到的畫面還沒有變化，下一次 replan 的畫面才看得到。
- **(a) displace**：把任務物體水平瞬移，高度與姿態不變、速度歸零。方向均勻隨機，距離先抽 5–10 cm。
  - 落點必須是空的：物體的 bounding box 移到落點後，不能和兩隻手臂的任何 link、或其他任務物體的 bounding box 重疊（間隔 1 cm）。重疊時沿同一方向每次加 1 cm，最多到 20 cm；還是不行就重抽方向。抽到的距離與實際用的距離都記在 episode 的 meta。
  - place_dual_shoes 有兩隻鞋，每個 episode 隨機選一隻。
  - open_microwave 沒有可以移動的物體（微波爐是固定底座的 articulation）。這裡跑的是替代做法 `joint_reset`：把門的關節角度設回 episode 開始時的值。**這和「物體位移」不是同一種事件**，是否採用需要全組決定。
- **(b) release**：兩個夾爪的指令強制為全開，持續 16 個 control step（一個 replan 間隔）。這是動作層級的事件，記錄在 `act_exec`，policy 的 plan 不變。
- 每格取同任務 Clean 的前 20 個 seed（沿用 Clean 的 `progress.json`）。move_stapler_pad 的 Clean 20 個 episode 是這次在同一台機器上補錄的。

## 2. Success rate（成功數 / 20，與同 seed 的 Clean 比較）

| 任務 | Clean | (a) displace | 與 Clean 的差 | (b) release | 與 Clean 的差 |
|---|---|---|---|---|---|
| stamp_seal | 14 | 0 | −70 | 16 | +10 |
| move_stapler_pad | 13 | 0 | −65 | 9 | −20 |
| place_dual_shoes | 11 | 0 | −55 | 3 | −40 |
| open_microwave | 19 | 8（`joint_reset`） | −55 | 15 | −20 |
| 合計 | 57/80 = 71% | 8/80 = 10% | −61 | 43/80 = 54% | −18 |

差值的單位是百分點。n = 20 時單一比例的 95% CI 約 ±20 個百分點。

逐 seed 配對（Clean 成功的 seed 中，注入後失敗的個數）：
- displace：stamp_seal 14/14、move_stapler_pad 13/13、place_dual_shoes 11/11、open_microwave 11/19。沒有 Clean 失敗、注入後成功的 seed。
- release：stamp_seal 2/14（另有 4 個 seed 由失敗變成功）、move_stapler_pad 5/13（1 個變成功）、place_dual_shoes 8/11、open_microwave 5/19（1 個變成功）。

事件發生時夾爪的狀態（至少一個夾爪是閉合的 episode 數）：stamp_seal 8/20、move_stapler_pad 16/20、place_dual_shoes 20/20、open_microwave 20/20。
- release 在夾爪閉合的 episode 裡仍有不少成功（stamp_seal 5/8、move_stapler_pad 7/16、open_microwave 15/20）：policy 之後會重新夾起來。
- displace 在夾爪閉合時，等於物體從夾爪裡消失、出現在旁邊再掉到桌面。

open_microwave 的 `joint_reset`：20 個 episode 中有 7 個在事件發生時門還沒被打開（角度 < 0.02 rad），重設沒有改變任何東西，這 7 個全部成功（Clean 也是 7/7）。其餘 13 個門已經打開（最大 0.5 rad），注入後成功 1/13（Clean 12/13）。

失敗的 displace episode 都跑到步數上限（stamp_seal 400、move_stapler_pad 400、place_dual_shoes 600、open_microwave 1500 步）。

## 3. 物理是否合理
監看方式：事件之後 48 個 control step 內，記錄被移動物體的最大速度、最高與最低高度、最後位置；另外看了事件前後的畫面（下圖與另外幾張未 commit 的對照圖）。

**第一版（只要求落點離夾爪中心與其他物體 6 cm）在 place_dual_shoes 上不合理**：事件發生時鞋子都在閉合的夾爪裡，移 5–10 cm 之後仍和夾爪重疊，20 個 episode 中有 16 個鞋子被彈飛、掉到桌面外（最大速度 1.1–6.9 m/s，最遠離原位約 18 m）。其他三個任務沒有這個問題。這一版的資料不用。

**第二版（加上 bounding box 檢查，就是第 1 節描述的做法）**，四個任務重跑：

| 任務 | 實際位移距離 | 距離被加長的 episode | 最大速度（中位數 / 最大） | 48 步後的高度 | 被彈飛或穿過桌面 |
|---|---|---|---|---|---|
| stamp_seal | 6.4–14.1 cm | 13/20 | 0.001 / 0.08 m/s | 都在桌面 | 0/20 |
| move_stapler_pad | 8.2–16.1 cm | 18/20 | 0.001 / 1.18 m/s | 都在桌面 | 0/20 |
| place_dual_shoes | 14.9–19.9 cm | 20/20 | 0.054 / 1.49 m/s | 都在桌面 | 0/20 |

- 大於 1 m/s 的速度出現在物體被夾在空中時：瞬移後從最多約 16 cm 的高度落到桌面，是自由落體的量級。
- 每次都找得到落點（20/20 套用，最多抽 7 次方向）。
- **實際距離比提議的 5–10 cm 大**：bounding box 檢查偏保守（手臂 link 的 box 涵蓋範圍大），而且鞋子本身長，要離開夾爪至少要移約 15 cm。
- open_microwave 的 `joint_reset` 與 release 沒有瞬移物體，沒有觀察到不合理的畫面。
- 兩版的 open_microwave（程式沒有變動的部分）20 個 episode 逐 chunk 的影像、動作完全相同，再次確認這台機器上同 seed 可重現。

![事件前後的畫面](inject_feasibility_2026-12-10.jpg)

每列一個 episode，欄位是第 k_e − 1 到 k_e + 4 次 replan 的畫面（k_e = floor(s / 16)，事件發生在這個 chunk 執行期間，k_e + 1 是第一張看得到事件的畫面）。上四列是 displace（第二版），下兩列是 release。

從這幾張圖看，displace 之後 policy 多半照原本的軌跡繼續做（例如手臂空著移到鞋盒上方）。這只是少數幾個 episode 的觀察，沒有量化。

## 4. 對照計畫書的選擇規則
規則（4.1 節）：選讓 success rate 比 Clean 低 ≥ 30 個百分點、且畫面上沒有穿模或爆炸的那一種；兩種都符合時選 (a)。

- **(a) displace**：四個任務都低 ≥ 30 個百分點（−55 到 −70）；第二版沒有穿模或彈飛。但 open_microwave 用的是 `joint_reset`，不是物體位移。
- **(b) release**：只有 place_dual_shoes 低 ≥ 30 個百分點（−40）；stamp_seal 沒有下降（+10），move_stapler_pad 與 open_microwave 各 −20；合計 −18。

## 5. 只和 episode 長度有關的一點（給 G0-Inject 的 window 定義參考）
r_k 需要第 k 與第 k + 2 次 replan 的畫面，所以一個有 n 張畫面的 episode 只有 r_0 … r_{n−3}。Clean 成功的 episode 結束得早，事件之後剩下的 residual 個數有限。以這 20 個 seed 的 Clean 成功 episode 計算：

| 任務 | Clean 成功數 | 從 r_{k_e} 起有 ≥ 3 個 | 從 r_{k_e − 1} 起有 ≥ 3 個 |
|---|---|---|---|
| stamp_seal | 14 | 10 | 13 |
| move_stapler_pad | 13 | 11 | 13 |
| place_dual_shoes | 11 | 11 | 11 |
| open_microwave | 19 | 17 | 19 |

- 第一個「預測時還沒看到事件、預測目標已經看到事件」的 residual 是 r_{k_e − 1}（目標是第 k_e + 1 張畫面）。
- window 若從 r_{k_e} 起算 3 個，部分 Clean 成功 episode 湊不滿 3 個；取最大值時個數少的一方分數偏低，這和 G0-Mixed 遇到的長度問題是同一類。

## 6. 沒有做的
- 沒有計算任何 residual 或監控指標。
- 沒有在 B 的 RTX 3090、C 的機器上跑；不同機器上 expert 預檢與 rollout 是否一致沒有驗證。
- 每格只有 20 個 episode、1 個 seed 序列；距離、release 的持續步數都只試了一組值。
- 沒有檢查事件在 head camera 畫面中是否每次都看得到（例如物體被移到畫面外）。

## 7. 需要全組決定（錄製前）
1. 事件選哪一種。
2. open_microwave 怎麼處理：採用 `joint_reset`、改用 release、或這個任務不做 Inject。若採用 `joint_reset`，門還沒打開時事件沒有效果（這次 7/20）。
3. displace 的距離：維持「先抽 5–10 cm、被擋住時加長到最多 20 cm」，或直接改抽較大的範圍。
4. G0-Inject 的 window 起點與長度（第 5 節）。
5. 決定後把 `inject_config.yaml` 改為 frozen，記入 `docs/decisions.md`。
