# 研究計畫修訂（2026-12-10，草案）

> **狀態**：成員 C 提議，**待 A、B 同意**（T3：研究方向）。同意後才把對應的決定寫進 `docs/decisions.md`、更新 `CLAUDE.md`。
> 本檔不修改任何已登錄的標準：G0、G0-Mixed 的判定維持未通過，也照第 6 節轉為方向 (1)。本修訂是在方向 (1) 之上**新增**一個受控實驗，並重新安排 12/23 截止前的時程。

## 1. 為什麼要大改
- G0（Clean，0.481）與 G0-Mixed（0.602，same-task 0.580）都未通過：在**自然發生**的失敗上，foresight residual 幾乎偵測不到。
- 原本的研究問題（TTT 會不會讓 monitor 失明、哪個原則能維持監控）有個前提：monitor 本來看得見失敗。前提不成立時，No-TTT 對 Naive-TTT 的比較幾乎一定是「看不出差異」，提供的資訊很少。
- 只剩「G0 沒過＋一個看不出差異的 G2」，報告會很單薄。
- 實際截止是 **12/23**（不是 12/18），從今天算還有 13 天，足夠加一個受控實驗。

## 2. 修訂後的研究問題
| | 問題 | 資料 | 狀態 |
|---|---|---|---|
| **RQ0（新，主軸之一）** | 在自然發生的失敗上，foresight residual 能不能當 failure monitor？**為什麼不能？** | Clean、Mixed（已錄好） | 判定已完成，補診斷 |
| **RQ1（保留，改在受控條件下回答）** | 當失敗明確、monitor 看得見時，naive TTT 會不會造成 monitor blinding？分開量測 SNR gain 與 failure absorption | 新的 **Inject** scenario | 新增 |
| **RQ2（縮小）** | 在受控條件下，原則 A、B、D 能否維持監控？ | Inject（offline replay） | 只做 offline、不做 closed-loop |
| RQ3（刪除） | 維持監控的 success rate 代價 | closed-loop | 刪除 |

一句話：**「在自然失敗上 residual 不是好的 monitor（並說明原因）；在 monitor 看得見的受控失敗上，TTT 會不會讓它失明，哪些原則能防止。」**

## 3. 第一部分：RQ0 診斷（為什麼偵測不到）
只用已錄好的資料，不需要新的錄製。

| # | 分析 | 回答什麼 | 負責 |
|---|---|---|---|
| D1 | **動作依賴性**：用 replay 分別代入實際執行的動作、同一 episode 打亂順序的動作、隨機動作，重算預測與 residual | WAM 的預測看不看動作？若換了動作預測幾乎不變，residual 原理上就偵測不到執行層面的失敗（回應助教提問） | C（用 B 的 replay） |
| D2 | **評估陷阱**：task prior、clock confound、episode 長度（max_t1 − novelty 0.745 → 0.526；只看 residual 個數的 AUROC = 1.000） | 常見的 pooled AUROC 會被什麼灌水 | A（g0_same_task 的作者） |
| D3 | **失敗事件對齊**：在 Mixed 的失敗 episode 標出失敗發生的時間點（物體掉落、夾空等，依模擬器狀態自動判斷），看 residual 有沒有在之後升高 | 失敗發生時 residual 有沒有反應 | C |
| D4 | **任務差異**：stamp_seal 0.73 對 place_dual_shoes 0.54；搭配 `g0_mixed_criteria.md` 第 5 節的失敗畫面範例、H 區平均、前 5 個 chunk | 哪種失敗看得到、哪種看不到 | C |
| D5 | **LeWorldModel 上的 G0 式檢查**：No-TTT residual 能否偵測失敗 | 偵測不到是 LiLa-WAM 特有，還是 world model residual 的共通限制 | A |

D1–D4 是 exploratory，報告時標明；D5 在跑之前把判定方式寫進 `decisions.md`。

## 4. 第二部分：受控的失敗注入（Inject scenario）
### 4.1 設計
- 在 Clean 條件下，於第 s 步對任務物體施加一次**物理事件**，s = round(U(0.3, 0.7) × ref_steps)，沿用 Onset 的時間機制與 `ref_steps`。
- 候選事件（A 先做 1 天的可行性檢查，**只看成敗與物理是否合理**，不算 residual）：
  - (a) **物體位移**：把任務物體沿水平方向瞬間移動 Δ（例如 5–10 cm，方向隨機）；
  - (b) **強制鬆開夾爪**：持續 k 步，讓已夾起的物體掉落。
- 事件的選擇規則事先寫定：選讓 success rate 比 Clean 低 ≥ 30 個百分點、且畫面上沒有穿模或爆炸的那一種；兩種都符合時選 (a)。
- 每個任務 80 個 episode，seed 與同任務的 Clean 相同；控制組就是已錄好的同 seed Clean。
- 錄製機器照同機器規則：前三個任務在 C 的機器，move_stapler_pad 在 B 的 3090。

### 4.2 Gate：G0-Inject（**錄製前登錄，看到資料後不改**）
- 主要指標：**事件後固定 window 的 AUROC**。正類 = Inject 中失敗的 episode，負類 = 同 seed Clean 中成功的 episode；分數 = 事件發生的那個 chunk 起算 W = 3 個 residual 的最大值（Clean 用同一個 s）。只比同一任務內的 pair（沿用 `g0_same_task.py` 的 pair 方法）。
- 通過條件：AUROC ≥ 0.75 且 95% CI 下界 > 0.5，**而且** residual 比 novelty（照抄目前畫面）高 ≥ 0.05、差值的 CI 不含 0。
  - 第二項是為了排除「只是畫面變了」：物體位移本身就會讓畫面改變，residual 必須比單純的畫面變化更能偵測。
- 通過 → 第三部分照計畫做。未通過 → 「連明顯的物理事件都偵測不到」，強化第一部分的負面結論，第三部分改為只做 D1–D5。
- 門檻數字（0.75、W = 3、0.05）是提議值，**全組同意後、錄製前**定案。

## 5. 第三部分：RQ1、RQ2（G0-Inject 通過才做）
- 平台：B 的 offline replay（`wam-research/replay/`），Naive-TTT 用已依登錄規則選定的設定（只更新 64 個 query、Adam、lr 3e-2、每次 replan 1 步）。
- 串流：每個任務把 80 個 Clean 與 80 個 Inject episode 依固定的 order seed 交錯排列，跑多個 order seed。
- **RQ1**：
  - SNR gain：Naive-TTT 讓 Clean 段的 residual 下降多少。
  - failure absorption：同一種注入事件在串流中重複出現時，Naive-TTT 的 residual 反應是否越來越小。
  - blinding：Naive-TTT 與 No-TTT 的事件 window AUROC 差值（paired bootstrap 95% CI）。G2 門檻沿用 proposal：差值 ≤ −0.05 且 CI 不含 0。
- **RQ2**（offline，成本低）：
  - A1／A2：監控用 frozen copy 的 residual（就是 No-TTT 的分數），policy 側照常 TTT；A2 的 ACI 依 episode 成敗調整 threshold。
  - B：EMA baseline 吸收慢變化，只在跳升時 alarm，延遲 D 次 replan 才提交更新。
  - D：task region H 只用來 alarm，其餘區域才拿來學。
  - C（依結果分）：A 有空才做。
- 所有超參數只用 Clean 的 validation split 選，選擇規則先 commit 再跑。

## 6. 刪除的部分
- closed-loop 主實驗與 RQ3、T³VF-style baseline、ActProbe-TCE 作為正式 baseline（TCE 保留為對照指標）。
- 前三個任務的 Shift、Onset 錄製（move_stapler_pad 已錄好的 Shift、Onset 保留為 held-out，不排進主線）。
- 原則 C（除非 A 有空）。

## 7. 分工
| 成員 | 負責 |
|---|---|
| A | Inject 的事件實作與可行性檢查（perturbation code 的延伸）；D2 評估陷阱；D5 LeWorldModel 檢查；有空時原則 C |
| B | replay 框架；RQ1（No-TTT 對 Naive-TTT，Mixed 與 Inject）；move_stapler_pad 的 Inject 錄製 |
| C | D1、D3、D4 診斷；前三個任務的 Inject 錄製；G0-Inject 判定；RQ2 的原則 A1、A2、B、D；統計分析；報告統整 |
| 全組 | 報告與簡報（12/20–12/23） |

## 8. 時程（截止 12/23）
| 日期 | 里程碑 |
|---|---|
| 12/10（三） | 本提議在 #9 討論，全組同意 |
| 12/11（四） | A：注入事件的可行性檢查（只看成敗）；C：D1 動作依賴性；B：Mixed 的 No-TTT 對 Naive-TTT |
| 12/12（五） | **登錄** Inject 設計與 G0-Inject 門檻（commit 於錄製前）；A 合併注入程式 |
| 12/13–12/14 | 錄 Inject：C 前三個任務（約 3–4 GPU 小時）、B move_stapler_pad |
| 12/15（一） | G0-Inject 判定；D3、D4 完成 |
| 12/16–12/18 | 通過：RQ1（B）、RQ2（C）；D5（A）。未通過：全力做診斷與 D5 |
| **12/19（五）** | **所有實驗凍結**，結果寫進 `wam-research/results/` |
| 12/20–12/22 | 報告與簡報初稿、互相 review |
| **12/23（二）** | **繳交** |

延誤時依序刪減：原則 C → RQ2 的原則 D → D5 LeWorldModel → 第二個 order seed。**RQ0 的診斷（D1–D4）與 G0-Inject 判定不刪減。**

## 9. 風險
- **注入事件做不出來或不穩定**（例如物體穿模）：A 的 1 天檢查若兩種事件都失敗，第二部分取消，回到「方向 (1) + 診斷」。
- **G0-Inject 未通過**：本身就是有力的結果（連明顯事件都看不到），配合 D1 可以解釋原因。
- **Inject 的偵測只來自畫面變化**：已由 G0-Inject 的第二個條件（residual 對 novelty）處理。
- **注入是人為的**：報告中明確說明 Inject 是受控測試環境，回答「monitor 看得見時 TTT 會怎樣」，不代表自然失敗。

## 10. 需要全組決定
1. 是否採用本修訂（加入 Inject、刪除 closed-loop 與 RQ3）。
2. G0-Inject 的門檻與 window（0.75、W = 3、residual 對 novelty 0.05）。
3. 注入事件的候選與選擇規則。
4. 分工與時程。
5. 同意後要更新的地方：`docs/decisions.md`（新增已定案條目）、`CLAUDE.md`（研究摘要、時程、「主實驗不刪減」那一句、分工）、`README.md`。
