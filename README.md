# Adapt or Alarm?

**Four Principles for Sharing One Foresight Residual in World Action Models**
多模態人工智慧期末專題 · Group 9

## 研究摘要
World action model（WAM）會預測動作執行後的未來觀測；預測與實際觀測的差距稱為 **foresight residual**。
這個 signal 同時被 failure monitoring 當作 alarm、被 test-time training（TTT）當作 loss。若 TTT 連失敗也學進去，
alarm 就會失靈，我們稱為 **monitor blinding**。本研究在 LiLa-WAM（RoboTwin 2.0）上實證比較四種決定「哪些拿來學、哪些拿來 alarm」的 principle：

| Principle | 依據的資訊 | 規則 |
|---|---|---|
| A · Separate the roles | 模型結構 | policy 照常 TTT，另留一份 frozen copy 專門監控 |
| B · Split by time | 時間 | EMA baseline 吸收慢變化並拿來學，突然跳升才 alarm |
| C · Split by outcome | 任務結果 | 只學成功 episode 中的 false alarm 片段 |
| D · Split by space | 空間 | task region 只用來 alarm，其餘區域才拿來學 |

詳細的研究設計、分工與協作規則見 [CLAUDE.md](CLAUDE.md)；proposal 全文見 [docs/proposal.md](docs/proposal.md)。

## 成員
| 代號 | 姓名 | GitHub | 負責 |
|---|---|---|---|
| A | 林冠辰 | [@gclinian](https://github.com/gclinian) | perturbation code（Shift / Onset / Mixed）、principle C 的跨 episode 實作、LeWorldModel |
| B | 邱品諺 | [@itsnickchiu](https://github.com/itsnickchiu) | 正式錄製、T³VF-style 與 ActProbe-TCE baseline、closed-loop 主實驗 |
| C | 蔡承恩 | [@Arthur-Tsai](https://github.com/Arthur-Tsai) | offline replay、episode 層級校準、principle A1 / A2 / B / D、統計分析 |

## 目前進度（2026-12-08）
**G0 與 G0-Mixed 兩個 stop-loss gate 都未通過**：No-TTT 的 foresight residual 在這個模型上不是可靠的 failure signal。
依事先寫定的規則，研究轉為**報告負面結果並分析原因**（方向 (1)），不換題。

| Gate | 資料 | 主要指標 AUROC（門檻 ≥ 0.65） | same-task still-running | 結果 |
|---|---|---|---|---|
| G0 | Clean，3 任務 × 80 | 0.481 [0.400, 0.561] | — | 未通過 |
| G0-Mixed | Mixed，4 任務 × 80 | 0.602 [0.540, 0.660] | 0.580 [0.511, 0.647] | 未通過 |

- **G0（Clean，12/3）**：Clean 的失敗多是「差一點就成功」，畫面與動作都和成功非常相似；空間彙整（含 principle D 的 task region）與 ActProbe 式 TCE 也在隨機水準。詳見 [g0_2026-12-03.md](wam-research/results/g0_2026-12-03.md)。
- **G0-Mixed（12/8）**：在加了 image perturbation 與 action noise、失敗較明顯的 Mixed 上重測，判定標準事先登錄於 [docs/g0_mixed_criteria.md](docs/g0_mixed_criteria.md)。
  residual 比 Clean 多了部分訊號，但未達門檻；TCE 為 0.520，也未達 0.65。各任務差異大（stamp_seal 0.73、place_dual_shoes 0.54）。
  Exploratory：residual − novelty 的 0.745 在固定 window 下降到 0.526，主要來自 episode 長度；mean_t1 在固定 window 下仍有 0.631。詳見 [g0_mixed_2026-12-08.md](wam-research/results/g0_mixed_2026-12-08.md)。
- **錄製**：Clean 與 Mixed 共 4 任務（place_dual_shoes、stamp_seal、open_microwave、move_stapler_pad），各 80 episode；perturbation 設定已凍結（image L3 + action noise σ = 0.01）。
- **待全組決定**（[issue #9](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/9)）：負面結果報告的範圍、A–D 的比較是否保留部分、12/14 實驗截止與 12/18 報告前的分工；Claude 自主權規則（[PR #17](https://github.com/Arthur-Tsai/Adapt-or-Alarm/pull/17)）。
- **其他進行中**：LeWorldModel（A，[PR #11](https://github.com/Arthur-Tsai/Adapt-or-Alarm/pull/11)）、offline replay 框架（[#7](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/7)）。

決策紀錄見 [docs/decisions.md](docs/decisions.md)，各人進度見 [progress/](progress/README.md)。

## 第一次設定（每位成員）
1. 接受 GitHub 的 collaborator 邀請，然後 clone：
   ```
   git clone git@github.com:Arthur-Tsai/Adapt-or-Alarm.git
   ```
   要在自己的 GPU 機器上跑實驗的話，那台機器也 clone 一份。
2. 安裝 [Claude Code](https://docs.claude.com/en/docs/claude-code)，以及 GitHub CLI 並自己登入（Windows：`winget install GitHub.cli`，之後 `gh auth login`）。
3. （選用）在 repo 根目錄建立 `CLAUDE.local.md` 寫個人偏好，例如「我是成員 A」。這個檔案不會進 git。
4. 在 repo 資料夾啟動 Claude，第一句話：
   > 讀 CLAUDE.md 和 docs/，用你自己的話說明這個研究要做什麼、我負責什麼、下一步是什麼。

   如果它理解有誤，請修正 CLAUDE.md 並 commit，讓所有人的 Claude 都受益。

## 每天的流程
- **開工**：在 Claude 輸入 `/sync`，它會 pull 最新版本並整理全組進度。
- **工作**：在自己的分支開發；任務對應到 GitHub Issue。
- **收工**：輸入 `/handoff`，它會更新你的進度檔與決策紀錄，確認後 commit、push。
- 合併進 `main` 用 Pull Request。

## 不放進 repo 的東西
checkpoint、錄製的 episode 資料、log、任何 token 或密碼、機器的位址與帳號。論文 PDF 在 `papers/`，每篇的筆記在 `papers/notes/`。
