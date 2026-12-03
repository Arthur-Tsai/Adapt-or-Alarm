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

## 目前進度（2026-12-03）
- **環境**：C 的機器已重建完成，並修正模擬器的 OIDN denoising（舊版不支援該 GPU 架構，畫面未經過 denoising）。
- **Clean 錄製**：3 任務 × 80 episode，success rate 與論文相符（place_dual_shoes 62.5%、stamp_seal 77.5%、open_microwave 66.3%；論文 60 / 72 / 66）。
- **G0 stop-loss gate 未通過**：No-TTT 的 foresight residual 在 Clean 上的 failure detection AUROC = 0.481（95% CI [0.400, 0.561]），門檻為 ≥ 0.65。
  Exploratory 檢查顯示，空間彙整（含 principle D 的 task region）與 ActProbe 式 TCE 也都在隨機水準；Clean 的失敗多是「差一點就成功」，畫面與動作都和成功非常相似。
  詳見 [wam-research/results/g0_2026-12-03.md](wam-research/results/g0_2026-12-03.md)。
- **待全組決定**（[issue #9](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/9)）：G0 未通過後的方向、在 Mixed 上重測 G0 的 pre-registered decision criteria（[docs/g0_mixed_criteria.md](docs/g0_mixed_criteria.md)，必須在看到 Mixed 資料前確認）、Mixed 的錄製機器。
- **進行中**：A 的 perturbation code（Mixed 需要，[#1](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/1)）、B 的 3090 環境重現與第四個任務（[#3](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/3)）、C 的 offline replay 框架（[#7](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/7)）。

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
