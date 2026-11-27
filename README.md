# Adapt or Alarm?

**Four Principles for Sharing One Foresight Residual in World Action Models**
多模態人工智慧期末專題 · Group 9

研究內容、分工與協作規則見 [CLAUDE.md](CLAUDE.md)；proposal 全文見 [docs/proposal.md](docs/proposal.md)。

## 第一次設定（每位成員）
1. 接受 GitHub 的 collaborator 邀請，然後 clone：
   ```
   git clone <repo 網址>
   ```
   要在工作站或自己的 GPU 機器上跑實驗的話，那台機器也 clone 一份。
2. 安裝 [Claude Code](https://docs.claude.com/en/docs/claude-code)，以及 GitHub CLI 並自己登入（Windows：`winget install GitHub.cli`，之後 `gh auth login`）。
3. 在 `progress/README.md` 填上自己的姓名與 GitHub 帳號。
4. （選用）在 repo 根目錄建立 `CLAUDE.local.md` 寫個人偏好，例如「我是成員 A」。這個檔案不會進 git。
5. 在 repo 資料夾啟動 Claude，第一句話：
   > 讀 CLAUDE.md 和 docs/，用你自己的話說明這個研究要做什麼、我負責什麼、下一步是什麼。

   如果它理解有誤，請修正 CLAUDE.md 並 commit，讓所有人的 Claude 都受益。

## 每天的流程
- **開工**：在 Claude 輸入 `/sync`，它會 pull 最新版本並整理全組進度。
- **工作**：在自己的分支開發；任務對應到 GitHub Issue。
- **收工**：輸入 `/handoff`，它會更新你的進度檔與決策紀錄，確認後 commit、push。
- 合併進 `main` 用 Pull Request。

## 不放進 repo 的東西
checkpoint、錄製的 episode 資料、log、任何 token 或密碼、伺服器帳號與 IP。論文 PDF 在 `papers/`，每篇的筆記在 `papers/notes/`。
