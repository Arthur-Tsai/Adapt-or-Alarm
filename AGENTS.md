# AGENTS.md：給 Codex（以及其他 AI coding agent）的說明

這個 repo 的成員各自使用不同的 AI agent（Claude Code、Codex）。**所有規則以 [`CLAUDE.md`](CLAUDE.md) 為準**，本檔只補充 Codex 需要知道、而 `CLAUDE.md` 沒寫的事。兩者衝突時以 `CLAUDE.md` 為準；不要在本檔重複或改寫 `CLAUDE.md` 的內容。

## 開始前必讀（依序）
1. [`CLAUDE.md`](CLAUDE.md)：研究內容、關鍵定義、協作規則、共用機器規則、寫作慣例。文中的「Claude」泛指任何 AI agent，**同樣適用於 Codex**。
2. [`docs/plan_revision_2026-12-10.md`](docs/plan_revision_2026-12-10.md)：12/10 修訂後的研究計畫（RQ0 診斷、Inject、截止 12/23）。`CLAUDE.md` 的研究摘要與時程若和它衝突，以修訂計畫與 `docs/decisions.md` 為準。
3. [`docs/decisions.md`](docs/decisions.md)：已定案的決定與待決定事項。
4. [`docs/autonomy.md`](docs/autonomy.md)：AI agent 的自主權規則（T1／T2／T3，12/12 生效）。
5. `progress/` 下所有成員的進度檔，以及 GitHub 上 open 的 issues 與 PR（`gh issue list`、`gh pr list`）。repo 外的討論都在 GitHub 上。

## 我是哪位成員
開始工作前先確認使用者是 A、B 還是 C（對照 `progress/README.md`）；不確定就問。使用者可以把「我是成員 X」寫在自己電腦的 `~/.codex/AGENTS.md`（個人設定，不進 repo）。

## 常用流程（對應 Claude Code 的 slash command）
Codex 沒有 `/sync`、`/handoff` 這兩個指令。使用者說「同步」或「開工」時，照 [`.claude/commands/sync.md`](.claude/commands/sync.md) 的步驟做；說「交接」或「收工」時，照 [`.claude/commands/handoff.md`](.claude/commands/handoff.md) 的步驟做。

## 事先登錄的標準（最重要）
- `docs/*_criteria.md` 是 pre-registered decision criteria。定案之後，指標、window、門檻、解讀規則一律不得修改；也不要在標準定案前對相關資料計算 residual 或 AUROC。
- 判定程式（例如 `analysis/g0_inject.py`、`replay/g2_mixed_eval.py`）不加 `--confirm_registered` 時只檢查數量，這是刻意的保護，不要繞過。
- 寫結果時要照實寫明資料來源（哪台機器、哪一份錄製）與任何偏離已定案安排的地方。

## 在 GitHub 上發言與 commit
- 代成員發言時，開頭註明，例如「（由 C 的 Codex 代為整理、C 確認後發出）」。依 `docs/autonomy.md`，T2、T3 的內容發出前要先給使用者看。
- commit message 用英文、簡短說明改了什麼與為什麼；不要附上其他 agent 的 Co-Authored-By 行。
- 在自己的分支開發，用 PR 合併進 `main`；不要 force push `main`。
- 若 SSH（port 22）被網路擋住，git 可以改用 HTTPS 搭配 `gh` 的 credential helper：
  `git -c credential.helper= -c "credential.helper=!gh auth git-credential" push https://github.com/Arthur-Tsai/Adapt-or-Alarm.git <branch>`

## 機器、資料與機密
- 錄製資料、checkpoint、log 都在各成員的機器上，**不在 repo**。要跑實驗或判定，Codex 必須在成員本機的 repo 資料夾中執行，透過使用者自己的 SSH 設定連到伺服器；雲端版 Codex 只能讀寫 repo，碰不到資料。
- 機器的位址、帳號、SSH 設定、任何 token（HF、GitHub）一律不寫進 repo、不貼進 issue 或 PR，也不要要求使用者貼給你。
- 共用 GPU 時同時段只用 1 張，開跑前用 `nvidia-smi` 挑空的卡；長時間工作在 `tmux` 裡跑。細節見 `CLAUDE.md`「共用機器規則」。

## 語言
用繁體中文回答，專有名詞保留英文（TTT、AUROC、baseline 等）。
