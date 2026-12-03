---
description: 收工交接：更新自己的進度檔與決策紀錄，commit 並 push
---

請幫我收尾今天的工作：

1. 確認我是哪位成員（A、B、C）；不確定就問我。
2. 在 `progress/member-<我>.md` 的「紀錄」區最上方新增一段，包含：日期、今天做了什麼、結果或檔案在哪裡（實驗要對應 `wam-research/results.tsv` 的哪幾行）、卡住的地方、下一步。內容根據這次對話與 `git diff` 整理，不要編造沒做過的事。
3. 如果這次對話中做了改變定義、指標、scenario、時程或分工的決定，寫進 `docs/decisions.md`（已定案的附日期、理由、誰同意；只是提議的放「待決定」）。如果改了 `ABCD_Comparison_Proposal.docx`，執行 `python scripts/docx2md.py "proposal files/ABCD_Comparison_Proposal.docx" docs/proposal.md docs/figures` 重新產生 `docs/proposal.md`。
4. 檢查 `git status`：確認沒有要 commit 的大檔（checkpoint、episode 資料、log；論文 PDF 只放在 papers/）或任何 token、密碼。有疑慮就先問我。
5. 給我看要 commit 的檔案清單與 commit message，我同意後再 commit 並 push 到目前的分支。
6. 如果有相關的 GitHub issue，提醒我更新或關閉它（有 `gh` 的話可以幫我留言，但留言前要先給我看內容）。
