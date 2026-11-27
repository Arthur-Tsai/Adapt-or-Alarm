你正在執行一輪自動研究迭代。先讀 CLAUDE.md（工作站規則，必須遵守），然後依序：

1. **讀取狀態**：program.md、results.tsv、notes.md，以及 `git log --oneline -15`。
2. **檢查資源**：執行 `ws-status` 與 `nvidia-smi`。若 GPU 剩餘配額 < 3 小時，或所有 GPU 都幾乎滿了，在 notes.md 記錄原因後直接結束這一輪（不要等待）。
3. **選一個假設**：根據目前結果，挑出「最能推進 program.md 目標」的一個下一步。在 notes.md 的「本輪計畫」寫下：假設、預期結果、怎麼判斷成功、預估 GPU 時間。預估超過 program.md 單輪上限就換一個更小的實驗。
4. **實作**：做最小必要的程式改動。先用極小設定（例如 1 個 episode / 10 個 step）在 CPU 或短時間 GPU 上確認能跑，再跑正式實驗。
5. **執行**：一律透過 `bash scripts/run_gpu.sh <實驗名> <小時數> -- <指令>`。
6. **記錄**：在 results.tsv 加一行；在 notes.md 更新「學到什麼」與「下一步建議」（最多 5 點）。
7. **提交**：`git add -A && git commit -m "iter: <一句話描述>"`（runs/ 與大檔案已在 .gitignore）。
8. **結束條件**：若 program.md 的「完成條件」已達成，或連續 3 輪沒有進展需要人類決定，建立 `STOP` 檔並在其中寫明原因。

然後結束，不要開始第二個實驗。
