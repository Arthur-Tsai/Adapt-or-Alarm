# 成員 B 進度

**負責**：所有正式錄製（4 任務 × 4 scenario × 80 episode）、T³VF-style 與 ActProbe baseline、closed-loop 主實驗。
**機器**：RTX 3090（保證可用）、A6000（不保證）。

## 第一週 issues（11/28–12/4）
- [#3 3090 環境重現與第四個任務](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/3)
- [#4 正式錄製：Clean 與 Mixed（G0、G2 用）](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/4)

## 下一步（交接時的初始狀態）
- 在 3090 上重現環境與官方 success rate（4 個任務 × 20 episode，誤差 ±10 點內）；步驟參考 `wam-research/notes.md` 的「環境問題與解法」與 `wam-research/scripts/setup_workstation.sh`。
- 錄製程式：`wam-research/collect/collect_rollouts.py`。同一任務的所有 scenario 在同一台機器上錄製，並記錄 GPU 型號與驅動版本。

## 紀錄
（新的寫在最上面）
