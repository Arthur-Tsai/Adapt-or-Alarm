# 成員 A 進度

**負責**：perturbation code（Shift、Onset、Mixed，含 Local shift 加分 scenario）、原則 C 的跨 episode 實作、LeWorldModel；有空檔時分擔 closed-loop。
**機器**：RTX 5090（32 GB）、4090、3090（需搶用）。

## 第一週 issues（11/28–12/4）
- [#1 perturbation code：Shift、Onset、Mixed（11/30 前交付）](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/1)
- [#2 LeWorldModel：環境與 residual 定義](https://github.com/Arthur-Tsai/Adapt-or-Alarm/issues/2)

## 下一步（交接時的初始狀態）
- 第一週：寫好 image perturbation（色溫與亮度、模糊、Gaussian noise），在自己的 GPU 上確認 perturbation 確實讓 success rate 下降，參數交給全組確認後記入 `docs/decisions.md`。
- 確認 LeWorldModel 官方程式碼與訓練流程。

## 紀錄
（新的寫在最上面）
