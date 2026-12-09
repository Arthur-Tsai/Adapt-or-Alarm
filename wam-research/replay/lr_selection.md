# Naive-TTT 的 lr 選擇規則（事先登錄）

- 登錄者：成員 B（issue #7）。**登錄時間以這個檔案第一次 commit 的時間為準**；在這之前沒有用任何 lr 跑過 Mixed、Shift、Onset 的 replay，也沒有看過任何 TTT 後的 AUROC。
- 適用範圍：No-TTT 對 Naive-TTT 的 offline replay（#9 (a)）。選出的 lr 用於所有任務與所有 scenario。
- 本規則在 commit 之後不再修改；若發現問題，另起新檔並寫明原因，舊檔保留。

## 目的
選一個讓 TTT「確實在學」的 lr。TTT 若沒有改變模型，就無從回答它會不會把 residual 的訊號洗掉（monitor blinding）。

## 1. 固定、不調的設定
- 更新範圍：adapter 的 64 個 query（`--trainable query`，49,152 個參數），依 proposal 3.1 節；DINOv3、DiT 與 adapter 其餘參數凍結。
- Optimizer：Adam（`--optimizer adam`），每次 replan 更新 1 步（`--n_steps 1`），不做 grad clip。
- Loss：第 k 段 300 個 patch 的 residual 平均；residual 以實際執行的動作、flow time t = 1 重算，第 k+2 次 replan 時才可用。
- Adapter 在整條串流中持續保留，只在串流開始時回到原始權重（proposal 4.1 節）。

## 2. 選擇用的資料
- 只用 move_stapler_pad 的 **Clean validation split**：`episode_index` 0–39（seed 100000–100041；錄製時跳過 seed 100011、100024），照錄製順序（order seed 0）。`run_replay.py --max_episodes 40` 取 seed 排序的前 40 個檔案，正好是這 40 個 episode。
- 不使用 Mixed、Shift、Onset，也不使用 Clean 的 `episode_index` 40–79。
- 只用一個任務，是因為其他三個任務的 episode 檔在 C 的機器上；這是限制，報告時註明。

## 3. 候選
- Naive-TTT，lr ∈ {1e-3, 3e-3, 1e-2, 3e-2, 1e-1}；另跑一條 No-TTT 作為基準。
- 範圍依據：單一 chunk 的探測（`results.tsv` 的 `b_ttt_probe`）中，query 在 lr 1e-4 時 residual 幾乎不變，到 1e-2 才明顯下降。

## 4. 指標：adaptation gain
- 每個 episode 的 gain = No-TTT 的 residual 平均 − Naive-TTT 的 residual 平均（對該 episode 所有 k 取平均）。
- Naive-TTT 的 residual 是在**用該段更新之前**算的（`stream.py` 先算 residual 再更新），所以量的是模型對還沒學過的片段預測得好不好。
- 一個 lr 的 gain = 40 個 episode 的平均。

## 5. 發散的判定（任一成立即排除）
1. 任何一步的 loss 為 NaN 或 inf；
2. 最後 10 個 episode（`episode_index` 30–39）的平均 gain ≤ 0。

## 6. 選擇
1. 在未發散的候選中，找出 gain 最大的 lr，記為 g_max。
2. gain ≥ 0.9 × g_max 的候選中，**選 lr 最小的**。
3. **只看 residual，不看任何 AUROC 或成敗**：部署 TTT 時本來就是這樣調 lr；以 AUROC 選等於在挑會不會出現 blinding。

## 7. 例外
- 若全部發散，或 g_max < 0.005：結論是「只更新 query 的 Naive-TTT 在 Clean 上沒有作用」。**不自行改為更新整個 adapter**（那是修改 proposal 的定義），而是把結果帶回 #7 / #9 由全組決定。

## 8. 執行與紀錄
在 `wam-research/` 下、選一張空的 GPU 執行（輸出放在獨立的 `replay_lrsel/`，不與正式 replay 混用）：

```
OUT=$WAM_DATA/replay_lrsel   # 未設 WAM_DATA 時用 run_replay.py 的預設資料根目錄
python replay/run_replay.py --task move_stapler_pad --scenario clean --rule no_ttt \
    --max_episodes 40 --out_root $OUT
for lr in 1e-3 3e-3 1e-2 3e-2 1e-1; do
  python replay/run_replay.py --task move_stapler_pad --scenario clean --rule naive_ttt \
      --trainable query --optimizer adam --lr $lr --n_steps 1 --max_episodes 40 --out_root $OUT
done
```

- 每條在 `results.tsv` 記一行（含發散的）；選出的 lr、各候選的 gain 與最後 10 個 episode 的 gain 回報在 #7，之後與其他設定一起登錄進 `docs/decisions.md`。
