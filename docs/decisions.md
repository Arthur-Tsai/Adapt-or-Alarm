# 決策紀錄

格式：日期｜決定｜理由｜誰同意。改變定義、指標、scenario、時程或分工的決定都寫在這裡。
新的寫在最上面。還沒定案的放在最下方「待決定」。

## 已定案

### 2026-12-03｜G0 未通過：No-TTT 的 foresight residual 偵測不到失敗
- 結果：Clean 3 任務 × 80 episode（75 個失敗），事先固定的主要指標 AUROC = 0.481（95% CI [0.400, 0.561]），未達 ≥ 0.65 且下界 > 0.5。診斷顯示不是 time window 或停滯型失敗造成；同一時間點成敗的 residual 幾乎相同。細節見 `wam-research/results/g0_2026-12-03.md`。
- 依 proposal 4.7 節的 stop-loss rule，residual 不能作為這個模型上的失敗 signal。後續方向需全組決定（見待決定）。
- 判定者：成員 C

### 2026-11-28｜成員 C 在 meow 上的環境與資料遺失，改在 RTX 3090 / 4090 上重建
- 影響：meow 上的環境、Clean 錄製（place_dual_shoes、stamp_seal 各 50 個）與分析結果遺失，需要重建與重錄；`wam-research/notes.md` 與 `results.tsv` 中的階段 0 數字保留作參考。負責範圍與實驗規模維持原 proposal。
- 同意：成員 C

### 2026-11-27｜建立共用 GitHub repo，用 CLAUDE.md、Issues 與進度檔協作
- 理由：三位成員各自使用 Claude，記憶不共享，需要單一的共同資訊來源。
- 同意：成員 C（待 A、B 確認）

### 2026-11-26｜口頭報告的「第一個」主張限定範圍
- 決定：只說「據我們所知，第一個在機器人上研究 TTT 與 failure monitoring 共用同一個 foresight residual 時如何互相影響的研究」。
- 理由：機器人 monitoring 研究都假設模型不更新、TTT 研究只看 success rate；研究兩者交互作用的 Han et al.、Schirmer et al.、CANDI 都不在機器人上。AdaWorldPolicy、FAVOR 尚未仔細查核。

### 2026-11-25 前後｜題目由單一方法改為比較 A–D 四種原則
- 決定：從「提出 Adapt-or-Alarm 單一方法（H2：patch 級殘差分解）」改為「實證比較四種原則」。
- 理由：Han et al. 的前例中 gate 類補救方法全部失敗；在不知道哪個方向有效之前，公平比較比押寶單一方法更有資訊量。原本的殘差分解想法保留為 D 的延伸方向。
- 影響：`wam-research/program.md` 仍是舊版（H2、5 種 scenario、11/24–12/14 時程），**需要由人類更新**；衝突時以 proposal 為準。

### 2026-11-25｜移除 G1（frozen monitor false alarm）stop-loss condition
- 理由：若 frozen monitor 表現好，代表原則 A 勝出，這本身就是 RQ2 的答案，不應觸發 stop-loss。保留 G0、G2，12/1 判定。

### 2026-11-25｜Benign shift 改用渲染後的 image perturbation
- 理由：LiLa-WAM 以 50 筆 clean + 500 筆 randomized 示範訓練，RoboTwin 內建 randomized 屬分佈內。perturbation 類型參考 RobustVLA（色溫與亮度、模糊、Gaussian noise）。
- 第一週要先確認 perturbation 確實降低 success rate。

### 2026-11-25｜Threshold 改用 episode 層級 split conformal
- 理由：相鄰 replan 的預測 window 重疊，逐步的可交換性不成立（Han et al. 的發現 2）。取 Clean 成功 episode 最大分數的 95% 分位數。

### 2026-11-25｜Residual 代入實際執行的動作、flow time t = 1 重算
- 理由：第 k − 2 次 replan 的預測中，後 16 步動作已被第 k − 1 次的新計畫取代；直接比對會把換計畫誤判成異常。

### 2026-11-25｜外部 baseline 以「-style」重新實作
- 決定：T³VF-style gate 與 ActProbe-TCE 都套在同一個 LiLa-WAM 上，不跑原論文模型。
- 理由：公平比較、成本低（T³VF-style 只多取樣幾組動作估計變異數）。

### 2026-11-24｜三台機器分工；H1 以 offline replay 為主、closed-loop 量 success rate
- 理由：meow 上渲染的配額倍數約 4.3，純 CUDA 約 1.2；錄製與 closed-loop 放成員 B 的 3090，offline replay 放 meow。
- 同一個任務的所有 scenario 在同一台機器上錄製，並記錄 GPU 型號與驅動版本。

### 2026-11-22｜縮小錄製規模（配額倍數造成的預算缺口）
- 詳見 `wam-research/notes.md` 的階段 0 紀錄。

## 待決定
- **Perturbation 的實作與強度**（提議者：成員 A，12/3 提出、12/4 補上強度；程式在分支 `a/perturbation`；**錄任何正式的 Shift / Onset / Mixed 資料前需全組確認**）：
  - image perturbation：三種成分同時套用在 head camera 渲染後的 RGB，順序為 色溫與亮度 → Gaussian blur → Gaussian noise。整批錄製用同一組固定強度，只有 Gaussian noise 逐張重新取樣。存檔的 `img`、`feat` 與 residual 都是模型實際看到的（perturbation 後的）畫面。
  - action noise（只有 Mixed）：policy 輸出動作之後、送進模擬器之前，在 12 個手臂關節的目標角度加上 Gaussian noise（單位 rad，每個 control step 獨立取樣）；gripper 不加。policy 自己的 plan 不變。
  - **提議的強度**：image = L3（色溫 0.15、亮度 0.7、blur 1.5 px、noise 0.04）；action noise sigma = 0.01 rad。
  - 依據（初步，3 任務 × 20 episode，A 的 RTX 4090，只看成敗）：合計 success rate Clean 73%、Shift L3 62%、Mixed L3 + 0.01 55%、Mixed L3 + 0.02 17%。Mixed L3 + 0.01 比 Clean 低 18 個百分點（`g0_mixed_criteria.md` 前提條件 2 要求 ≥ 10），成功與失敗數量接近。細節見 `wam-research/results/perturb_tuning_2026-12-04.md`。
  - 需要全組知道的限制：(a) 效果依任務而定，image perturbation 只明顯影響 stamp_seal，open_microwave 在 L3 下完全不變；Shift 作為「benign shift」在各任務的強度並不一致。(b) sigma 在 0.01 與 0.02 之間有陡降，0.015 沒測。(c) A 的機器上 open_microwave 的 Clean 是 19/20，高於 C 的 66.3%，原因未查明，C 的機器上 Mixed 可能更低。
- **錄製時 seed 要與 Clean 一致**（提議者：成員 A，12/4）：expert 預檢在 place_dual_shoes、open_microwave 上不是確定性的，重新預檢會選到不同的 seed（tuning 時 20 個只有 11–16 個與 Clean 相同）。提議錄 Shift / Onset / Mixed 前，先把同任務 Clean 的 `progress.json` 複製到新 scenario 的輸出資料夾，沿用 Clean 的預檢結果。另外 meta 裡的 `instruction` 每次執行都不同（RoboTwin 用沒有設 seed 的 Python `random`；LiLa-WAM 不讀指令，不影響模型），不能用來配對。
- **Mixed 的 residual 要代入哪一份動作**（提議者：成員 A，12/3）：加了 action noise 之後，「實際執行的動作」與 policy 的 plan 不同。錄製檔現在多存 `act_exec`（每個 chunk 實際送進模擬器的 16 個動作）。offline replay 重算 t = 1 的預測時要代入 plan 還是 `act_exec`，需要 C 決定並在看 Mixed 資料前寫定；`g0_mixed_criteria.md` 的主要指標用的是錄製時存的 `pred_t1`，代入的是 plan。
- **Onset 的時間基準**（提議者：成員 A，12/3）：「episode 的 30%–70%」需要一個參考長度。step limit 遠長於成功 episode 的實際長度，用它會讓許多成功 episode 在 perturbation 出現前就結束。提議用各任務 Clean 成功 episode 的 end_step 中位數（需要 C 從 Clean 的 `episodes.jsonl` 提供），填進 `perturb_config.yaml` 的 `onset.ref_steps`。
- **Mixed 的錄製機器**（提議者：成員 C，12/3）：Clean（3 任務 × 80）已在 C 的機器上錄好。依「同一任務的所有 scenario 在同一台機器上錄製」的規則，G0-Mixed 與 G2 用的 Mixed 應在 C 的機器上錄（使用 A 的 perturbation code）；若改由 B 在 3090 錄，則 B 需在同一台機器重錄 Clean，G0-Mixed 的 success rate 比較也要改用 B 的 Clean。
- **G0 未通過後的方向**（12/3，急）：(1) 依 stop-loss rule 轉為報告負面結果並分析原因；(2) exploratory 檢查其他 residual 彙整方式（例如 task region H 的平均、patch 最大值），必須標為 exploratory 結果；(3) 改用其他監控 signal 研究 TTT 對監控的影響；但 exploratory 檢查顯示 ActProbe-TCE 同樣是隨機水準，residual − novelty 的 0.61 也可能是 episode 長度造成的假象；(4) 在有明顯失敗事件的資料上重測（例如 Mixed 的 action noise 造成掉落或沒夾到），因為 Clean 的失敗多是「差一點就成功」（見 `wam-research/results/g0_2026-12-03.md`）。若採 (4)，decision criteria 已 pre-registered 於 `docs/g0_mixed_criteria.md`（12/3，成員 C 起草），看到 Mixed 資料前需 A、B 確認。A 的 perturbation code 與 B 的錄製是否繼續，取決於這個決定。
- **G0、G2 的判定日期**（提議者：成員 C，11/28）：meow 資料遺失後需要重建環境與重錄，G0 仍以 12/1 為目標；G2 需要 A 的 perturbation code 與 Mixed 錄製，可能延到 12/2–12/3。若延後，12/8 凍結日是否不變需全組決定。
- **Residual 的意涵（助教提問）**：foresight 預測可能主要由畫面決定而非動作（LiLa-WAM 論文中換掉動作後相似度仍約 0.85）。提議加做「代入實際動作 vs. 隨機動作」的 residual 比較，量化動作資訊的貢獻。提議者：成員 C。
- **停滯型失敗**：初步看 3 個 stamp_seal episode，失敗後機器人停住時，預測和「複製目前畫面」一樣好，residual 可能不升高。G0 會檢驗；若成立，需討論是否改用其他分數或接受此限制。
- **第四個任務**：place_a2b_left 或 move_stapler_pad，先錄 20 個 episode 確認 Clean success rate 在 50–80%。
- **LeWorldModel 的 TTT 更新範圍**（原提議者：成員 C；12/4 成員 A 依程式碼補充）：提議 TTT 只更新 predictor 與 `pred_proj`（共 1,158 萬個參數），凍結 encoder、projector、action encoder。理由：訓練 loss 沒有 EMA target 也沒有 stop-gradient，更新 encoder 會同時移動預測目標、goal embedding 與 planner 的 cost；encoder 凍結時 SIGReg 的梯度為 0，TTT loss 只剩預測誤差。待定的細節：`pred_proj` 的 BatchNorm 需維持 eval mode（TTT 的 batch 只有 1–3 個 token）；predictor 的 dropout 0.1 在 TTT 時開或關；是否納入 action encoder。
- **LeWorldModel 的 residual 與評測設定**（提議者：成員 A，12/4；程式在分支 `a/lewm`，說明見 `wam-research/lewm/README.md`）：
  - residual 定義：以 5 個環境步的 action block 為一步，比較 predictor 用實際執行的動作預測的下一個 embedding 與 encoder 對實際觀測算出的 embedding（192 維）；MSE（訓練 loss 的距離）與 1 − cos 都有存，兩者相關 0.95–0.99。
  - 官方評測一個 episode 只有 50 個環境步，最多 10 個 residual 值，成功的通常只有 4–5 個；失敗的 episode 跑滿、成功的提早結束，取最大值或總和的分數會混入 episode 長度。要不要加長 episode（偏離官方設定）、episode 分數怎麼定，需要討論。
  - Clean 下失敗太少（Push-T 2/50、Two-Room 6/50，初步），沒有 perturbation 就不夠做監控分析。提議以 Push-T 為主（重現論文數字、成本低），失敗靠 perturbation 產生；Cube（論文 74%）尚未驗證，資料集 102 GB。
  - residual 要用 planner 的 1 張歷史畫面還是訓練時的 3 張，兩種都有存，待決定。
- **更新 `wam-research/program.md`** 為 ABCD 版本（人類負責）。
