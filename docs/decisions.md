# 決策紀錄

格式：日期｜決定｜理由｜誰同意。改變定義、指標、scenario、時程或分工的決定都寫在這裡。
新的寫在最上面。還沒定案的放在最下方「待決定」。

## 已定案

### 2026-12-13｜D2 確認實驗的結果：重現，且優於最大值（G0-Mixed 的判定不變）
- **結果**（`wam-research/results/d2_confirm_2026-12-13.md`，`results.tsv` 的 `a_d2_confirm`）：新 seed 的 Mixed，window 內失敗 150、成功 166（前提各 ≥ 40，符合）。`late_mean` 的 same-task AUROC = **0.675 [0.618, 0.734]**（門檻 ≥ 0.65 且 CI 下界 > 0.5）；同一批 episode 上登錄的最大值分數是 0.583 [0.520, 0.647]；差值 +0.092 [+0.033, +0.147]（CI 下界 > 0）。各任務：open_microwave 0.830、stamp_seal 0.677、place_dual_shoes 0.631、move_stapler_pad 0.560。
- **依登錄的解讀規則**（`docs/d2_confirm_criteria.md` 第 6 節第一列）：G0-Mixed 維持「依登錄的分數未通過」；另外報告事後定義、並在新 seed 上確認的分數；第一部分的結論由「residual 偵測不到失敗」改為「登錄的最大值分數偵測不到；考慮時間位置的平均在後段有訊號」。
- **不變的事**：後續實驗的安排（Inject、RQ1、RQ2、診斷）不因這項結果自動改變；要不要調整由三人決定（PR 上附決策備忘錄）。
- **限制**：比登錄資料上的 0.711 低；訊號集中在 open_microwave，其餘三個任務依 pair 數加權是 0.625（無 CI，不是登錄的判定）；每個 episode 一個分數，沒有量 detection delay，不能說能提早預警；資料在另一台機器（A 的 RTX 4090）錄製，W_g 沒有重算；Clean、Shift、Onset 上的對照還沒跑。
- **執行**：標準登錄於 commit `2251d82`，判定在其後執行（repo `53d6de7`，12/13 00:26，CPU）。照登錄的標準由成員 A 的 Claude 判定（`docs/autonomy.md` 的 T1），沒有修改分數、window 或門檻。

### 2026-12-13｜D2 確認實驗的判定標準登錄（`docs/d2_confirm_criteria.md`）
- **背景**：D2 在登錄的 Mixed 上看到 window 後半的平均 residual（`late_mean`）有 0.711 [0.653, 0.766]，登錄的最大值分數是 0.580；`late_mean` 是看過資料後才定義的（`wam-research/results/eval_pitfalls_2026-12-11.md` 第 4.5 節），不能當結論。
- **標準**：用新 seed 的 Mixed（4 任務 × 80，`--seed 1`，episode seed 從 200000 起，A 的 RTX 4090）檢驗同一個分數（`eval_pitfalls.py` 的 `late_mean`，`9b35c46` 之後未改），window 用 G0-Mixed 登錄的 W_g，同任務 pair，bootstrap 2000 次。AUROC ≥ 0.65 且 CI 下界 > 0.5 為「重現」；CI 下界 > 0.5 但未達 0.65 為「高於隨機但未達門檻」；其餘「未重現」。另看 `late_mean` 減最大值的差值 CI 下界是否 > 0。
- **不改變已登錄的判定**：G0-Mixed 維持未通過；後續實驗的安排不因這項結果自動改變。
- **同意**：A 提議（12/11，本人確認）、C（12/12）、B（12/12），都在 PR #27。
- **登錄時的狀態**：資料已錄好（12/11 19:18–21:57），只看過成敗與長度（window 內失敗 150、成功 166，前提條件已滿足）；沒有開啟特徵，沒有算 residual 或 AUROC。判定在這筆紀錄 commit 之後才執行。

### 2026-12-13｜D5 LeWorldModel 檢查的判定標準登錄（`docs/d5_lewm_criteria.md`）
- **標準**：官方 checkpoint 與評估設定，Push-T 1000 個、Two-Room 400 個 episode（seed 1；pilot 的 seed 42 不納入）。分數是前 W 個 `r_mse` 的最大值，W 依「至少四分之三的成功 episode 還在執行」定為 Push-T 4、Two-Room 1；兩個環境分開判定。AUROC ≥ 0.65 且 CI 下界 > 0.5 為「偵測得到」，每個環境 window 內至少 30 個失敗與 30 個成功才判定；residual 比 novelty 高 ≥ 0.05 且差值 CI 下界 > 0 才算「超出畫面變化」。解讀規則見該檔第 6 節。
- **同意**：A 提議（12/11，本人確認）、C（12/12）、B（12/12），都在 PR #28。C 要求報告時一併放上 W = 1–10 的 AUROC（該檔第 5 節第 2 點，程式已輸出）。
- **登錄時的狀態**：還沒有錄製任何用於判定的 episode，也沒有對任何 LeWorldModel 資料算過 AUROC。錄製在這筆紀錄 commit 之後才開始。

### 2026-12-12｜Claude 自主權規則生效
- `docs/autonomy.md` 由草案改為生效。T1 直接做並事後回報；T2 在 issue 公告、24 小時無異議再做；T3（方向、定義、事先登錄的標準、代表成員表態）等真人決定。
- 同意：A（PR #17 approve）、B（#9，12/9）、C。

### 2026-12-10｜Inject scenario 的事件設計（`inject_config.yaml` 凍結）
- **事件**：(a) displace。依 `docs/plan_revision_2026-12-10.md` 4.1 節事先寫好的選擇規則：可行性檢查（每格 20 個 episode，`wam-research/results/inject_feasibility_2026-12-10.md`）中，displace 在四個任務都比同 seed 的 Clean 低 ≥ 30 個百分點（−55 到 −70），加上落點檢查後沒有穿模或彈飛；release 只有 place_dual_shoes 符合（合計 −18）。
- **displace 的做法**（`wam-research/collect/inject.py`、`inject_config.yaml`）：任務物體水平瞬移，高度與姿態不變、速度歸零；方向均勻隨機，距離先抽 5–10 cm；物體的 bounding box 在落點不能和手臂的任何 link 或其他任務物體重疊（間隔 1 cm），被擋住時沿同方向每次加 1 cm、上限 20 cm，仍不行就重抽方向。實際距離約 6–20 cm，抽到的與實際用的距離都記在 meta。place_dual_shoes 每個 episode 隨機選一隻鞋。
- **open_microwave**：沒有可移動的物體，改用 `joint_reset`（把門的關節角度設回 episode 開始時的值）。它和物體位移是不同的事件，報告時標明並分任務呈現。事件發生時門還沒打開的 episode 不受影響（可行性檢查中 7/20）。
- **時間**：事件在第 s 步的動作送進模擬器之前套用，s 與同 seed 的 Onset 開始步相同（`perturb_config.yaml` 的 `onset` 區塊，未改動）。
- **錄製**：每個任務 80 個 episode；錄之前把同任務 Clean 的 `progress.json` 複製到 Inject 的輸出資料夾，沿用同一組 seed；指令為 `collect_rollouts.py --task <task> --scenario inject`（不加 `--inject_event`）。機器照同機器規則：前三個任務在 C 的機器，move_stapler_pad 在 B 的 RTX 3090。失敗的 episode 會跑到步數上限，錄製時間比 Clean 長。
- **G0-Inject 的 window**：A、B 同意從 r_{k_e − 1} 起算 W = 3（k_e = floor(s / 16)；r_{k_e − 1} 是第一個目標畫面已看到事件的 residual），門檻照計畫書的提議值。正式的判定標準（指標、window、門檻、CI 的算法）在錄製前另行登錄，以該檔為準。
- 同意：A（PR #22 留言，本人確認）、B（PR #22 review）、C（合併本條所在的 PR）。記錄者：成員 A。

### 2026-12-09｜修訂紀錄：G0-Mixed 第一版用了 C 另錄的 move_stapler_pad，改以登錄的資料重算
- 經過：12/8 前三個任務的 Mixed 錄完時，B 的 move_stapler_pad 尚未傳到；C 在自己的機器上用同一套程式另錄了 move_stapler_pad 的 Clean 與 Mixed（各 80 個），12/8 的判定與結果檔用的是這一份，但沒有寫明來源，也沒有在判定前公告。這偏離了 12/8 已定案的「第四個任務的四個 scenario 由 B 在 RTX 3090 上錄」（A 於 PR #18 review 與 #20 指出）。
- 修正：12/9 以登錄的資料（B 的 move_stapler_pad，經 Hugging Face 傳到 C 的機器）重算，判定以這一份為準：pooled 0.602 [0.540, 0.660]，same-task still-running 0.580 [0.511, 0.647]，TCE 0.520；前提條件為 Mixed 44.1%、Clean 217/320 = 67.8%，低 23.8 點。**結論不變：未通過，轉為方向 (1)。** C 的那一份並列於結果檔，所有判定指標都落在對方的 CI 內。
- 同時以 PR #19 的固定 window 檢查次要分數：max_t1 − novelty 從 0.723 降到 0.526（CI 含 0.5），12/8 列出的 0.755 主要來自 episode 長度，不再列為值得注意的觀察；mean_t1 在固定 window 下仍為 0.631 [0.569, 0.693]（exploratory）。
- 下方 12/8 條目的數字（0.609、0.514、0.548、65.9%、21.8 點、0.755）來自 C 的那一份，保留原文；以本條與 `wam-research/results/g0_mixed_2026-12-08.md` 為準。
- 記錄者：成員 C。

### 2026-12-08｜G0-Mixed 未通過：轉為方向 (1)，報告負面結果
- 結果：Mixed 4 任務 × 80 episode（179 個失敗），pooled 主要指標 AUROC = 0.609（95% CI [0.545, 0.670]），未達 ≥ 0.65；same-task、still-running AUROC = 0.580（[0.514, 0.648]），下界 > 0.5。兩項須同時成立，**判定未通過**。前提條件滿足（Mixed 44.1%，比 Clean 65.9% 低 21.8 點）。
- 依 `g0_mixed_criteria.md` 第 6 節：ActProbe 式 TCE 為 0.548（未達 0.65），屬「未通過，TCE 也未達 0.65」→ 轉為方向 (1)：報告 residual 不是這個模型上可靠失敗 signal 的負面結果，並說明監控本身的困難。不換題。
- 值得在報告中分析的觀察（exploratory）：residual 在 Mixed 上比 Clean 有部分訊號（0.481 → 0.609），各任務差異大（stamp_seal 0.73、place_dual_shoes 0.54）；max_t1 − novelty 為 0.755，但尚未排除 episode 長度的影響。
- 細節：`wam-research/results/g0_mixed_2026-12-08.md`。判定者：成員 C。
- 負面結果報告的範圍、A–D 比較是否保留部分、時程與分工，見待決定區。

### 2026-12-08｜第四個任務為 move_stapler_pad，4 個 scenario 由 B 在 RTX 3090 上錄
- 選擇依據：各 20 個 episode（初步），place_a2b_left 16/20、move_stapler_pad 11/20，都在 50–80% 內；選失敗較多的 move_stapler_pad。挑選只看成敗。
- 依同機器規則，4 個 scenario 都由 B 在自己的 RTX 3090（driver 595.71.05）上錄，各 80 個 episode，seed 與 Clean 相同：Clean 65.0%、Shift 51.2%、Onset 63.8%、Mixed 45.0%（1 個 seed，初步）。Mixed 比 Clean 低 20 個百分點。
- 由 B 的 Clean 算出：Onset `ref_steps` = 144（成功 episode 的 end_step 中位數，IQR 135–148，已加進 `perturb_config.yaml`）；G0-Mixed same-task 指標的 `W_g` = min(11, ceil(135 / 16) − 2) = 7。
- 錄製時只看成敗、end_step 與 onset 時間點；G0-Mixed 判定前不計算任何 residual 或 AUROC。
- 同意：A、B（#3，12/7）、C（12/8，PR #15）。

### 2026-12-08｜G0-Mixed 的 W_g 以原始資料核對，數字不變
- 依 `docs/g0_mixed_criteria.md` 第 4.1 節，用 C 的 Clean 原始 `episodes.jsonl` 重算成功 episode end_step 的下四分位數。numpy 的 linear、lower、higher、nearest、midpoint 等算法與原本的簡單分位法結果一致或只差不到 1 步：open_microwave 189、place_dual_shoes 207–208、stamp_seal 127。
- 對應的 W_g 在所有算法下都與登錄值相同：open_microwave 10、place_dual_shoes 11、stamp_seal 6（move_stapler_pad 7 由 B 的 Clean 算出）。**W_g 不變。**
- 核對時尚未對任何 Mixed 資料計算 residual 或 AUROC；前三個任務的 Mixed 於 12/8 10:02 開始錄製。
- 記錄者：成員 C

### 2026-12-08｜G0 未通過後採方向 (4)：在 Mixed 上重測，並修訂判定標準
- **方向**：在有明顯失敗事件的 Mixed 上重測 G0（G0-Mixed）。通過則縮小範圍（residual 監控執行層面出錯的失敗）繼續 A–D 比較，並在報告中說明失敗由 action noise 人為產生；未通過則轉為報告負面結果。不換題。
- **判定標準修訂**（`docs/g0_mixed_criteria.md` 第 4、8 節）：通過需同時滿足 pooled 主要指標（AUROC ≥ 0.65 且 CI 下界 > 0.5）與 **same-task、still-running AUROC 的 95% CI 下界 > 0.5**。W_g：open_microwave 10、place_dual_shoes 11、stamp_seal 6、move_stapler_pad 7。程式為 A 的 `analysis/g0_same_task.py`（PR #12）。
- 理由：Mixed 下各任務失敗率差異大，pooled AUROC 可能只靠任務差異（task prior）或 episode 長度（clock confound）就通過。修訂時尚未對任何 Mixed 資料計算 residual 或 AUROC。
- **錄製機器**：同一任務的所有 scenario 在同一台機器上錄。前三個任務的 Mixed（以及 Shift / Onset）在 C 的機器上錄，沿用 C 的 Clean；第四個任務的四個 scenario 由 B 在 RTX 3090 上錄。
- 同意：A、B、C（issue #9）。

### 2026-12-04｜Shift / Onset / Mixed 的 perturbation 實作與強度
- **image perturbation**（Shift、Onset、Mixed 共用）：套用在 head camera 渲染後的 RGB，順序為 色溫與亮度 → Gaussian blur → Gaussian noise；強度 L3 = 色溫 0.15（R × 1.15、B × 0.85）、亮度 × 0.7、blur sigma 1.5 px、noise std 0.04（滿刻度的比例）。整批固定，只有 Gaussian noise 逐張重新取樣。存檔的 `img`、`feat` 是模型實際看到的畫面。
- **action noise**（只有 Mixed）：policy 輸出之後、送進模擬器之前，在 12 個手臂關節的目標角度加上每個 control step 獨立的 Gaussian noise，sigma = 0.01 rad；gripper 不加。
- **Onset**：perturbation 在第 round(u × ref) 步開始，u ~ U(0.3, 0.7)，ref 為各任務 Clean 成功 episode 的 end_step 中位數：open_microwave 205、place_dual_shoes 218、stamp_seal 130（C 的 Clean 3 × 80）；move_stapler_pad 144（B 的 Clean 1 × 80，12/7 補上）。
- **錄製**：錄 Shift / Onset / Mixed 前，先把同任務 Clean 的 `progress.json` 複製到新 scenario 的輸出資料夾，沿用 Clean 的 expert 預檢結果，seed 才會與 Clean 一致（預檢在 place_dual_shoes、open_microwave 上不是確定性的）。meta 的 `instruction` 每次執行都不同，不能用來配對。
- **G0-Mixed 的 residual**：照 `docs/g0_mixed_criteria.md`，用錄製時存的 `pred_t1`（代入 policy 的 plan）。用 `act_exec`（實際執行的動作）重算的版本放在 offline replay，標為補充分析。
- 理由：tuning（3 任務 × 20 episode，初步，只看成敗）中 Mixed L3 + 0.01 的合計 success rate 為 55%，Clean 為 73%；sigma 0.02 只剩 17%。`g0_mixed_criteria.md` 的前提條件（Mixed 比 Clean 低 ≥ 10 個百分點）仍以 C 機器上錄的 Mixed 實際檢查。已知限制：效果依任務而定，image perturbation 只明顯影響 stamp_seal。細節見 `wam-research/results/perturb_tuning_2026-12-04.md`。
- 設定檔：`wam-research/collect/perturb_config.yaml`（status: frozen）。
- 同意：成員 A、B、C（issue #1；B 於 12/7 回覆同意）。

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
- **G0-Inject 的判定標準登錄**（12/10，依 `docs/plan_revision_2026-12-10.md` 4.2 節與時程，12/12 前）：把指標、window（A、B 同意從 r_{k_e − 1} 起算 W = 3）、門檻（提議值 0.75、CI 下界 > 0.5、比 novelty 高 ≥ 0.05）與 CI 的算法寫成判定標準檔，錄製前 commit。12/12：C 同意 window 起點（PR #24），判定標準草案為 `docs/g0_inject_criteria.md`（判定程式 `wam-research/analysis/g0_inject.py`），待 A、B 同意。
- **G0-Mixed 未通過後的報告範圍與時程**（提議者：成員 C，12/8，急）：依方向 (1) 撰寫負面結果報告。待決定：(a) A–D 的比較是否全部停止，或保留部分作為「residual 訊號弱時各原則的行為」的補充；(b) 要補做哪些分析支撐負面結果（第 5 節的其他項目、max_t1 − novelty 的長度檢查、各任務差異的原因）；(c) 12/14、12/18 前的分工；(d) 前三個任務的 Shift / Onset 是否還要錄。
- **G0、G2 的判定日期**（提議者：成員 C，11/28）：meow 資料遺失後需要重建環境與重錄，G0 仍以 12/1 為目標；G2 需要 A 的 perturbation code 與 Mixed 錄製，可能延到 12/2–12/3。若延後，12/8 凍結日是否不變需全組決定。
- **Residual 的意涵（助教提問）**：foresight 預測可能主要由畫面決定而非動作（LiLa-WAM 論文中換掉動作後相似度仍約 0.85）。提議加做「代入實際動作 vs. 隨機動作」的 residual 比較，量化動作資訊的貢獻。提議者：成員 C。
- **停滯型失敗**：初步看 3 個 stamp_seal episode，失敗後機器人停住時，預測和「複製目前畫面」一樣好，residual 可能不升高。G0 會檢驗；若成立，需討論是否改用其他分數或接受此限制。
- **LeWorldModel 的 TTT 更新範圍**（原提議者：成員 C；12/4 成員 A 依程式碼補充）：提議 TTT 只更新 predictor 與 `pred_proj`（共 1,158 萬個參數），凍結 encoder、projector、action encoder。理由：訓練 loss 沒有 EMA target 也沒有 stop-gradient，更新 encoder 會同時移動預測目標、goal embedding 與 planner 的 cost；encoder 凍結時 SIGReg 的梯度為 0，TTT loss 只剩預測誤差。待定的細節：`pred_proj` 的 BatchNorm 需維持 eval mode（TTT 的 batch 只有 1–3 個 token）；predictor 的 dropout 0.1 在 TTT 時開或關；是否納入 action encoder。
- **LeWorldModel 的 residual 與評測設定**（提議者：成員 A，12/4；程式在分支 `a/lewm`，說明見 `wam-research/lewm/README.md`）：
  - residual 定義：以 5 個環境步的 action block 為一步，比較 predictor 用實際執行的動作預測的下一個 embedding 與 encoder 對實際觀測算出的 embedding（192 維）；MSE（訓練 loss 的距離）與 1 − cos 都有存，兩者相關 0.95–0.99。
  - 官方評測一個 episode 只有 50 個環境步，最多 10 個 residual 值，成功的通常只有 4–5 個；失敗的 episode 跑滿、成功的提早結束，取最大值或總和的分數會混入 episode 長度。要不要加長 episode（偏離官方設定）、episode 分數怎麼定，需要討論。
  - Clean 下失敗太少（Push-T 2/50、Two-Room 6/50，初步），沒有 perturbation 就不夠做監控分析。提議以 Push-T 為主（重現論文數字、成本低），失敗靠 perturbation 產生；Cube（論文 74%）尚未驗證，資料集 102 GB。
  - residual 要用 planner 的 1 張歷史畫面還是訓練時的 3 張，兩種都有存，待決定。
- **更新 `wam-research/program.md`** 為 ABCD 版本（人類負責）。
- **G2-Mixed 判定標準**（提議者：成員 B，12/9，`docs/g2_mixed_criteria.md`，#9）：A 已同意（12/10），待 C 同意；C 同意後移到已定案區，才計算 Mixed 的 AUROC。12/10 依 A 的建議在第 7 節加入「依串流位置分前後半」一項（只當描述、不影響判定；修訂時尚未計算任何 Mixed 的 AUROC）。
