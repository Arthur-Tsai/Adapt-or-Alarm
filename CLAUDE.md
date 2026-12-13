# Adapt or Alarm?：給 Claude 的專案說明

多模態人工智慧期末專題（Group 9，三人）。三位成員各自用 Claude Code 在這個 repo 上工作。
**這個 repo 是全組唯一的共同資訊來源**：各自的 Claude 不共享記憶，所有決定、進度與結果都要寫進 repo 才算數。

## 一句話說明研究
World action model（WAM）會預測動作執行後的未來觀測；預測與實際觀測的差距（**foresight residual**）
同時被 failure monitoring 當作 alarm signal、被 test-time training（TTT）當作 loss。若 TTT 連失敗也學進去，
alarm 就會失靈（**monitor blinding**）。本研究在機器人 WAM 上**實證比較**四種「決定哪些拿來學、哪些拿來 alarm」的原則，
而不是提出單一新方法。

- **RQ1**：naive TTT 會不會造成 monitor blinding？分開量測 SNR gain 與 failure absorption 兩個相反效應。
- **RQ2**：哪一種原則能在什麼 scenario 下維持監控？
- **RQ3**：維持監控要付出多少 success rate 的代價？

| 原則 | 依據的資訊 | 規則 |
|---|---|---|
| A 角色分離 | 模型結構 | policy 照常 TTT；另留一份 frozen copy 專門監控（A1 固定 threshold，A2 用 ACI 依 episode 成敗調整） |
| B 依時間分 | 時間 | EMA baseline 吸收慢變化並拿來學；突然跳升才 alarm；延遲 D 次 replan 才提交更新 |
| C 依結果分 | 任務結果 | episode 結束後，只學成功 episode 中的 false alarm 片段（改編自 CANDI） |
| D 依空間分 | 空間 | attention 高的 task region H 只用來 alarm，其餘區域 L 才拿來學（LeWorldModel 不適用） |

Reference point：No-TTT（只監控）、Naive-TTT（不加區分地兩者都做）。外部 baseline：T³VF-style gate、ActProbe-TCE（都是在 LiLa-WAM 上依論文描述重新實作）。

## 關鍵定義（改動前必須先在 docs/decisions.md 記錄並取得全組同意）
- **平台**：主平台 LiLa-WAM 官方 RoboTwin 2.0 checkpoint（0.5B，凍結 DINOv3 + DiT）；第二平台 LeWorldModel（15M，JEPA，全域向量，CEM 規劃）。
- **Residual**：rₖᵖ = 1 − cos(ŷₖᵖ, V(oₖ)ᵖ)，V = 凍結 DINOv3 倒數第 4 層，P = 300 patch（20 × 15），預測 32 步後。
  每 16 步 replan 一次；代入**實際執行過的動作**、以 flow time t = 1 重算預測，避免「換計畫」被誤判為異常。
  alarm score 取 300 patch 平均（D 改用 H 區平均）。TTT **只更新 adapter**（64 queries），DINOv3 與 DiT 凍結。
- **Threshold**：episode 層級 split conformal 校準（重疊的預測 window 使逐步保證失效）。
- **scenario**：Clean / Shift / Onset / Mixed，4 任務 × 4 scenario × 80 episode = 1,280 episode。Benign shift 用渲染後的 image perturbation，
  不用 RoboTwin 內建 randomized（屬訓練分佈內）。
- **任務**：place_dual_shoes、stamp_seal、open_microwave，第四個從 place_a2b_left、move_stapler_pad 中選。
- **Stop-loss gates**：G0 = No-TTT 在 Clean 的 failure detection AUROC ≥ 0.65；
  G2 = Mixed 中 Naive-TTT 的 AUROC 比 No-TTT 低 ≥ 0.05 且 95% CI 不含 0。
  **G0（Clean）已於 12/3 判定未通過**（AUROC 0.481）；在 Mixed 上重測的 decision criteria 見 `docs/g0_mixed_criteria.md`（12/8 定案：pooled 與 same-task still-running 兩項都要通過）。
  **G0-Mixed 已於 12/8 判定未通過**（pooled 0.602，same-task 0.580 [0.511, 0.647]，TCE 0.520；12/9 以登錄的資料重算，結論不變）→ 轉為方向 (1)：報告負面結果，見 `wam-research/results/g0_mixed_2026-12-08.md`。

## 時程（截止 2026/12/23）
**12/10 起改依 `docs/plan_revision_2026-12-10.md`（A、B、C 同意，PR #22）**：加入受控的失敗注入（Inject scenario）與 RQ0 診斷，刪除 closed-loop 與 RQ3、T³VF-style、前三個任務的 Shift / Onset。
12/12 登錄 G0-Inject 標準 → 12/13–14 錄 Inject → 12/15 判定 G0-Inject → 12/16–18 RQ1、RQ2（G0-Inject 通過才做）→ **12/19 所有實驗凍結** → 12/20–22 報告與簡報 → **12/23 繳交**。
延誤時依序刪減：原則 C → RQ2 的原則 D → D5 LeWorldModel → 第二個 order seed。**RQ0 的診斷（D1–D4）與 G0-Inject 判定不刪減。**
（原時程：12/1 判定 G0、G2 → 12/8 凍結 → 12/14 實驗截止 → 12/18 報告；原本「四種原則的比較不刪減」已由上述修訂取代。）

## 目前進度（2026-12-13）
- **G0（Clean）與 G0-Mixed 都未通過**：Clean 0.481；Mixed（4 任務 × 80）pooled 0.602、same-task 0.580，TCE 0.520。依事先寫定的規則轉為方向 (1)，並依修訂計畫加入 Inject。
- **已定案的標準**：G2-Mixed（`docs/g2_mixed_criteria.md`）、D2 確認實驗（`docs/d2_confirm_criteria.md`）、D5 LeWorldModel（`docs/d5_lewm_criteria.md`）、G0-Inject（`docs/g0_inject_criteria.md`，PR #29；A 的兩點修改建議在 PR #31 待決定）。Inject 的事件設計已凍結（`inject_config.yaml`）。
- **進行中**：Inject 錄製（前三個任務在 C 的機器、move_stapler_pad 在 B 的 3090）；B 的 G2-Mixed 與 G2-Inject 草稿（PR #32）；A 的 D2 確認實驗結果（PR #33）與 D5。
- 最新狀態以 `docs/decisions.md`、`progress/` 與 GitHub 上 open 的 issues / PR 為準；本節只是摘要。

## 分工
| 成員 | 機器 | 負責 |
|---|---|---|
| A | RTX 5090 / 4090 / 3090（需搶用） | perturbation code（含 Onset）、原則 C 的跨 episode 實作、LeWorldModel；有空檔時分擔 closed-loop |
| B | RTX 3090（保證）、A6000（不保證） | 所有正式錄製、T³VF-style 與 ActProbe baseline、closed-loop 主實驗 |
| C | RTX 3090 / 4090 | offline replay 流程、episode 層級校準、原則 A1、A2、B、D、統計分析 |

成員姓名與代號的對應寫在 `progress/README.md`。開始工作前先確認「我是哪一位成員」；不確定就問使用者。

## Claude 的自主權（12/12 生效）
規則全文見 `docs/autonomy.md`。重點：依已定案的設定與標準執行的例行工作（T1）直接做並事後回報；會影響別人但不改變研究定義的事（T2）先在 issue 公告，24 小時無異議再做；方向、定義、事先登錄的標準、代表成員表態（T3）一律加上 `needs-human` 標籤等真人決定。拿不準時當成 T3。

## 協作規則
1. **開工先同步**：執行 `/sync`（git pull、讀最新決策與所有人的進度、列出 open issues）。
2. **任務用 GitHub Issues 管理**：一個任務一個 issue，指派給負責人；完成時在 issue 留言結果並關閉。沒有 `gh` 時請使用者到 GitHub 網頁看。
3. **進度寫在自己的檔案**：只改 `progress/member-<自己>.md`，不改別人的進度檔，避免衝突。
4. **決策寫進 `docs/decisions.md`**：任何改變定義、指標、scenario、時程或分工的決定，都要附日期、理由與誰同意。只有一個人提議、還沒定案的，寫在「待決定」區。
5. **收工前交接**：執行 `/handoff`（更新自己的進度檔、commit、push）。
6. **分支**：在自己的分支開發（例如 `a/perturbation`、`c/replay`），用 PR 合併進 `main`；不要直接 force push `main`。
7. **不要 commit**：checkpoint、錄製的 episode 資料、log、任何 token 或密碼、伺服器帳號與 IP（HF token、SSH key）。大檔放各機器的本機空間。
8. **結果要可追溯**：每個實驗寫一行到 `wam-research/results.tsv`（失敗、逾時也要記），附 seed 數、episode 數、機器與 GPU 型號。只跑 1 個 seed 的結果標「初步」。

## 共用機器規則
- 機器的位址、帳號與 SSH 設定不寫進 repo，各人自己保存。
- 共用 GPU 時**同時段只用 1 張**：開跑前用 `nvidia-smi` 挑空的卡並設 `CUDA_VISIBLE_DEVICES`；程式結束要釋放 GPU。
- 不准 sudo、不准 kill 別人的 process、不准動別人的檔案。
- 長時間工作在 `tmux` 裡跑；錄製與分析要逐 episode 存檔、可續跑。
- cuRobo 要依顯卡架構編譯：3090 = sm_86、4090 = sm_89、5090 = sm_120。
- `wam-research/CLAUDE.md` 與 `wam-research/scripts/run_gpu.sh` 是先前在系上 meow 工作站時寫的（配額、`/tmp2`、`systemd-run`），現在不適用；其中「逐 episode 續跑、每個實驗記入 results.tsv」的規則仍然有效。

## 檔案地圖
| 路徑 | 內容 |
|---|---|
| `docs/proposal.md` | proposal 全文（由 `ABCD_Comparison_Proposal.docx` 轉換；**以 docx 為正式版本**） |
| `docs/decisions.md` | 決策紀錄與待決定事項 |
| `docs/glossary.md` | 名詞與符號 |
| `AGENTS.md` | 給 Codex 等其他 AI agent 的補充說明（規則仍以本檔為準） |
| `docs/plan_revision_2026-12-10.md` | 12/10 修訂後的研究計畫（Inject、RQ0 診斷、截止 12/23） |
| `docs/g0_mixed_criteria.md` | 在 Mixed 上重測 G0 的 pre-registered decision criteria（看到 Mixed 資料後不得修改） |
| `docs/*_criteria.md`（其他） | G0-Inject、G2-Mixed、D2 確認、D5 的 pre-registered decision criteria |
| `progress/` | 每位成員的進度筆記 |
| `papers/` | 論文 PDF；`papers/notes/` 是各篇的中文筆記（索引在 `papers/notes/00_README.md`） |
| `wam-research/` | 實驗程式（工作站用）。注意：`program.md` 是 ABCD 改版**之前**寫的，與 proposal 衝突時以 `docs/proposal.md` 與 `docs/decisions.md` 為準 |
| `proposal files/ABCD_Comparison_Proposal.docx`、`proposal files/Group9_Adapt-or-Alarm_Proposal.pptx` | 目前的正式 proposal 與簡報（A–D 示意圖在 `docs/figures/principle_*.png`） |
| `scripts/docx2md.py` | 修改 proposal docx 後重新產生 `docs/proposal.md`：`python scripts/docx2md.py "proposal files/ABCD_Comparison_Proposal.docx" docs/proposal.md docs/figures` |

## 寫作與回答慣例
- 用繁體中文回答，專有名詞保留英文（TTT、false alarm、baseline、AUROC 等）。
- 「foresight residual」與「monitor blinding」是本研究的命名；現象本身歸功於 Han et al.（arXiv:2610.07038）。
- 「第一個」的主張只能說：「據我們所知，第一個在機器人上研究 TTT 與 failure monitoring 共用同一個 foresight residual 時如何互相影響的研究」。
- 修改 pptx / docx 時，直接改成員存過的檔案（保留他們的手動調整），不要從舊的產生腳本重建。
