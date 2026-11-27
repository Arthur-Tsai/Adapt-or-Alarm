# WAM 期末專題題目構思

> ⚠️ **已過時（2026-11-22）**：文獻查證發現 A–C、E 都已經有人做過，請改看 [research_assessment.md](research_assessment.md)。

依據 `paper_notes/` 的 11 篇筆記整理。可行性以 meow 工作站的條件估算：**單張 GPU、每天 24 GPU-hr、RAM 30G、約 3 週**。

> **LiLa-WAM repo 查證結果（2026-11-22，github.com/teee000/LiLa-WAM）**
> - **只釋出 RoboTwin 2.0（50 任務）checkpoint**：ModelScope `yangfan97/LiLa-WAM_RoboTwin2_0`，另有 Google Drive 鏡像。
> - **沒有 LIBERO checkpoint，也沒有 LIBERO 訓練／評測設定**。作者在 issue #9（11/17）回覆「之後才會放上 ModelScope」，沒有給日期。LIBERO 的 HDF5 資料已在 ModelScope `yangfan97/LiLa-WAM_Libero`。
> - 有訓練程式（`train.py` + `configs/robotwin_all.yaml`，兩階段）和 RoboTwin 評測程式（`eval.sh`、`eval_vla_bridge.py`）。
> - 環境：Python 3.10、torch 2.7.1 + CUDA 12.8 wheel、`transformers==5.0.0rc0`；DINOv3 ViT-L/16 要先下載到本機路徑。
> - **Foresight decoder（`FutureFeatureDecoder`）在推論時預設關閉**（`model_runner.py` 設 `use_future_feat=False`，`forward` 只回傳 `final_pred`、`cond_tokens`）。但這個類別還在程式碼裡，打開 `use_future_feat` 再手動呼叫 `model.future_feat_decoder(cond_tokens)` 應該就拿得到預測的未來特徵。**要確認釋出的 checkpoint 裡有沒有 decoder 權重。**
> - 最後一次 commit 是 9/20，沒看到 LICENSE 檔。
>
> **結論：改用 RoboTwin 2.0 當主要環境。** 這樣不用自己訓練，直接拿官方 checkpoint 做推論和評測就好。如果改用 LIBERO，就要自己訓練（每個 suite 推估 15–30 GPU-hr，只是推估），而且官方設定還沒釋出，風險很高。
>
> 還要在工作站上確認的事：
> 1. meow 的 GPU 型號、VRAM，以及驅動版本是否支援 CUDA 12.8（`nvidia-smi`）。
> 2. RoboTwin 2.0（SAPIEN 模擬器）能不能在沒有螢幕的工作站上渲染。**這是最可能卡關的地方，第一週就要先打通。**
> 3. checkpoint + DINOv3 + RoboTwin 資產的總大小，確認 `/tmp2` 放得下。

---

## 總覽

| # | 題目 | 類型 | 新穎度 | GPU 成本 | 風險 | 適合自動迭代 |
|---|---|---|---|---|---|---|
| **A** | **Foresight 誤差作為免訓練的失敗預警** | 分析 + 偵測器 | 高 | 低～中 | 中 | ★★★ |
| B | WAM 在多模態擾動下的穩健性評測 | 評測 | 中 | 中 | 低 | ★★★ |
| C | Counterfactual Consistency：動作真的依據想像的未來嗎？ | 分析 | 中高 | 低 | 中 | ★★ |
| D | 把 RobustVLA 的最壞動作雜訊訓練移植到 LiLa-WAM | 訓練方法 | 中 | 高 | 中高 | ★★ |
| E | 推論時保留或丟棄 foresight：在 OOD 下誰比較好 | 分析 | 中 | 低～中 | 中 | ★★ |

**推薦：以 A 為主軸，用 B 的擾動來製造失敗資料。** A 和 B 合在一起是一個完整的故事，C 可以當作加分的分析章節。

---

## A. Foresight 誤差作為免訓練的失敗預警 ⭐ 推薦

**動機**：WAM 綜述的挑戰 #7 指出，WAM 如果「自信地想像錯誤的未來」，後果比反應式 VLA 更嚴重，並建議把想像未來的不確定性當作安全監控的輸入。LiLa-WAM 的 foresight decoder 在推論時被丟掉，**但它其實免費提供了一個訊號：預測的未來特徵 vs. Δ 步後實際觀測到的 DINOv3 特徵之間的差距**。

**假設**：在失敗的 episode 中，foresight 誤差 `1 − cos(D(ẑ_{t}), V(o_{t+Δ}))` 會比成功的 episode 更早、更明顯地升高；而且它比 ActProbe（只看動作）更早觸發，比 FIPER 的 RND（只看觀測 OOD）更不容易對「良性 OOD」誤報。

**方法**
1. 推論時保留 decoder，每個 chunk 記錄預測的未來特徵；Δ 步後與實際特徵比較，得到誤差時間序列。
2. 「事前」版本（不需要等 Δ 步）：同一個觀測做 K 次 flow-matching 取樣，比較預測未來之間的分散程度（類似 FIPER 的動作熵，但是在未來特徵空間計算）。
3. 用 split conformal 從成功 episode 校準閾值（照 FIPER / ActProbe 的做法）。
4. Baseline：ActProbe 的 TCE/ACM（黑箱、可直接外掛）、FIPER 的 RND-OE + 動作熵。

**失敗資料從哪來（改用 RoboTwin 2.0）**：LiLa-WAM 在 RoboTwin 平均成功率 90%，但各任務差異很大，挑成功率 50–80% 的任務就會有足夠的自然失敗。RoboTwin 本身有 **Clean / Randomized** 兩種設定（雜物、光照、材質、桌高隨機化），**Randomized 可以直接當作「良性 OOD」**，用來測誤報率。動作雜訊、相機位移等 RobustVLA 式擾動則用來製造更多失敗。

**指標**：F1 vs. T-det 曲線（ActProbe）、TWA（FIPER）、良性 OOD 下的誤報率。

**成本**：用官方 RoboTwin checkpoint，只需要 rollout。以 85 ms/chunk 估算，5 個任務 × 100 個 episode 推估約 1–3 GPU-hr（實際要看模擬器速度）。偵測器本身在 CPU 上就能跑。

**第一個最小實驗**：先跑官方 `eval.sh`，從 3–5 個任務中找出成功率中等的任務。打開 `use_future_feat`，確認 checkpoint 有 decoder 權重，再每個 chunk 存下 `cond_tokens` 的 decoder 輸出、Δ 步後的實際 DINOv3 特徵和動作 chunk。每個任務跑 50 個 episode，畫出成功和失敗 episode 的誤差曲線。**如果 checkpoint 沒有 decoder 權重**，就改用「事前」版本（多次取樣的分散程度），或者只凍結主幹、在 RoboTwin 資料上補訓 decoder（只訓練 4 層 decoder，成本低）。

**為什麼適合自動迭代**：rollout 只要跑一次存成檔案，之後的偵測器變體（誤差定義、視窗大小、取哪一層特徵、conformal 參數）全部可以在 CPU 上離線快速迭代，每輪幾分鐘，很適合讓 Claude 一晚上試幾十種組合。

---

## B. WAM 在多模態擾動下的穩健性評測

**動機**：RobustVLA 發現 VLA「動作最脆弱」，但三篇 WAM/WM 論文都沒有做系統性的擾動評測（筆記 04 已指出這個空缺）。

**假設**：有 foresight 的 WAM 對**觀測端**擾動（光照、相機位移）比較穩健，因為潛空間預測會正則化表徵；對**動作端**擾動則不一定比較好。

**方法**：把 RobustVLA 17 種擾動中可以在 LIBERO 重現的子集（建議先挑 6–8 種，四個模態都要有）套到 LiLa-WAM（有 foresight）與「無 foresight」的消融版本上。如果有現成結果，也拿 π0 / OpenVLA 的數字來對照。

**成本**：每種擾動 × 每個模型 1–3 GPU-hr。如果要自己訓練無 foresight 的消融版本，還要多一次訓練。

**風險**：偏向「評測型」的研究，新穎度較低，但很穩，**適合作為 A 的資料來源與保底成果**。

---

## C. Counterfactual Consistency：動作真的依據想像的未來嗎？

**動機**：WAM 綜述挑戰 #6 提出 Counterfactual Consistency 但沒有實作；LiLa-WAM 4.5 節只做了反方向（擾動動作、看未來特徵）。

**方法**：反過來做，**擾動推理 token / 預測的未來**，觀察動作改變多少。例如在 episode 中途把 VTT 換成另一個任務的 VTT，看動作是否轉向新任務的物體；或在 ẑ 上沿著「任務 A → 任務 B」的方向做插值，看動作是否連續變化。

**成本**：只需要推論，很便宜。
**風險**：結果可能不明確（例如動作幾乎不受影響）。不過這本身就是一個有意義的發現，呼應綜述「世界建模主要是訓練時正則化」的觀點。

---

## D. 把 RobustVLA 的最壞動作雜訊訓練移植到 LiLa-WAM

**方法**：在 LiLa-WAM 的 flow-matching 訓練中加入 RobustVLA 的輸出端對抗雜訊（最大化 flow 不匹配）與輸入一致性損失。
**成本**：每個設定都要完整訓練一次，3 週內最多大約 3–5 次訓練。**很容易做不完**，只建議在已有 checkpoint、只需要微調時才考慮。

---

## E. 推論時保留或丟棄 foresight：在 OOD 下誰比較好

**方法**：LiLa-WAM 推論時丟棄 decoder；可以改成把 decoder 預測的未來特徵**回饋**給 action expert（類似 LaWAM 的子目標條件），比較 in-distribution 與擾動下的表現。
**風險**：需要修改架構並重新訓練，與 D 同樣昂貴。比較適合當作 A 的延伸討論。

---

## 建議時程（以 A + B 為例）

| 週 | 內容 | 由誰做 |
|---|---|---|
| 1 | 工作站環境、RoboTwin 2.0 無頭渲染、用官方 checkpoint 跑通 `eval.sh`、確認 decoder 權重 | **人工**（環境問題不適合交給自動迴圈） |
| 1–2 | 加入擾動、存 rollout（含 foresight 特徵與動作 chunk） | 人工寫好 rollout 腳本，再讓 Claude 迴圈跑各種擾動 |
| 2 | 離線偵測器迭代：誤差定義、視窗、conformal；實作 ActProbe / FIPER baseline | **自動迴圈**（CPU 為主，最划算） |
| 3 | 補實驗、畫圖、寫報告 | 人工 + Claude |

---

## 下一步
1. 打開 LiLa-WAM 的 repo，確認 checkpoint、訓練與評測腳本、LIBERO 設定。
2. 在 meow 上跑 `nvidia-smi`、`ws-status`，確認 GPU 型號與 /tmp2 空間。
3. 選定題目後，把 `wam-research/program.md` 的草稿改成定案版本。
