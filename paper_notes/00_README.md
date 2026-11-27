# 期末專題論文筆記索引

## A. 世界模型 / 世界-動作模型 / 穩健性

| # | 論文 | 一句話 | 筆記 |
|---|---|---|---|
| 1 | **LaWAM**（arXiv 2606.15768） | 把 latent action model 的 decoder 當世界模型，在 DINOv3 特徵空間預測潛空間子目標來引導動作；2.3B、187 ms | [01_LaWAM.md](01_LaWAM.md) |
| 2 | **LeWorldModel**（arXiv 2603.19312） | 只用「預測 MSE + SIGReg」兩項損失，從像素端到端穩定訓練 JEPA 世界模型；15M、規劃快 48× | [02_LeWorldModel.md](02_LeWorldModel.md) |
| 3 | **LiLa-WAM**（arXiv 2608.03701） | 凍結 DINOv3 + 單一 DiT stream 同時預測未來潛表徵與動作；VTT 取代語言；0.5B、單張 24GB GPU | [03_LiLa-WAM.md](03_LiLa-WAM.md) |
| 4 | **RobustVLA**（ICLR 2026） | 4 模態 17 種擾動評測 VLA，發現動作最脆弱；用最壞動作雜訊 + 輸入一致性 + UCB 提升穩健性 | [04_RobustVLA.md](04_RobustVLA.md) |
| 11 | **WAM 綜述**（arXiv 2605.12090，復旦） | 定義 WAM = 建模 p(o′, a \| o, l)；分 Cascaded（Explicit/Implicit）與 Joint（自回歸/擴散：Unified/Multi-Stream）；整理資料、三層評測（視覺/物理/動作合理性）與 7 大挑戰 | [11_WAM_Review.md](11_WAM_Review.md) |

## B. 失敗偵測 / 獎勵模型 / 線上時間定位

| # | 論文 | 一句話 | 筆記 |
|---|---|---|---|
| 5 | **ActProbe**（arXiv 2606.08508） | 只用 action chunk 的 TCE（重疊 MSE）與 ACM（L2 範數）+ 24K 參數 LSTM–MLP 探針，黑箱早期失敗偵測 | [05_ActProbe.md](05_ActProbe.md) |
| 6 | **FIPER**（NeurIPS 2025） | 不需失敗資料：觀測 RND（OOD）AND 動作 chunk 熵（不確定性），conformal 校準、滑動視窗 | [06_FIPER.md](06_FIPER.md) |
| 7 | **Guardian**（arXiv 2512.01946） | 從成功示範自動合成規劃/執行失敗 + CoT（GuardianFail-36k），微調多視角推理 VLM 當驗證器 | [07_Guardian.md](07_Guardian.md) |
| 8 | **OnVTG 階層式事件記憶**（arXiv 2508.04546） | 串流影片中以線段樹事件提案 + 階層式記憶 + 未來預測分支，做準確且低延遲的時間定位 | [08_OnVTG.md](08_OnVTG.md) |
| 9 | **Robometer**（arXiv 2603.02115） | 逐幀進度 + 軌跡偏好雙目標的 VLM 獎勵模型，能利用無標籤失敗資料（RBM-1M，100 萬軌跡） | [09_Robometer.md](09_Robometer.md) |
| 12 | **Foresight**（arXiv 2606.23085） | 外掛 V-JEPA 2-AC 預測「執行下一個 chunk 後」的潛表徵 → causal Transformer 打分 + FCP；只需軌跡成敗標籤、不需策略內部；BEHAVIOR-1K（8,557 步）BalAcc 比 baseline 高 0.14 | [12_Foresight.md](12_Foresight.md) |
| 13 | **FARM**（arXiv 2609.11445） | 凍結 VLA-JEPA predictor 的內部 WM state（768×1024）+ 33,985 參數讀出器；Seen 勝 15 個 baseline，但 strict-Unseen 輸給免訓練的 STAC-Single | [13_FARM.md](13_FARM.md) |
| 14 | **PATCH**（arXiv 2606.16690） | 由 action chunk 投影執行走廊，DINOv3 patch 潛動態 NLL − 自身運動 → 只累積走廊內持續殘差；短暫遮擋誤報 0.97 → 0.07；PATCH-Router 暫停 / 隊友介入 / 恢復 | [14_PATCH.md](14_PATCH.md) |

## D. 測試時訓練 / 適應（TTT / TTA）

| # | 論文 | 一句話 | 筆記 |
|---|---|---|---|
| 18 | **T³VF**（arXiv 2605.08215，ICML 2026） | VF-VLA（Mantis）用「預測未來畫面 vs. n 步後實際畫面」做 TTT，只更新 query tokens；動作變異數 + 自適應分位數挑樣本 | [18_T3VF.md](18_T3VF.md) |
| 15 | **VANE**（arXiv 2608.09448） | MoLP 路由 latent prompt + 預測 V-JEPA 2 未來 token（k=8）當代理 + attention 事件觸發 shadow 更新、未來驗證後才 commit；WidowX 71.2%，Google Robot 增益不一致 | [15_VANE.md](15_VANE.md) |
| 16 | **Juno**（arXiv 2610.09940） | LeWM 式 JEPA 同時當表徵主幹、預測 teacher、可適應動力學；Dynamics-first TTT：世界模型用**含失敗**的全部轉移更新，策略只用驗證成功的資料（離線） | [16_Juno.md](16_Juno.md) |
| 17 | **SALT**（arXiv 2610.07946） | 前一 chunk 未執行的 leftover 與下一 chunk 前綴時間對齊 → 當自監督目標；干擾中途出現時錨定偏移前的計畫；LIBERO-10 損壞下 SmolVLA 43.9 → 53.2 | [17_SALT.md](17_SALT.md) |

## C. 視覺基礎模型

| # | 論文 | 一句話 | 筆記 |
|---|---|---|---|
| 10 | **DINOv3**（arXiv 2508.10104，Meta） | 7B 自監督 ViT + 16.89 億張精選影像；Gram anchoring 解決 dense 特徵劣化；凍結即在分割/深度/3D/追蹤 SOTA，並蒸餾成 ViT-S～H+ 與 ConvNeXt 家族 | [10_DINOv3.md](10_DINOv3.md) |

> DINOv3 是 **LaWAM**（蒸餾版 ViT-B/16）與 **LiLa-WAM**（ViT-L/16，第 17、21 層）的凍結視覺 encoder；**LeWorldModel** 則刻意不用預訓練 encoder，而 DINO-WM（LeWM 的基線）用的是 DINOv2。

---

## 橫向比較 A：世界模型類

| | LaWAM | LeWorldModel | LiLa-WAM | RobustVLA |
|---|---|---|---|---|
| 類型 | 潛空間 WAM（策略） | JEPA 世界模型 + 規劃 | 潛空間 WAM（策略） | VLA 穩健訓練 |
| 視覺表徵 | 凍結 DINOv3 ViT-B | **從頭學** ViT-Tiny | 凍結 DINOv3 ViT-L（第 17、21 層） | π0 / OpenVLA 原生 |
| 未來預測方式 | LaWM 預測完整子目標特徵圖，**推論時使用** | predictor 自回歸預測下一個嵌入，供 CEM 規劃 | foresight token **只在訓練時監督**，推論丟棄 decoder | — |
| 防崩塌 / 穩定化 | 凍結 encoder + KL | **SIGReg** | 凍結 encoder | — |
| 任務條件 | 語言（Qwen3-VL） | 目標影像（goal embedding） | **VTT**（視覺轉移方向） | 語言 |
| 動作生成 | Alternate-DiT flow matching | CEM + MPC | DiT flow matching | flow matching（π0） |
| 訓練階段 | 兩階段 | 單階段 | 單階段 | 微調 |
| 規模 | 2.3B（LaWM 230M） | 15M | 0.5B（可訓練 0.2B） | π0 3B |
| 算力 | 16–64×H100 | 單 GPU 數小時 | 單 24GB GPU（~110 GPU-hr） | — |
| LIBERO 平均 | 98.6 | — | 97.1 | 擾動下 76.6 |
| RoboTwin 2.0（clean） | 92.64 | — | 90.48 | — |

## 橫向比較 B：失敗偵測 / 監控類

| | ActProbe | FIPER | Guardian | Robometer |
|---|---|---|---|---|
| 輸入訊號 | 只有 action chunk（TCE、ACM） | 觀測嵌入（RND）+ 重抽樣動作熵 | 多視角影像 + 任務/計畫文字 | 影片 + 語言指令 |
| 需要接觸策略？ | 黑箱（只需輸出動作） | 需策略的觀測 encoder、需重抽樣 | 否 | 否 |
| 需要失敗資料？ | 需要（成敗標籤） | **不需要** | 自動合成 | 用無標籤失敗做偏好 |
| 輸出 | 逐步失敗機率 | 二元警報 | 二元判斷 + CoT 推理 | 逐幀進度 + 成功 + 偏好 |
| 時間尺度 | 每個 chunk、~3 ms | 每個策略步 | 每個子任務 / 計畫（0.7–4.3 s） | 逐幀（VLM 推論） |
| 校準 | split conformal 單一閾值 | functional conformal（有誤報上界） | — | 由獎勵時間不一致判斷 |
| 下游應用 | RL 提早終止（少 2.9× 互動）、實機警報 | 安全中止 | 重新規劃 / 重試 | 線上/離線 RL、資料篩選、失敗偵測 |

## 橫向比較 C：世界模型類失敗監控（Foresight / FARM / PATCH）

| | Foresight | FARM | PATCH |
|---|---|---|---|
| 預測器 | 外掛 V-JEPA 2-AC（凍結 encoder，predictor 每個 benchmark 從頭訓練） | 策略本身 VLA-JEPA 的內部 predictor（凍結） | 獨立訓練的 DINOv3 patch ConvNet |
| 訊號 | 預測潛表徵本身（patch 平均池化） | 最後一個 predictor block 的 token | 觀測 patch 在預測高斯下的 NLL（殘差） |
| 空間資訊 | 丟掉（pooling） | attention pooling | 保留，並用走廊 + 自身運動遮罩 |
| 需要失敗標籤？ | 需要（軌跡層級） | 需要（軌跡層級） | **不需要**（只用正常 rollout） |
| 閾值 | FCP 時變 | 取 max 後掃描（AUROC） | 訓練殘差 p99.5 + latch |
| 主要弱點 | 1.3B、~183 ms；跨策略遷移不對稱 | 新任務 / 新策略 zero-shot 不穩 | 需相機校準、固定視角；規模小 |

## 橫向比較 D：VLA 測試時適應

| | T³VF | VANE | Juno-TTT | SALT |
|---|---|---|---|---|
| 自監督訊號 | 預測 vs. 實際未來影像 | 預測 vs. 實際未來 V-JEPA 2 token | 世界模型 JEPA 預測損失 + 對齊損失 | 前一 chunk 的 leftover 動作 |
| 更新參數 | query tokens | latent prompt bank | 世界模型全參數 → 策略 LoRA + action head | action expert key 投影的奇異值縮放 |
| 何時更新 | 動作變異數低的步 | attention 事件 + 未來驗證才 commit | 離線，蒐集完 rollout 後 | 特徵變化閘門觸發後每次 replan |
| 失敗資料怎麼處理 | 未明確處理 | 未處理 | 世界模型**吃下**失敗；策略只用驗證成功 | 未處理（假設偏移前計畫正確） |
| 有失敗警報？ | 無 | 無 | 無 | 無（閘門乾淨誤觸發 26.5%） |
| 增益 | +0.5～+2.8 | 相對 No TTT +0.5～+1.6 | SimplerEnv +4.2；實機 +15～25 | LIBERO-10 損壞 +7.3～+9.3 |

> 四篇 TTT 都**沒有**任何失敗警報；三篇世界模型監控也都**沒有**模型更新。這正是 Adapt-or-Alarm 要填的空缺，詳見各筆記的「個人筆記」。

> **OnVTG** 不屬於機器人領域，但它處理的「線上、看不到未來、要盡早預測事件開始」與失敗預測的核心問題相同；它的 SD/ED 延遲指標、ActProbe 的 F1 vs. T-det、FIPER 的 TWA 都是在衡量「準確度–時效」權衡。

---

## 可能的專題切入點

1. **穩健性評測遷移**：把 RobustVLA 的 17 種擾動套到 LeWM / LiLa-WAM 上，比較世界模型類方法與 VLA 的弱點分佈（你在 RobustVLA 上的註記想法）。
2. **把 RobustVLA 的輸出端對抗訓練移植到 LiLa-WAM**：兩者都用 flow matching，且 LiLa-WAM 單卡可訓練，實驗成本低。
3. **端到端 encoder vs. 凍結 DINOv3**：用 LeWM 的 SIGReg 思路替換 LiLa-WAM 的凍結 encoder，看能否在更小模型上維持表現。
4. **擾動下的失敗偵測**：用 RobustVLA 的擾動製造失敗，比較 ActProbe（動作）、FIPER（觀測 + 動作）、Robometer（外部影片）誰能最早、最準地偵測——對應「動作最脆弱」是否也代表「動作訊號最早異常」。
5. **WAM 的預測子目標能否當失敗預警**：LaWAM 的潛空間子目標與實際執行的落差，或 LiLa-WAM 的 foresight 預測誤差，是否可以當作免訓練的失敗訊號（與 FIPER 的 RND-OE 比較）。
6. **分層監控系統**：低階用 ActProbe/FIPER 做即時中止，高階用 Guardian 解釋並重新規劃、Robometer 提供進度獎勵；評估指標可借用 TWA 與 OnVTG 的 SD/ED。
