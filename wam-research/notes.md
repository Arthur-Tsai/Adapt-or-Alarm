# 研究筆記（Claude 每輪更新）

## 本輪計畫
（尚未開始）

## 目前學到什麼
-

## 下一步建議
- Clean 蒐集佇列（`scripts/run_queue.sh`，用 nohup 在 meow1 背景執行，log 在 `runs/queue_clean.log`）跑完 3 × 50 之後，執行 `python analysis/g0.py --out runs/g0_clean.txt`（只用 CPU）判定 stop-loss 0
- 通過之後：實作混合與 shift scenario 的 perturbation（image perturbation 參數要先寫進 program.md，交給人類確認）

## 需要人類決定
- ~~配額倍數造成的預算缺口~~ → **2026-11-22 人類決定：縮小 A 項**。已改寫 program.md 的 A 項：3 個任務 × 3 個 scenario × N，分批蒐集；N 等在空閒 GPU 上量到 T_ep 後再定
- C 項（閉迴路）也需要縮小，等 A 項跑完再決定
- 候選任務：先用已驗證的 place_dual_shoes、open_microwave、stamp_seal（已寫進 program.md）

## 階段 0 紀錄
**候選任務**（LiLa-WAM 論文附錄 Table 8，官方 Clean success rate 50–80%；全表 50 任務的平均可重現論文的 90.48 / 89.04）：

| 任務 | Clean | Randomized |
|---|---|---|
| hanging_mug | 56 | 44 |
| place_dual_shoes | 60 | 54 |
| move_stapler_pad | 66 | 76 |
| open_microwave | 66 | 58 |
| place_a2b_left | 68 | 78 |
| stamp_seal | 72 | 78 |
| place_a2b_right | 76 | 76 |
| turn_switch | 76 | 82 |

**環境問題與解法**
- meow1 連不到 ModelScope → 權重改從官方 Google Drive 鏡像下載
- LiLa-WAM 的 eval bridge 針對舊版 RoboTwin（`script/`、`task_config/`）→ 用 git worktree 取 2026-07-11 版（commit 264b426）放在 `RoboTwin_lila/`
- aloha-agilex 預設用 cuRobo 規劃器 → 在 `wam` 環境裝 CUDA 12.8 編譯工具，從原始碼編譯 cuRobo v0.7.8（只編 sm_86、sm_89）
- cuRobo 把 scipy 升到 1.15.3（RoboTwin 原指定 1.10.1）；若 success rate 明顯偏離官方，優先懷疑此處

### 階段 0 量測結果（2026-11-22）
**重現結果**（demo_clean，1 個 seed，初步）：
| 任務 | 本次 | 論文 Clean |
|---|---|---|
| beat_block_hammer | 5/5 | 96 |
| place_dual_shoes | 12/20 = 60% | 60 |
| open_microwave | 14/20 = 70% | 66 |
| stamp_seal | 9/11 = 82%（逾時中斷） | 72 |

→ 環境重現正確，scipy 1.15.3 沒有造成明顯偏差。

**時間**：place_dual_shoes 20 個 episode 用 38 分鐘、open_microwave 用 43 分鐘、stamp_seal 約 50 秒一個 episode。p0_verify_a 設 1.5 hr，跑到 stamp_seal 第 11 個 episode 時逾時（exit 124）。

**配額倍數 m（關鍵發現）**：
| 實驗 | 牆鐘 | 用掉的配額 | m | 看到的 context |
|---|---|---|---|---|
| p0_smoke3（eval 5 個 episode） | 243 s | 964 s | 4.0 | — |
| p0_verify_a（eval 1.5 hr） | 5400 s | 23626 s | 4.4 | GPU 5 上 C+G、GPU 0 上 G（6 MiB） |
| p0_quota_probe（純 torch，不渲染） | 303 s | 359 s | 1.2 | 1 個 C |
| p0_render_probe（只跑 SAPIEN 光追，不載模型） | 249 s | 1057 s | 4.2 | GPU 4 上 C+G、GPU 0 上 G |

- 倍數來自 SAPIEN 的 Vulkan 渲染程序本身，和模型無關；nvidia-smi 只看得到 2 個 context，但實際計費約 4 倍，原因不明（可能 Vulkan instance 碰到多張卡，但 nvidia-smi 沒列出來）
- `VK_LOADER_DEVICE_SELECT` 只能改預設裝置、不能隱藏其他卡，而且 4 張 4090 的 device ID 相同，所以從我們這端無法排除
- RoboTwin 用光追（rt shader、32 spp、OIDN）。LiLa-WAM 是在這種影像上訓練和評估的，**不應該換成 rasterization**，否則影像分布會改變

**補充（另一個 session 告知）**：p0_verify_a 跑在 GPU 5，那張卡同時被別人用到約 99% 使用率，所以 T_ep 可能被高估。run_gpu.sh 已改成優先挑使用率最低的 GPU（meta.txt 會記錄 util_pct）。m 不受影響：render_probe 是在低使用率的 GPU 4 上量的，仍然是 4.2。

**對預算的影響**（T_ep 待在空閒 GPU 上重新量測，可能偏高估）：每個 episode 約 115 s × 4.3 ≈ 0.14 GPU-hr。階段 A 的 25 GPU-hr 只夠大約 180 個 episode，原計畫是 3 個任務 × 340 個 ≈ 1000 個，**差了約 6 倍**。

**階段 0 用量**：smoke 系列約 0.4 + verify_a 6.56 + 兩個 probe 約 0.39 ≈ **7.3 / 15 GPU-hr**

### 階段 A 紀錄（2026-11-22）
**蒐集程式** `collect/collect_rollouts.py`
- 和官方 eval 用同一套種子與專家預檢，模型輸入也相同；只改了觀測方式：頭部相機只在需要推論時渲染，其他相機不渲染，也不錄影
- 驗證：快速觀測拿到的影像和 `get_obs()` 完全相同（mean|diff| = 0、max = 0）
- 每個 chunk 存 img、state、chunk_raw/chunk、feat（第 −4 層 patch 特徵）、pred_last/pred_t1、cond、dit_attn（12×68）、adapter_attn（4×64×305）
- `F_ep` 每個 chunk 約 2.3 MB；成功的 episode 約 20 MB，失敗的（600 步、38 個 chunk）約 60 MB。place_dual_shoes 25 個 episode 共 1.2 GB
- 先看一下資料（3 個 stamp_seal episode，不用來下結論）：foresight 預測和真實未來的 cosine ≈ 0.80，直接用「目前畫面」當預測只有 ≈ 0.58。失敗的 episode 從 chunk 9 之後機器人停住，此時預測和複製目前畫面一樣好，**殘差可能不會在停滯型失敗時升高**。G0 會檢驗這一點

**成本**：pA_clean_b1（place_dual_shoes 25 個 episode）牆鐘 1270 秒，配額 4373 秒，m ≈ 3.4，成功 18/25。和階段 0 相比，每個 episode 便宜約 3 倍
**G0 主要指標**（看結果之前就固定，寫在 `analysis/g0.py` 的開頭）：r_k = 1 − 所有 patch 的平均 cos(pred_t1[k], feat[k+2])；每個 episode 的分數 = k = 0..10 的最大值（固定時間窗，避免失敗的 episode 比較長而佔便宜）；AUROC 的 95% CI 用 2000 次 episode 層級 bootstrap
**GPU-hr 累計**：階段 0 約 7.4（含 pA_test_fast 0.12），階段 A 目前 1.21 / 25

**Clean 蒐集進度（2026-11-22 21:38，依使用者要求暫停）**
| 任務 | episode | 成功 | 失敗 | 配額（GPU-hr） |
|---|---|---|---|---|
| place_dual_shoes | 50/50 | 35 | 15 | 1.21 + 1.12 |
| stamp_seal | 50/50 | 37 | 13 | 0.26（崩潰）+ 1.28 |
| open_microwave | 0/50 | — | — | 尚未開始 |

- stamp_seal 第一段跑完 5 個 episode 後崩潰（`RuntimeError: cannot create buffer`）。當時 GPU 0 被別人用到 24.1/24.6 GB，渲染器一定會在 GPU 0 開 context，因此判斷是共用 GPU 爭用，屬於暫時性問題。run_queue.sh 已改成遇到崩潰等 60 秒再重試，最多 3 次
- 階段 A 累計約 3.9 / 25 GPU-hr；Clean 目前共 28 個失敗（目標是 open_microwave 完成後達到 ≥ 30）
- **已暫停**：佇列已停止。要繼續的話，執行 `SCEN=clean N=50 bash scripts/run_queue.sh open_microwave`（約 2.5 GPU-hr），之後跑 `analysis/g0.py`
