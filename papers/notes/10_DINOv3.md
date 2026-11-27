# DINOv3

> **原標題**：DINOv3
> **作者**：Oriane Siméoni\*, Huy V. Vo\*, Maximilian Seitzer\*, Federico Baldassarre\*, Maxime Oquab\*, Cijo Jose, Vasil Khalidov, Marc Szafraniec, Seungeun Yi, Michaël Ramamonjisoa, Francisco Massa, Daniel Haziza, Luca Wehrstedt, Jianyuan Wang, Timothée Darcet, Théo Moutakanni, Leonel Sentana, Claire Roberts, Andrea Vedaldi, Jamie Tolan, John Brandt, Camille Couprie, Julien Mairal, Hervé Jégou, Patrick Labatut, Piotr Bojanowski（\*通訊作者）
> **單位**：Meta AI Research、WRI、Inria
> **來源**：arXiv:2508.10104v1 [cs.CV]，2025/08/13（技術報告，67 頁）

---

## 一句話總結

把 DINOv2 的自監督學習（SSL）擴展到 **7B 參數 ViT + 16.89 億張精選影像**，並提出 **Gram anchoring**——讓學生網路 patch 特徵的 **Gram 矩陣（兩兩相似度結構）** 對齊早期 checkpoint 的 Gram 矩陣——解決大模型長時間訓練時 **dense 特徵劣化** 的問題；再經高解析度後訓練、單教師多學生蒸餾（ViT-S～H+、ConvNeXt）與文字對齊，得到一個 **凍結不微調** 就在分割、深度、3D 對應、追蹤、偵測等 dense 任務上大幅領先的通用視覺 backbone。

> 這也是 **LaWAM、LiLa-WAM** 所使用的凍結視覺 encoder（見 01、03 筆記）。

---

## 摘要（翻譯）

自監督學習有望免除人工資料標註，讓模型能輕鬆擴展到巨量資料與更大的架構。由於不針對特定任務或領域，這種訓練範式有潛力用 **單一演算法** 從各種來源（從自然影像到空拍影像）學習視覺表徵。

本技術報告介紹 **DINOv3**，透過簡單而有效的策略朝此願景邁出重要一步：
1. 透過謹慎的 **資料準備、設計與優化**，同時擴展資料集與模型規模；
2. 提出新方法 **Gram anchoring**，有效解決「長時間訓練下 dense 特徵圖劣化」這個已知但未解決的問題；
3. 採用 **事後（post-hoc）策略**，進一步增強模型在解析度、模型大小與文字對齊上的彈性。

結果是一個 **不需微調** 就在廣泛場景中超越專門 SOTA 的多用途視覺基礎模型。DINOv3 產生高品質的 dense 特徵，在各種視覺任務上顯著超越先前的自監督與弱監督基礎模型。作者也釋出 DINOv3 系列模型，以可擴展的方案因應不同資源限制與部署情境。

![Fig.1 DINOv3 概觀](figs/DINOv3/fig1.png)

*圖 1：(a) 歷年 ImageNet-1k linear probing 準確度：全監督（SL）、弱監督（WSL）、自監督（SSL）。SSL 雖起步較晚，已追上近年的 ImageNet 天花板。(b) SSL 的獨特優勢是高品質 dense 特徵——DINOv3 在 dense 任務（深度、追蹤、分割）上大幅領先最佳 WSL 模型。(c)(d) 在自然影像與空拍影像上訓練的 DINOv3 對高解析度影像的特徵 PCA 圖。*

---

## 1. 研究動機與貢獻

**SSL 的優點**：不需影像–metadata 配對，可用近乎無限的原始影像訓練；對分佈偏移穩健，提供強的全域與局部特徵；單一凍結 backbone 能服務多種任務；適合缺乏標註的領域（病理、生物、醫學影像、遙測、天文、粒子物理）。

**擴大規模時遇到的三個問題**：
1. 不清楚如何從無標註資料中 **收集有用的資料**；
2. 常用的 cosine schedule 需要 **事先知道訓練長度**，大規模語料下難以決定；
3. **特徵品質在訓練早期之後逐漸下降**（patch 相似度圖變雜亂），在 ViT-Large（300M）以上、長時間訓練時尤其明顯 → 限制了擴展 DINOv2 的價值。

**三個目標**：(1) 跨任務與領域的通用基礎模型；(2) 改善 SSL 模型在 dense 特徵上的缺點；(3) 釋出可直接使用的模型家族。

![Fig.2 DINOv3 家族表現](figs/DINOv3/fig2.png)

*圖 2：DINOv3 家族與其他自監督/弱監督模型家族在不同基準上的比較（橫軸 log-FLOPs）。(a) ADE20k 語意分割、(b) NAVI 3D 關鍵點匹配、(c) ObjectNet OOD 分類。DINOv3 在 dense 基準上大幅領先，包括使用遮罩標註先驗的 AM-RADIO。*

![Fig.3 高解析度 dense 特徵](figs/DINOv3/fig3.png)

*圖 3：高解析度 dense 特徵。以紅色十字標記的 patch 與所有其他 patch 的 cosine 相似度圖，輸入 4096×4096。*

**貢獻**：
- **(i) 資料擴展**：自動化資料精選得到大型「背景」訓練集，混入少量專門資料（ImageNet-1k）。
- **(ii) 架構與訓練**：7B 參數客製 ViT、axial RoPE（加上避免位置偽影的正則化）、**常數超參數** 訓練 1M 次迭代（取代 DINOv2 的多個 cosine schedule）。
- **(iii) Gram anchoring**：新增的訓練階段，清除特徵圖雜訊，大幅提升參數式與非參數式 dense 任務。
- **(iv) 後訓練**：高解析度適應 + 高效的 **單教師、多學生蒸餾**。
- 凍結 backbone 達到 COCO 偵測 **66.1 mAP**、ADE20k 分割 **63.0 mIoU**，超越專門微調的系統；並套用到衛星影像，超越所有先前方法。

---

## 2. 相關研究

- **自監督學習**：
  - 語言領域因離散性容易設計前置任務；視覺早期做法有預測相對位置、拼圖、修補、上色等。
  - **遮罩重建**：MAE（像素）→ data2vec、I-JEPA（預測潛空間，即 **JEPA**）→ V-JEPA（影片）。
  - **判別式**（DINOv3 屬此類）：實例分類 → 對比學習（MoCo、SimCLR、BYOL、VICReg）→ 自我分群（DeepCluster、SwAV、DINO）→ iBOT（判別式 + 遮罩重建）。多數方法難以擴展到大模型。
- **視覺基礎模型**：AlexNet → ImageNet 監督遷移 → JFT-300M、ViT-22B；弱監督：CLIP、ALIGN、OpenCLIP、MetaCLIP、SigLIP / SigLIP 2、**Perception Encoder（PE）**（最大模型用 86B 樣本訓練）。無監督擴展相對少：**DINOv2** 首次讓 SSL 追上開源 CLIP；Web-DINO 擴到 7B 但 dense 結果不佳；Franca 用開放資料。
- **Dense transformer 特徵**：多模態、生成、3D、影片理解、**機器人** 都仰賴 dense 特徵。改善局部特徵的方法：局部 SSL 損失、**register tokens**（Darcet et al.）、**agglomerative 蒸餾**（AM-RADIO 結合 SAM + CLIP + DINOv2；PE-spatial 蒸餾 SAM 2）。風格轉換中用 **Gram 矩陣** 衡量特徵相關結構的想法，被本文借來做 patch 一致性正則化——但教師是 **SSL 模型自己的早期版本**。

---

## 3. 無監督大規模訓練

### 3.1 資料準備

從 Instagram 公開貼文約 **170 億張** 影像的資料池中建立三部分：

1. **分群式精選**：以 DINOv2 嵌入做 5 層階層式 k-means（2 億 → 800 萬 → 80 萬 → 10 萬 → 2.5 萬群），再平衡取樣 → **LVD-1689M**（16.89 億張），平衡涵蓋網路上所有視覺概念。
2. **檢索式精選**：檢索與種子資料集相似的影像，涵蓋下游任務相關概念。
3. **公開資料集**：ImageNet-1k、ImageNet-22k、Mapillary Street-level Sequences。

**取樣**：每次迭代隨機選擇「只來自 ImageNet-1k 的同質 batch」（佔 10%）或「混合其他所有部分的異質 batch」。

**資料消融**（200k 迭代的短訓練）：

| 資料集 | IN1k k-NN | IN1k Linear | ObjectNet | iNat 2021 | Paris 檢索 |
|---|---|---|---|---|---|
| 原始資料 | 80.1 | 84.8 | 70.3 | 70.1 | 63.3 |
| 分群 | 79.4 | 85.4 | 72.3 | 81.3 | 85.2 |
| 檢索 | 84.0 | 86.7 | 70.7 | 86.0 | 82.7 |
| **LVD-1689M（本文混合）** | **84.6** | **87.2** | **72.8** | **87.0** | **85.9** |

沒有單一精選方法在所有基準都最好，混合後兼得兩者優點。

### 3.2 大規模自監督訓練

**學習目標**（沿用 DINOv2）：
- 影像層級 **DINO 損失** + patch 層級的潛空間重建 **iBOT 損失**；
- 把 DINO 的 centering 換成 SwAV 的 **Sinkhorn-Knopp**；
- 局部與全域 crop 的 backbone 輸出各用專屬 LayerNorm（後期 ImageNet kNN +0.2、ADE20k +1 mIoU、NYUv2 RMSE −0.02）；
- **KoLeo 正則**讓 batch 內特徵均勻分佈（分散式實作，每 16 個樣本一組）。

$$\mathcal L_{Pre} = \mathcal L_{DINO} + \mathcal L_{iBOT} + 0.1\cdot\mathcal L_{DKoleo}$$

**架構（教師模型比較）**：

| | DINOv2 | DINOv3 |
|---|---|---|
| Backbone | ViT-giant | ViT-7B |
| 參數量 | 1.1B | **6.7B** |
| Blocks | 40 | 40 |
| Patch size | 14 | **16** |
| 位置編碼 | Learnable | **RoPE** |
| Registers | 4 | 4 |
| Embed. dim | 1536 | **4096** |
| FFN | SwiGLU 4096 | SwiGLU 8192 |
| Attention heads（維度） | 24（64） | 32（128） |
| DINO head / prototypes | 4096-4096-256 / 128k | 8192-8192-512 / 256k |
| iBOT head / prototypes | 4096-4096-256 / 128k | 8192-8192-384 / 96k |

- 客製 RoPE：每個 patch 在正規化的 [−1, 1] 座標框中，attention 依相對位置加偏差；**RoPE-box jittering**：座標框隨機縮放到 [−s, s]（s ∈ [0.5, 2]），提升對解析度、尺度、長寬比的穩健性。

**優化**：
- **移除所有超參數排程**，學習率、weight decay、教師 EMA 動量皆為常數（只保留 learning rate 與 teacher temperature 的線性 warmup）→ 只要下游表現還在進步就能一直訓練下去，超參數也更少。
- AdamW、batch 4096（256 張 GPU）、multi-crop（2 個全域 256 px + 8 個局部 112 px），每 batch 共 3.7M tokens。

---

## 4. Gram Anchoring：dense 特徵的正則化

### 4.1 訓練過程中 patch 層級一致性的流失

![Fig.5 cosine 相似度與表現演變](figs/DINOv3/fig5.png)

*圖 5：(a) CLS token 與輸出 patch 的 cosine 相似度；(b) ViT-g、(c) ViT-7B 的 ImageNet linear 準確度與 VOC 分割表現。分割表現在 patch 與 CLS 相似度低時最好；隨訓練進行相似度上升，dense 任務表現下降。*

- 長時間訓練時，**全域指標持續上升，但 dense 任務約在 200k 迭代後開始下降**；ViT-7B 甚至降到比早期還低。
- 這與 register tokens 處理的「高範數 patch 離群值」不同：加了 registers 後 patch 範數穩定，但 **CLS 與 patch 的 cosine 相似度逐漸上升 → patch 特徵的局部性下降**。

![Fig.6 patch 相似度圖演變](figs/DINOv3/fig6.png)

*圖 6：紅色標記 patch 與其他 patch 的 cosine 相似度隨訓練演變。200k 迭代時平滑且局部化；600k 之後越來越多無關 patch 與參考 patch 高度相似，特徵圖變雜。*

### 4.2 Gram Anchoring 目標

- 觀察：**學習強判別特徵** 與 **維持局部一致性** 相對獨立（全域與 dense 表現不相關）；DINO + iBOT 的平衡不穩定，全域表徵會逐漸主導。
- 做法：不直接約束特徵本身，而是約束 **Gram 矩陣**（一張影像所有 patch 特徵兩兩內積），讓學生的 Gram 矩陣靠近早期模型（**Gram teacher**，dense 性質較好）的 Gram 矩陣 → 特徵可以自由移動，只要 **相似度結構** 保持一致。
- 令 `X_S`、`X_G` 分別為學生與 Gram teacher 的 P×d、L2 正規化局部特徵：

$$\mathcal L_{Gram} = \big\|X_S X_S^\top - X_G X_G^\top\big\|_F^2$$

- 只在全域 crop 上計算；為了效率 **1M 迭代後才開始**——有趣的是，晚加入仍能「修復」已嚴重劣化的局部特徵。每 10k 迭代把 Gram teacher 更新為當前 EMA 教師。這個第二階段稱為 **refinement step**：

$$\mathcal L_{Ref} = w_D\,\mathcal L_{DINO} + \mathcal L_{iBOT} + w_{DK}\,\mathcal L_{DKoleo} + w_{Gram}\,\mathcal L_{Gram}$$

![Fig.7 損失演變](figs/DINOv3/fig7.png)

*圖 7：iBOT 損失、DINO 全域損失與 Gram 損失的演變（綠色為使用 Gram 目標的 refinement 期間）。Gram 目標讓 iBOT 損失下降得更快，對 DINO 損失影響不大 → Gram 與 iBOT 對特徵的影響方式相似，DINO 則不同。*

![Fig.8 Gram anchoring 後的表現](figs/DINOv3/fig8.png)

*圖 8：加入 Gram anchoring 後各基準的表現（L_Ref；以及使用高解析度 Gram teacher 的 L_HRef）。dense 任務在前 10k 迭代內就顯著提升，Gram teacher 更新後 ADE20k 還有額外增益；更長的訓練也讓 ObjectNet 等全域基準受益。*

### 4.3 利用更高解析度特徵

- 把 **兩倍解析度** 的影像輸入 Gram teacher，再以雙三次內插 **2× 降採樣** 到學生輸出大小 → 得到更平滑、一致的 patch 特徵，用它的 Gram 矩陣取代 `X_G`，稱為 **L_HRef**。
- 在 L_Ref 之上再 **+2 mIoU（ADE20k）**。
- Gram teacher 取 100k 或 200k 迭代差異不大；取 1M 迭代（patch 一致性已變差）則有害。

![Fig.9 高解析度 Gram](figs/DINOv3/fig9.png)

*圖 9：(a) 不同輸入解析度的 Gram 矩陣——高解析度特徵的一致性經降採樣後仍保留；(b) Gram teacher 的迭代數與解析度消融（基線 IN1k 88.2 / ADE 50.3 / NYU 0.307；用 200k、2× 解析度的 Gram teacher 達 ADE 55.7 / NYU 0.281）。*

![Fig.10 Gram anchoring 質性效果](figs/DINOv3/fig10.png)

*圖 10：使用 L_HRef 前後的 cosine 相似度圖（輸入 1024×1024），特徵相關性大幅改善。*

---

## 5. 後訓練

### 5.1 解析度擴展

- 主訓練在 256 px（patch 16 時與 DINOv2 的 224/14 序列長度相同），但實務常需 512 以上且解析度不固定。
- 高解析度適應：混合解析度，全域 crop ∈ {512, 768}、局部 crop ∈ {112, 168, 224, 336}；**同樣加入 Gram anchoring（以 7B 為 Gram teacher）**——沒有它 dense 任務會明顯退化。

![Fig.11 高解析度適應效果](figs/DINOv3/fig11.png)

*圖 11：解析度擴展前（Pre-HR）與後（Post-HR）在不同評估解析度的表現：(a) ImageNet linear 小幅提升且穩定；(b) ObjectNet 低解析度略降、高解析度提升；(c) ADE20k 分割與 (d) DAVIS 追蹤隨解析度增加而變好。*

![Fig.4 極高解析度](figs/DINOv3/fig4.png)

*圖 4：極高解析度下的 dense 特徵 PCA（前三主成分映射到 RGB，背景已遮罩）。從 512² 到 4096²，特徵保持清晰且語意一致——遠超訓練最大解析度 768。*

### 5.2 模型蒸餾

- 把 ViT-7B 蒸餾成 ViT-S（21M）、S+（29M）、B（86M）、L（0.3B）、H+（0.8B），以及 ConvNeXt T/S/B/L。
- 使用與第一階段相同的目標，但教師是 **固定的 7B 模型**（不用 EMA）；蒸餾時沒有 patch 一致性問題，所以 **不用 Gram anchoring**。訓練 1M 迭代 + 250k 迭代 cosine cooldown，再做高解析度階段。

**高效多學生蒸餾**：

![Fig.12 多學生蒸餾](figs/DINOv3/fig12.png)

*圖 12：同時蒸餾 3 個學生：教師推論分攤到所有節點、all-gather 共享輸入與結果，再由各學生小組各自訓練；調整各組 GPU 數使每個學生的步驟時間相同，減少在同步屏障的閒置。*

- 增加一個學生 → (1) 降低每張 GPU 的每步計算量（加快整體蒸餾）；(2) 總計算只增加該學生的訓練成本（教師推論成本固定）。

### 5.3 文字對齊（dino.txt）

- 採 LiT 範式：**凍結視覺 encoder**，從頭訓練文字 encoder 做對比學習；視覺端加兩層 transformer。
- 關鍵：把 **平均池化的 patch 嵌入與 CLS token 串接** 後再與文字嵌入匹配 → 同時對齊全域與局部特徵，提升 dense 任務。

---

## 6. 評估（凍結 DINOv3 7B）

**基線**：弱監督 PE-core、SigLIP 2；自監督 DINOv2（含 registers）、Web-DINO、Franca；agglomerative 的 AM-RADIOv2.5（蒸餾 DINOv2 + CLIP + DFN + SAM）、PE-spatial（蒸餾 SAM 2）。

### 6.1 Dense 特徵品質

**質性比較**

![Fig.13 dense 特徵比較](figs/DINOv3/fig13.png)

*圖 13：由左至右 SigLIP 2、PE-spatial、DINOv2（含 registers）、DINOv3 的 dense 特徵 PCA；DINOv3 特徵更銳利、雜訊少、語意一致性更好。*

**Dense linear probing**（分割 mIoU ↑、深度 RMSE ↓）

| 方法 | ViT | ADE20k | Cityscapes | VOC | NYUv2 ↓ | KITTI ↓ |
|---|---|---|---|---|---|---|
| AM-RADIOv2.5 | g/14 | 53.0 | 78.4 | 85.4 | 0.340 | 2.918 |
| PE-spatial | G/14 | 49.3 | 73.2 | 82.7 | 0.362 | 3.082 |
| SigLIP 2 | g/16 | 42.7 | 64.8 | 72.7 | 0.494 | 3.273 |
| PE-core | G/14 | 38.9 | 61.1 | 69.2 | 0.590 | 4.119 |
| Franca | g/14 | 46.3 | 68.7 | 82.9 | 0.445 | 3.140 |
| DINOv2 | g/14 | 49.5 | 75.6 | 83.1 | 0.372 | 2.624 |
| Web-DINO | 7B/14 | 42.7 | 68.3 | 76.1 | 0.466 | 3.158 |
| **DINOv3** | 7B/16 | **55.9** | **81.1** | **86.6** | **0.309** | **2.346** |

ADE20k 比自監督基線高 6+、比弱監督高 13+、比蒸餾自 SAM 的 PE-spatial 高 6+、AM-RADIO 高近 3；只用線性分類器就有 55.9，離 SOTA（63.0）不遠。

**3D 對應（Probe3D 協定，correspondence recall）**

| 方法 | NAVI（幾何） | SPair（語意） |
|---|---|---|
| AM-RADIOv2.5 | 59.4 | 56.8 |
| PE-spatial | 53.8 | 49.6 |
| SigLIP 2 | 49.4 | 42.6 |
| PE-core | 39.9 | 23.1 |
| DINOv2 | 60.1 | 56.1 |
| **DINOv3** | **64.4** | **58.7** |

弱監督模型缺乏 3D 感知；SSL 似乎是此任務的關鍵。

**無監督物體發現（TokenCut，CorLoc）**

![Fig.14 物體發現](figs/DINOv3/fig14.png)

*圖 14：在各 backbone 輸出特徵上套用 TokenCut。DINOv3：VOC07 66.1、VOC12 69.5、COCO 55.1，全面最佳（DINOv2 因特徵偽影在此任務失敗）；右側為 DINOv3 不需標註、無後處理預測的遮罩。*

**影片分割追蹤（J&F-mean，非參數標籤傳播）**

| 方法 | DAVIS S / M / L | YouTube-VOS S / M / L | MOSE S / M / L |
|---|---|---|---|
| AM-RADIOv2.5 | 66.5 / 77.3 / 81.4 | 70.1 / 78.1 / 79.2 | 44.0 / 52.6 / 54.3 |
| PE-spatial | 68.4 / 74.5 / 70.5 | 68.5 / 67.5 / 55.6 | 39.3 / 40.2 / 34.0 |
| DINOv2 | 63.9 / 73.6 / 76.6 | 65.6 / 73.5 / 74.6 | 40.4 / 47.6 / 48.5 |
| **DINOv3** | **71.1 / 79.7 / 83.3** | **74.1 / 80.2 / 80.7** | **46.0 / 53.9 / 55.6** |

DAVIS-L 83.3，比 DINOv2 高 6.7；隨解析度增加表現持續上升（SigLIP 2、PE-core 持平，PE-spatial 反而下降）。

![Fig.15 追蹤範例](figs/DINOv3/fig15.png)

*圖 15：給定第一幀的實例遮罩，依 DINOv3 特徵空間的 patch 相似度傳播到後續影格（輸入 2048×1536）。*

**影片分類**（4 層 attentive probe，top-1，Single / TTA）：UCF101 93.5/93.5、SSv2 70.1/70.8、K400 87.8/88.2——與 PE-core、SigLIP 2 同級、明顯勝 DINOv2 與 AM-RADIO；需要動作理解的 SSv2 上，專門的影片模型 V-JEPA 2（73.8/75.4）最好。

### 6.2 全域影像描述子

**ImageNet linear probing 與 OOD**

| 方法 | ViT | Val | V2 | ReaL | R | Sketch | A | C ↓ | ObjectNet |
|---|---|---|---|---|---|---|---|---|---|
| AM-RADIOv2.5 | g/14 | 88.0 | 80.2 | 90.3 | 83.8 | 67.1 | 81.3 | 27.1 | 68.4 |
| PE-core | G/14 | **89.3** | **81.6** | 90.4 | **92.2** | **71.9** | **89.0** | 22.7 | **80.2** |
| SigLIP 2 | g/16 | 89.1 | **81.6** | **90.5** | **92.2** | 71.8 | 84.6 | 30.0 | 78.6 |
| DINOv2 | g/14 | 87.3 | 79.5 | 89.9 | 81.1 | 65.4 | 81.7 | 24.1 | 66.4 |
| **DINOv3** | 7B/16 | 88.4 | 81.4 | 90.4 | 91.1 | 71.3 | 86.9 | **19.6** | 79.0 |

- 相較 DINOv2：ImageNet-R +10、Sketch +6、ObjectNet +13。
- 與最強弱監督模型（SigLIP 2、PE）相當：Val 落後 0.7–0.9，但更「乾淨」的 V2、ReaL 幾乎相同；ImageNet-C **最穩健**。
- **首次有 SSL 模型在影像分類上達到與弱監督、監督模型相當的結果**——而它只從影像學習。

**細粒度分類與實例檢索**

| 方法 | Fine-S | Places | iNat18 | iNat21 | Oxford-H | Paris-H | Met (GAP) | AmsterTime |
|---|---|---|---|---|---|---|---|---|
| PE-core | **94.5** | **71.3** | **86.6** | 87.0 | 32.7 | 68.9 | 10.6 | 23.1 |
| SigLIP 2 | 93.7 | 70.5 | 80.7 | 82.7 | 25.1 | 60.9 | 13.9 | 15.5 |
| DINOv2 | 92.6 | 68.2 | 80.7 | 86.1 | 58.2 | 84.6 | 44.6 | 48.9 |
| **DINOv3** | 93.0 | 70.0 | 85.6 | **89.8** | **60.7** | **87.1** | **55.4** | **56.5** |

iNat21 89.8% 勝 PE-core 的 87.0%；檢索全面大幅領先（Met +10.8、AmsterTime +7.6 vs. DINOv2）。

### 6.3 作為複雜視覺系統的基礎（backbone 凍結）

| 任務 | 系統 | 結果 |
|---|---|---|
| **物體偵測** | Plain-DETR（decoder 僅 100M 可訓練），Objects365 預訓練 → COCO | COCO **66.1 mAP**（TTA）、COCO-O 66.4 / ER 36.8 → SOTA；其他方法可訓練參數都 > 300M。**首個使用凍結 backbone 的競爭力偵測模型** |
| **語意分割** | ViT-Adapter（移除 injector）+ Mask2Former，COCO-Stuff → Hypersim → ADE20k | ADE20k **63.0 mIoU**（TTA），與 ONE-PEACE 並列 SOTA；COCO-Stuff、VOC 也勝過先前模型 |
| **單目深度** | 把 Depth Anything V2 的 DINOv2 換成凍結 DINOv3 + 加大 DPT head | 5 個真實資料集多數 SOTA（如 NYUv2 ARel 4.3 / δ1 98.0）；繼承 DINOv2 的 **sim-to-real** 能力 |
| **3D 理解** | VGGT 中把 DINOv2 ViT-L 換成 DINOv3 ViT-L | 相機姿態、多視角深度、雙視角匹配全面超越原 VGGT |

---

## 7. DINOv3 模型家族

![Fig.16 蒸餾模型規格](figs/DINOv3/fig16.png)

*圖 16：(a) 各蒸餾模型的參數量與 GFLOPs（256² / 512²）：ViT-S 21M、S+ 29M、B 86M、L 300M、H+ 840M、7B 6716M；ConvNeXt T/S/B/L 29M–198M。(b) ViT-H+ 與 7B 教師的比較——參數少近 10 倍，表現接近。*

- **ViT 家族**：dense 任務一致領先同尺寸開源模型（DINOv2、SigLIP 2、PE）；ViT-L 在 ADE20k 比最佳對手 DINOv2 高 6+ mIoU、ViT-B 高約 3；全域任務仍具競爭力。
- **ViT-H+ ≈ 7B 教師**，證明蒸餾有效，也支持「訓練超大模型對社群有益」的觀點。

![Fig.17 多解析度穩定性](figs/DINOv3/fig17.png)

*圖 17：ViT 家族在多種解析度下特徵的穩定性（主成分 5–7 映射到 RGB）。ViT-S+ 在 896×512～3584×2048 穩定；ViT-L 到 7168×4096 才開始漂移；ViT-H+ 全範圍都穩定。*

- **ConvNeXt 家族**（適合資源受限、易量化）：解析度 256 時 ImageNet 略輸 ImageNet-22k 監督版（CNX-T ReaL −0.7），但 512 時反超（監督版退化）；OOD 分類差距大；dense 任務大幅領先（CNX-T ADE20k 42.7 vs. 24.8，+17.9；CNX-L 47.8 vs. 33.3，+14.5）。從有 CLS token 的 ViT 蒸餾到沒有 CLS 的 CNN，跨架構知識轉移並不簡單。
- **dino.txt 零樣本**（ViT-L）：

| 方法 | IN1k | IN-A | IN-R | ObjectNet | COCO I→T | T→I | ADE20k | Cityscapes |
|---|---|---|---|---|---|---|---|---|
| EVA-02-CLIP | 80.4 | 82.9 | 93.2 | 78.5 | 64.1 | 47.9 | 10.9 | 14.1 |
| dino.txt（DINOv2） | 81.6 | 83.2 | 88.8 | 74.5 | 62.5 | 45.0 | 19.2 | 27.4 |
| SigLIP 2 | 83.1 | 84.3 | **95.7** | 84.4 | 71.4 | 55.3 | 10.8 | 16.3 |
| PE | **83.5** | **89.0** | 95.2 | **84.7** | **75.9** | **57.1** | 17.6 | 21.4 |
| **DINOv3 dino.txt** | 82.3 | 85.4 | 93.0 | 80.5 | 63.7 | 45.6 | **24.7** | **36.9** |

全域對齊略遜 SigLIP 2 與 PE，但 **開放詞彙分割（dense 對齊）大幅領先**。

---

## 8. 衛星影像上的 DINOv3

- 用 **SAT-493M**（4.93 億張 Maxar RGB 正射影像，0.6 m 解析度，512×512）訓練衛星版 7B，超參數與網路版相同（只改 RGB 正規化與訓練長度）：100k 初始預訓練 → 10k Gram 正則 → 8k 高解析度微調，再蒸餾成 ViT-L。

![Fig.18 遙測應用](figs/DINOv3/fig18.png)

*圖 18：單一 DINOv3 模型在遙測上的多種應用：PCA 細節比 DINOv2 更細緻；分割只用 GEO-Bench chesapeake 標籤；樹冠高度 decoder 以 RGB+紅外線訓練、RGB 推論。（圖上方為 Geo-Bench 比較表。）*

- **樹冠高度估計**：衛星 7B 在 SatLidar1M val / test、Open-Canopy 上把 MAE 從 2.4 → 2.2、3.4 → 3.2、2.42 → 2.02；蒸餾的 ViT-L 衛星模型與 7B 相當，在 Neon 上甚至更好（MAE 2.4）。網路版也不錯但不如衛星版 → **物理度量型任務** 受益於領域特定預訓練。
- **與地球觀測 SOTA 比較**：凍結的衛星版與網路版在 15 個分類、分割、水平物體偵測任務中的 **12 個** 創新紀錄；只用 RGB 就勝過使用 6+ 波段的 Prithvi-v2、DOFA。網路版在 LoveDA、DIOR 等 **語意型** 任務上反而最佳。
- **結論**：領域特定預訓練對度量任務（如深度、樹冠高度）有利；通用網路版在語意型地理任務上表現出色——兩者互補。

---

## 9. 環境影響

- 以 PUE 1.1、碳強度 0.385 kg CO₂eq/kWh 估算；訓練一個 DINOv3 7B 約 **47 MWh**（約等於電動車行駛 24 萬公里）。
- 整個專案約 **900 萬 GPU 小時**，約 **2600 tCO₂eq**（約等於一天內巴黎–紐約來回航班的一半）。

## 10. 結論

DINOv3 透過擴展資料與模型規模、細心的資料準備與優化，展現自監督學習擺脫人工標註的潛力；**Gram anchoring** 有效緩解長時間訓練中 dense 特徵圖的劣化；搭配高解析度後訓練與蒸餾，在 **不微調影像 encoder** 的情況下於廣泛視覺任務達到 SOTA，並提供適用於不同資源限制與部署情境的模型家族。

---

## 附錄重點

![Fig.20 高範數離群值](figs/DINOv3/fig20.png)

*圖 20（附錄 A）：緩解高範數 patch 離群值的策略比較（7B、150k 迭代）：不處理 ∅（IN1k 86.4 / ADE20k 53.2）、4 個 register tokens（86.6 / 53.0）、attention bias（86.5 / 52.7）、value gating（86.3 / 52.2）。DINOv3 採用 4 個 registers。附錄 A.2 另描述 7B 訓練中出現的「特徵維度離群值」（少數通道數值極大，隨深度與訓練增加）。*

![Fig.21 中間層特徵](figs/DINOv3/fig21.png)

*圖 21：使用 DINOv3 7B 中間層特徵在五個基準上的表現（分類、分割、深度、追蹤、3D 對應）。分類與分割表現隨層數平滑上升；**深度、追蹤、3D 對應約在第 32 層（共 40 層）達到峰值** → 幾何相關任務用較早的層可能更好，但中間層只比最後一層略好，最後一層仍是好的預設。下游系統（偵測、分割、深度）實際上取第 [10, 20, 30, 40] 層的特徵。*

---

## 個人筆記

- **與本資料夾其他論文的關係**：
  - **LaWAM** 用「蒸餾版 DINOv3 ViT-B/16」作為 LaWM 的特徵空間；**LiLa-WAM** 用凍結的 DINOv3 **ViT-L/16** 並取 **第 17、21 層**——這正好呼應圖 21：中間層對幾何/局部任務更好。LiLa-WAM 的消融（第 24 層 48.0 → 第 17 層 67.2）可視為在機器人控制上的再次驗證。
  - **LeWorldModel** 走相反路線：不用 DINO，從頭學 encoder 並用 SIGReg 防崩塌；DINO-WM（LeWM 的基線）則凍結 DINOv2。
  - 這些世界模型都把 DINO 特徵當作「預測未來」的目標空間 → DINOv3 的 **dense 特徵一致性與跨解析度穩定性** 對它們是關鍵前提。
- **Gram anchoring 的直覺**：約束的是「patch 之間的相似度結構」而非特徵值本身——和 LeWM 的 SIGReg（約束嵌入的 **分佈形狀**）在精神上相近：都是不直接綁死特徵、而是約束某種統計結構來避免退化。
- **對機器人專題的實用資訊**：ViT-S+（29M）/ ViT-B（86M）是單卡可用的選擇；DINOv3 有良好的 sim-to-real 能力（Depth Anything 實驗），對在模擬中訓練、真實部署的策略特別重要。
