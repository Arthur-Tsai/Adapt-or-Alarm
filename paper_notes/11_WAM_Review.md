# World Action Models 綜述：具身 AI 的下一個前沿

> **原標題**：World Action Models: The Next Frontier in Embodied AI
> **作者**：Siyin Wang\*‡, Junhao Shi\*, Zhaoyang Fu\*, Xinzhe He\*, Feihong Liu\*, Chenchen Yang, Yikang Zhou, Zhaoye Fei, Jingjing Gong, Jinlan Fu, Mike Zheng Shou, Xuanjing Huang, Xipeng Qiu, Yu-Gang Jiang†
> **單位**：復旦大學、上海創智學院（Shanghai Innovation Institute）、新加坡國立大學
> **來源**：arXiv:2605.12090v1 [cs.RO]，2026/05/12（正文 44 頁 + 參考文獻約 360 篇）
> **資源**：[Awesome-WAM 首頁](https://openmoss.github.io/Awesome-WAM)｜[GitHub](https://github.com/OpenMOSS/Awesome-WAM)
> **類型**：綜述（Survey）

---

## 一句話總結

VLA 只學「觀測 → 動作」的反應式映射，沒有建模「世界在介入下會怎麼變」。本文把**同時建模未來狀態與動作的聯合分布 $p(o', a \mid o, l)$** 的具身基礎模型定名為 **World Action Model（WAM）**，並把現有方法分成 **Cascaded WAM**（先預測未來、再解碼動作）與 **Joint WAM**（單一模型同時產生未來與動作）兩大類，另外整理訓練資料、評測協定與七個開放問題。

---

## 摘要（翻譯）

視覺-語言-動作（VLA）模型在具身策略學習上展現了很強的語意泛化能力，但它們學的是反應式的觀測到動作映射，沒有明確建模物理世界在介入下如何演變。越來越多的研究把世界模型（環境動態的預測模型）整合進動作生成流程來彌補這個缺口。作者將這個新興範式命名為 **World Action Models（WAMs）**：一種把預測性狀態建模與動作生成統一起來的具身基礎模型，目標是建模未來狀態與動作的聯合分布，而不只是動作。

然而目前文獻在架構、學習目標與應用場景上相當零散，缺乏統一的概念框架。本文：(1) 形式化定義 WAM 並與相關概念區分；(2) 回顧促成這個範式的 VLA 與世界模型研究；(3) 提出 **Cascaded / Joint WAM** 的分類，並依生成模態、條件機制、動作解碼策略再細分；(4) 系統分析資料生態：機器人遙操作、可攜式人類示範（UMI）、模擬、網路規模第一人稱影片；(5) 整理以 **視覺保真度、物理常識、動作合理性** 為主軸的評測協定；(6) 指出開放挑戰與未來機會。

![Fig.1 WAM 發展時間軸與分類樹](figs/WAMReview/fig1.png)

*圖 1：WAM 代表作的時間演進與分類。左支為 Joint WAM，分成 Autoregressive 與 Diffusion-based，後者再分 Unified Stream 與 Multi-Stream；右支為 Cascaded WAM，分成 Explicit 與 Implicit。作者強調這些是並行的探索方向，不是依序取代。*

---

## 1. 定義與形式化（Sec. 2）

### 1.1 三種基本範式

令 $o$ 為當前觀測（影像、本體感知等）、$l$ 為語言指令、$a$ 為動作、$o'$ 為下一時刻觀測。

| 範式 | 建模目標 | 訓練損失 |
|---|---|---|
| **VLA** | 觀測 + 語言 → 動作 | $\mathcal{L}_{\text{VLA}} = \mathbb{E}\left[-\log p(a \mid o, l)\right]$ |
| **World Model (WM)** | 觀測 + 動作 → 下一觀測（前向動態） | $\mathcal{L}_{\text{WM}} = \mathbb{E}\left[-\log p(o' \mid o, a)\right]$ |
| **WAM** | 觀測 + 語言 → 下一觀測 **與** 動作 | $\mathcal{L}_{\text{WAM}} = \mathbb{E}\left[-\log p(o', a \mid o, l)\right]$ |

**WAM 必須同時滿足兩個條件**：

1. **前向預測建模（Forward Predictive Modeling）**：必須產生或使用可量化的未來狀態表徵 $o'$，可以是顯式的（像素影格、稠密光流），也可以是隱式的（具物理意義的潛空間）。
2. **耦合的動作生成（Coupled Action Generation）**：動作 $a$ 必須與預期的未來狀態 $o'$ 對齊，可以是聯合機率輸出，也可以是在 cascaded 或統一潛空間架構中的策略條件化。

**兩種分解方式**（貫穿全文的分類主軸）：

- **Cascaded WAM**：$p(o', a \mid o, l) = p(a \mid o', o, l)\; p(o' \mid o, l)$，先合成未來，再推導動作。
- **Joint WAM**：直接建模 $p(o', a \mid o, l)$，狀態預測與動作生成在共享表徵空間中共同最佳化。

![Fig.3 WAM 概念定義與比較](figs/WAMReview/fig3.png)

*圖 3：左：VLA、WAM、WM 的輸入輸出比較，WAM 同時輸出下一觀測與動作。右：WAM（= AWM）是最大的集合，VAM 是其子集，Video Policy 與 WAM 部分重疊。*

### 1.2 WAM 和相關概念的區別

| 概念 | 與 WAM 的關係 |
|---|---|
| **Video Action Model (VAM)** | 專門把動作與「影片合成」對齊。WAM 是**與模態無關的超集**：影片只是建模世界的其中一種代理，也可以預測單張影像、點雲、觸覺/力覺等。 |
| **Video Policy** | 由「結構血統」定義：用影片生成骨幹（如 Video DiT）抽時空特徵。兩點差異：(1) WAM 不限骨幹；(2) 如果只是繼承影片模型的表徵直接做 $p(a \mid o)$，就只算 video policy。WAM 要求**明確的預測承諾**：訓練時必須有世界建模目標監督 $o'$。 |
| **Action World Model (AWM)** | 功能上等同 WAM。改名是為了強調定位：AWM 的主詞是「World Model」（加強版模擬器），WAM 則把系統定位成**一種 Agent**，世界與動作同等重要，是 VLA 的直接後繼者。 |

> 💡 **判斷重點**：是否算 WAM，關鍵在於**訓練時有沒有以 $o'$ 為監督目標**，而不是有沒有用影片骨幹。所以 FLARE、Fast-WAM 這類「推論時丟掉未來預測」的方法仍然算 WAM。

---

## 2. 背景：VLA 與世界模型（Sec. 3）

![Fig.2 WAM 研究地圖](figs/WAMReview/fig2.png)

*圖 2：本綜述的完整分類地圖，涵蓋背景、架構、訓練資料、評測四個面向。*

### 2.1 VLA 的演進

1. **早期語言條件策略**：視覺與語言的三種融合方式：FiLM 特徵調變（BC-Z、RT-1）、cross-attention、直接串接。引入 Action Chunking、Temporal Ensembling 讓動作更平滑。
2. **LLM 時代**：繼承 LVLM 權重（RT-2、OpenVLA），兩種動作頭：
   - **自回歸 tokenization**：把動作當離散語言 token。
   - **Diffusion 合成**：在 VLM 後接 action expert，輸出連續、多峰的動作分布（π0 系列）。
3. **多模態物理互動**：加入 3D、深度、力覺/觸覺。

**問題**：這些模型本質上仍是反應式映射，沒有捕捉世界動態，因此操作泛化能力有限。

### 2.2 世界模型的分類

**(a) 動作條件世界模型** $P(o' \mid o, a)$

- **顯式（像素層級）**：
  - 早期：ACVP、CDNA（預測像素位移分布）、Deep Visual Foresight、SV2P（隨機潛變數）、MCnet（運動/內容分離）。
  - **自回歸影片 WM**：iVideoGPT、Genie（用 latent action model 從無標註影片推動作，可用網路影片訓練）。缺點是誤差累積、難以建模多峰分布。
  - **Diffusion 影片 WM**：Diffusion World Model 等。長時一致性較好，但計算昂貴。
- **隱式（潛空間動態）**：
  - **RSSM**：World Models (Ha & Schmidhuber) → PlaNet → Plan2Explore → Dreamer 系列。
  - **TSSM**：TransDreamer，用 Transformer 取代 RNN。
  - **預測式表徵學習（JEPA）**：I-JEPA → MC-JEPA → V-JEPA 2 → **LeWorldModel**（單一 SIGReg 正則項，端到端從像素穩定訓練）。

**(b) 語言條件世界模型** $P(o' \mid o, l)$

GAN（MoCoGAN、TGAN、DVD-GAN）→ U-Net 擴散（VDM、AnimateDiff）→ ViT/DiT（Sora、Latte）→ 潛空間擴散（LDM、VideoGPT）→ 大型影片基礎模型：Wan（DiT + Flow Matching，開源），閉源的 Sora 2、Kling 3、Veo 3、Gen-4、Pika 2.2。

**(c) 具身世界模型**

- 從人類/無標註影片學物理：Genie、SWIM（從人類影片抽抓取點）、DreamDojo（連續 latent action）、DexWM（3D 手部關鍵點）。
- 提升品質：RoboDreamer（組合式語言）、IRASim（逐幀動作條件）、MiLA（多視角、長時程）、Ctrl-World（多相機 token 串接）、RoboScape（關鍵點動態 + RGB/深度雙分支）、WoW（VLM critic + Flow-Mask IDM）。
- 拓展模態：VT-WM（觸覺）、PointWorld（3D point flow）。

### 2.3 把世界模型當作 VLA 的「外部工具」

![Fig.4 世界模型如何輔助 VLA](figs/WAMReview/fig4.png)

*圖 4：世界模型輔助 VLA 的四種方式：(a) 模仿學習：生成或篩選軌跡；(b) 強化學習：在想像中互動；(c) 獎勵建模；(d) 策略評測：作為資料驅動模擬器。*

| 用途 | 代表作 | 重點 |
|---|---|---|
| **模仿學習資料擴增** | DREMA、Ctrl-World、RoboScape | Ctrl-World 用想像中的成功軌跡 SFT，讓 π0.5-DROID 成功率 **+44.7%** |
| **RL 替代環境** | Dreamer 系列、World-Env、WMPO、WoVR、VLA-RFT、World4RL… | 在 WM 中做 imagined rollout |
| **獎勵建模** | VIPER、Diffusion Reward、GenReward、**SRPO**（V-JEPA 2 潛空間的進度獎勵）、RoboScape-R | 從生成模型或潛空間推出密集獎勵 |
| **策略評測** | Ctrl-World、Veo Robotics（含 OOD 場景合成、紅隊測試）、Interactive World Simulator、WorldEval、WorldGym | 可重現、安全、縮小 sim-to-real gap |

> **轉折點**：Sec. 3 的 WM 都是策略的**外部**工具（離線監督者）；Sec. 4 的 WAM 則把 WM 變成策略**內部**的預測核心。

---

## 3. 架構分類（Sec. 4）⭐ 核心

```
WAM
├── Cascaded WAM（兩階段、分開訓練）
│   ├── Explicit（像素空間計畫）
│   │   ├── Learned Action Extraction（IDM / VLA 解碼）
│   │   └── Geometric Action Extraction（光流 / 位姿追蹤）
│   └── Implicit（潛空間計畫）
└── Joint WAM（單一模型、聯合訓練）
    ├── Autoregressive
    │   ├── Explicit Decoupled Representation
    │   ├── Unified Discrete Representation
    │   └── Predictive Latent Representation
    └── Diffusion-based
        ├── Unified Stream（單一 DiT）
        │   ├── Explicit Future Prediction
        │   └── Implicit Future Prediction
        └── Multi-Stream（多分支）
            ├── Cross-Attention Coupled
            ├── Hidden-State Coupled
            └── Shared Representation
```

### 3.1 Cascaded WAM

**流程**：世界模型先合成「視覺計畫」，再由另一個動作模型解碼成可執行指令。
**優點**：歸納偏置清楚：世界模型不用管運動學，動作模型不用做長時程場景預測。
**缺點**：兩階段之間的耦合影響所有設計決策，誤差會從第一階段傳到第二階段。

![Fig.5 Cascaded WAM 結構](figs/WAMReview/fig5.png)

*圖 5：Cascaded WAM 的三種結構。1(a) 影片生成 RGB 未來，再用學習式 IDM 推動作；1(b) 用幾何方法從生成影片抽出動作/軌跡；2(a) 中間載體改為潛空間表徵，而非 RGB 影格。*

#### (1) Explicit：像素空間計畫

**Learned Action Extraction**

| 方法 | 關鍵想法 |
|---|---|
| **UniPi** | 奠基藍圖：文字條件影片 U-Net 擴散 + CNN IDM。單次長時程生成會出現語意漂移 |
| **VLP** | 加入 VLM 做階層式子動作與樹搜尋價值評分，限制每段的誤差累積 |
| **RoboEnvision** | 非自回歸：VLM 拆子任務 → 生成關鍵幀 → 內插出完整影片 |
| **This&That** | 用指示代名詞（「這個」「那個」）+ 手勢座標消除語言歧義 |
| **Say, Dream & Act** | 對抗式蒸餾減少去噪步數；與幀率無關的預測 |
| **TesserAct** | 預測 RGB + 深度 + 表面法向（RGB-DN），加入幾何約束 |
| **MVISTA-4D** | 軌跡層級潛空間最佳化 + 殘差 IDM，緩解逐步 IDM 的病態問題 |
| **Vidar** | 把人類操作影片轉成機器人影片；masked IDM 聚焦互動區域 |
| **Gen2Act** | zero-shot 用 VideoPoet 生成**人類**操作影片，再用閉環策略執行 |
| **Veo-Act** | 閘控機制：Veo-3 影片 + IDM 負責粗略移動，偵測到即將接觸時切換給 VLA（π0.5） |
| **VAG** | 影片 U-Net 的中間特徵條件化 1D U-Net 動作解碼器 |
| **π0.7** | 第二階段用**預訓練 VLA** 取代 IDM：BAGEL 生成多視角子目標影像放進 VLA context，達到 zero-shot 跨具身 |

**Geometric Action Extraction**（把逆動力學學習問題改成可解析的幾何問題）

- **光流路線**：AVDC（生成影片 → 光流 → 解析 SE(3)，不需動作標註）、Im2Flow2Act（在潛空間生成光流）、3DFlowAction（3D 光流）、NovaFlow / Dream2Flow（零訓練：預訓練影片模型 + 深度估計 + 點追蹤）。
- **位姿追蹤路線**：Dreamitate（以工具為媒介，MegaPose 追 6-DoF）、4DGen（多視角 RGB-D + 4D 點圖）、RIGVid（FoundationPose 追物體，VLM 篩影片品質）、LVP（從生成影片重建 3D 手部姿態，Diffusion Forcing）。

#### (2) Implicit：潛空間計畫

**動機**：像素合成是即時部署的主要瓶頸，而擴散過程中的潛表徵**已經包含規劃所需的動態資訊**，不必解碼回像素。

| 方法 | 關鍵想法 |
|---|---|
| **VPP** | VAE 編碼 + **單步**預測未來潛序列 + 輕量策略，首次達到即時控制速度 |
| **VILP** | 雙視角潛空間影片規劃 |
| **S-VAM** | 自蒸餾：多步 SVD 當老師，把迭代生成壓成單次前向 |
| **Video Policy** | 凍結影片 U-Net，另訓練 action U-Net 吃中間特徵，開啟**特徵層級條件化** |
| **ARDuP** | 用 Co-Tracker + SAM 產生主動區域，引導影片生成聚焦任務相關區域 |
| **mimic-video** | Flow matching + **部分去噪**：在 ODE 中途抽特徵 |
| **MWM** | 預測未來**語意遮罩**潛表徵，過濾光照等干擾，視覺偏移下更穩健 |
| **OmniVTA** | 視覺 + 觸覺雙流 DiT，差分編碼器比較預測與當前接觸狀態 |
| **LAPA** | VQ-VAE latent action 從無標註影片預訓練，只需少量真實動作標註 |
| **villa-X** | 加入本體感知前向動態模型（proprio-FDM）+ latent/robot 雙 action expert |

<details>
<summary>📋 Table 1：Cascaded WAM 方法比較（點擊展開）</summary>

| 方法 | 中間表徵 | Stage-1 骨幹 | Stage-2 模型 | 需動作標註 | Zero-shot | 評測 |
|---|---|---|---|---|---|---|
| **像素空間：學習式動作抽取** |||||||
| UniPi | RGB | Video U-Net | 輕量 IDM (CNN+MLP) | ✓ | × | Sim: PDSketch, CLIPort / Real: WidowX |
| VLP | RGB | Video U-Net + PaLM-E 12B | LAVA | ✓ | × | Language Table, ALOHA |
| RoboEnvision | RGB | OpenSora (DiT) | OpenSora DiT | ✓ | × | LanguageTable, LHMM |
| This&That | RGB | U-Net | 閉環神經策略 | ✓ | × | IsaacGym |
| Say, Dream & Act | RGB | Cosmos-Predict2 | ACT + Qwen2.5 | ✓ | × | LIBERO / Franka |
| TesserAct | RGB-DN | CogVideoX | PointNet++, MLP | ✓ | × | RLBench |
| MVISTA-4D | RGB-D | WAN2.2 TI2V | PointNet | ✓ | × | RLBench, RoboTwin2 / Piper |
| Vidar | RGB | Wan2.2 / Vidu 2.0 | Masked IDM | ✓ | × | RoboTwin 2.0 / Aloha |
| Gen2Act | RGB | VideoPoet | 閉環神經策略 | ✓ | × | 行動操作機器人 |
| Veo-Act | RGB | Veo-3 | 多頭 IDM + π0.5 | ✓ | × | IsaacLab / 7-DoF + 靈巧手 |
| VAG | RGB | Cosmos-Predict2 | 1D U-Net | ✓ | × | LIBERO / AgiBot G1 |
| π0.7 | RGB | BAGEL | VLA | ✓ | × | 多種實機 |
| **像素空間：幾何抽取** |||||||
| AVDC | RGB → 光流 | U-Net | 現成幾何流程（免學習） | × | × | Meta-World, iTHOR / Panda |
| Im2Flow2Act | 光流 | AnimateDiff + SD | 光流條件 IL 策略 | ✓ | × | UR5e |
| 3DFlowAction | 3D 光流 | AnimateDiff + SD | 光流約束最佳化 | × | × | Franka, XTrainer |
| NovaFlow | 光流 | Wan 2.1 | 光流執行器 | × | ✓ | Panda, Spot |
| Dream2Flow | 光流 | 現成 I2V | CoTrackerV3 + 軌跡最佳化/RL | × | ✓ | OmniGibson / Franka, Spot, GR1 |
| Dreamitate | RGB | U-Net | MegaPose | × | × | xArm7, UR5 |
| 4DGen | RGB-D + 4D 點圖 | U-Net | FoundationPose + SAM2 | × | × | 雙 Panda |
| RIGVid | RGB | Kling v1.6 | GPT-4o + FoundationPose 等 | × | ✓ | xArm7, Aloha |
| LVP | RGB | WAN 2.1 I2V 14B | HaMeR, MegaSAM, cuRobo | × | ✓ | Franka, Unitree G1 |
| **潛空間（Implicit）** |||||||
| Video Policy | 潛特徵 | U-Net | Action U-Net | ✓ | × | RoboCasa, Libero10 |
| ARDuP | 潛影片 + 主動區域 | U-Net | 輕量 CNN | ✓ | × | CLIPort / WidowX |
| mimic-video | 潛影片 | Cosmos-Predict2 | Action Decoder DiT | ✓ | × | SIMPLER, LIBERO / 雙 Panda + 靈巧手 |
| VPP | 潛影片 | SVD | VideoFormer + DiT Policy | ✓ | × | CALVIN, MetaWorld |
| VILP | 潛影片 | U-Net + 3D conv | CNN + MLP | ✓ | × | Panda |
| LAPA | 離散 latent action | C-ViViT | LWM-Chat-1M | ✓ | × | Language Table, SIMPLER |
| villa-X | 離散 latent action | ST-Transformer + proprio FDM | PaliGemma | ✓ | × | SIMPLER, LIBERO |
| S-VAM | 潛特徵 | SVD | Uni-Perceiver | ✓ | × | CALVIN, MetaWorld |
| OmniVTA | 觸覺潛特徵 | 雙流 DiT | Diffusion Policy + MLP | ✓ | × | xArm + 觸覺 |
| MWM | 潛特徵 | DiT | Diffusion Policy | ✓ | × | LIBERO, RLBench / Franka |

**觀察**：需要零訓練、zero-shot 的方法幾乎都走**幾何抽取**路線，因為不需學 IDM。

</details>

### 3.2 Joint WAM

**定義**：未來世界狀態與動作在單一模型內預測，兩者都是訓練時的聯合監督目標。核心設計問題是**世界與動作在共享系統裡怎麼耦合**。

#### (1) 自回歸生成（Autoregressive）

把世界與動作變數序列化成 token，從左到右因果解碼。
**主要張力**：(a) 早期視覺幻覺會一路傳到後續動作的**災難性誤差傳播**；(b) 序列解碼的計算瓶頸與即時控制的低延遲需求互相衝突。

| 子類 | 代表作 | 說明 |
|---|---|---|
| **Explicit Decoupled Representation**（模態保持異質，分開輸出頭） | **GR-1**（195M）、**GR-MG**、**GR-2**（30–719M） | GR-1：影片重建預訓練後用雙頭同時輸出未來 patch 與連續動作，影片預測可視為動作的**正則化**。GR-MG：加 `[PROG]` token + 擴散生成的目標影像。GR-2：VQGAN 離散視覺 + CVAE 動作 chunk。缺點：多分支延遲高、跨模態 grounding 淺 |
| **Unified Discrete Representation**（全部量化進同一詞表，同一預測頭） | **CoT-VLA**（7B）、**WorldVLA**（7B）、**RynnVLA-002**（5B）、**F1**（4.2B） | CoT-VLA：先因果注意力生成視覺 CoT，再改用全注意力輸出動作。WorldVLA：修改 causal mask，禁止同一 chunk 內動作互相注意。RynnVLA-002：加連續動作頭。F1：Mixture-of-Transformer，動作 expert 從生成的視覺預見推動作（等於 foresight 引導的 IDM） |
| **Predictive Latent Representation**（在連續潛空間自回歸） | **VLA-JEPA**（2B，Qwen3-VL-2B） | 避免「像素匹配捷徑」，也就是模型把容量花在重建背景。未來影格只當作 frozen target network 的監督目標，結構上無資訊洩漏；再透過 embodied action token 條件化 flow-matching 頭 |

#### (2) 擴散式生成（Diffusion-based）⭐ 目前最大宗

用擴散或 flow matching 在多步時程上**同時**生成未來狀態與動作序列，突破自回歸的序列瓶頸。

![Fig.6 Diffusion-based Joint WAM 架構](figs/WAMReview/fig6.png)

*圖 6：擴散式 Joint WAM 的主要架構。1(a) Unified Stream：單一 DiT 同時處理世界與動作；2(a) Cross-Attention 耦合：Video DiT 與 Action DiT 透過交叉注意力互動；2(b) Hidden-State 耦合：Video DiT 的中間隱狀態條件化 Action DiT；2(c) Shared Representation：先用統一 encoder 融合，再各自解碼。*

**A. Unified Stream（單一 DiT）**

*Explicit Future Prediction*：未來影格或其潛表徵是直接的預測目標。

| 方法 | 關鍵想法 |
|---|---|
| **PAD** | 從頭訓練，RGB + 位姿 + 深度聯合去噪；action padding 讓無動作網路影片也能共訓。消融顯示**拿掉未來影像預測或影片共訓都會讓控制變差** |
| **VideoVLA**（5B） | 直接用 CogVideoX-5B，未來影片潛表徵 + 7-DoF 動作 chunk 聯合去噪 |
| **UWM** | 世界與動作**各自獨立的噪聲水平**。推論時調整兩邊噪聲，同一模型就能切換成策略、前向動態、逆動態或純影片生成；無動作資料只要把動作端設為全噪聲 |
| **Cosmos Policy**（2B） | **latent frame injection**：本體感知、動作、未來狀態、價值函數都編成 latent frame 插入序列。一個 checkpoint 同時是策略、世界模型和價值函數，可做 best-of-N 規劃 |
| **DreamZero**（14B，Wan2.1） | 每個 chunk 執行後用真實觀測取代想像影格（KV-cache 替換），避免漂移；搭配非同步執行、DiT cache、量化、CUDA graph |
| **GigaWorld-Policy**（5B） | 動作只注意歷史與當前觀測，**推論時不必生成未來影片** |
| **X-WAM**（5B） | 複製最後幾個 DiT block 當深度分支，做 RGB-D 聯合建模；非同步噪聲採樣 |
| **UD-VLA**（8B，Emu3） | 離散擴散：mask-and-predict |

*Implicit Future Prediction*：不生成未來影格，而是把內部 token 對齊到未來觀測的嵌入。

| 方法 | 關鍵想法 |
|---|---|
| **FLARE** | 在動作 token 序列後接可學習的 **future tokens**，中間層經 MLP 投影後對齊凍結 teacher encoder 的未來觀測嵌入。無動作影片也能只用對齊損失訓練 |
| **FRAPPE**（1B，RDT） | 後訓練配方：多個對齊 expert（Mixture-of-Prefix-and-LoRA），各對齊不同 teacher 表徵，再用 router 聚合 |

**B. Multi-Stream（多分支）**

*Cross-Attention 耦合*：Video DiT 與 Action DiT 結構獨立，透過注意力反覆交換資訊。

| 方法 | 關鍵想法 |
|---|---|
| **CoVAR** | Bridge Attention：串接 → 聯合注意 → 再拆回兩流 |
| **LDA-1B**（1.6B） | 共享 MM-DiT 注意力；在 **DINO 潛空間**預測未來；依資料品質分層監督（高品質→策略 + 動態；低品質→動態；無動作影片→只做預測） |
| **DUST** | 世界與動作用**獨立噪聲 timestep**、分開的 flow-matching loss、非同步採樣 |
| **LingBot-VA**（5.3B） | MoT + 交錯的影片/動作自回歸序列 + 累積 KV-cache；非同步預測與執行 |
| **DexWorldModel** | 用雙狀態 **TTT 記憶**取代持續增長的 KV-cache；世界表徵改用 **DINOv3** 語意特徵 |
| **AIM** | intent-causal mask：動作不能直接看未來 RGB，只能透過預測的**價值圖**（接觸/放置區域） |
| **Being-H0.7** | 訓練時世界分支蒸餾進 latent queries，**推論時丟掉世界分支** |
| **Motus**（8B） | 加入 VLM 語意 expert，三模態聯合注意力；UniDiffuser 式排程器，每個模態獨立噪聲 |
| **MotuBrain** | 文字 token 直接參與注意力；只在中間層做全聯合注意力（H-bridge）；多視角 3D RoPE |
| **AdaWorldPolicy**（2.8B） | 第三個 expert 是**力預測器**；部署時用想像與實際觀測/力讀數的差異做 LoRA 線上自適應 |

*Hidden-State 耦合*：世界分支產生的中間表徵單向傳給動作分支。

| 方法 | 關鍵想法 |
|---|---|
| **DiT4DiT** | hook 在固定的抽取 timestep 攔截 Video DiT 隱狀態 → cross-attn 給 Action DiT；tri-timestep 設計；推論只需一次抽取 |
| **Fast-WAM**（6B） | 訓練時保留未來影片 flow-matching 目標，並用 mask 防止動作看未來；**推論時完全移除未來影片分支**，Video DiT 只做一次前向 |
| **WAV**（2.2B） | 在潛空間未來與動作之間加入**軌跡價值分支**；推論時用高分樣本迭代更新噪聲分布，達成隱式規劃 |
| **Act2Goal**（1.76B） | 目標影像條件化；**Multi-Scale Temporal Hashing**：近端密集、遠端對數稀疏；HER 式目標重標 + LoRA 線上改進 |

*Shared Representation*：先融合到共同潛空間，延後到解碼階段才分模態。

| 方法 | 關鍵想法 |
|---|---|
| **UVA**（0.5B） | 共享 Transformer + 影片/動作兩個輕量擴散頭；**推論時可跳過影片解碼**；透過 masking 切換成策略、影片模型、前向或逆動態模型 |
| **PhysGen**（0.73B，NOVA） | 連續自回歸；frame/action token 組成 physical tokens；Lookahead Multi-Token Prediction |

<details>
<summary>📋 Table 2 + 3：Joint WAM 規模與評測總覽（點擊展開）</summary>

| 模型 | 參數 | 骨幹 | 輸出 | 評測 |
|---|---|---|---|---|
| **自回歸** |||||
| GR-1 | 195M | GPT-style | 未來 patch + 連續動作 | CALVIN / Kinova |
| GR-2 | 30–719M | GPT-style | 未來 VQ + 連續動作 | CALVIN / Kinova |
| CoT-VLA | 7B | VILA-U | 未來視覺 token + 離散動作 | LIBERO, Bridge-V2 |
| WorldVLA | 7B | Chameleon | 未來 VQ + 離散動作 | LIBERO |
| RynnVLA-002 | 5B | Chameleon + Action Head | 未來 VQ + 連續動作 | LIBERO / SO100 |
| F1 | 4.2B | MoT | 未來 VQ + 連續動作 | LIBERO, SimplerEnv |
| VLA-JEPA | 2B | Qwen3-VL-2B | 未來潛表徵 + 連續動作 | LIBERO, SimplerEnv, LIBERO-Plus |
| **擴散：Unified Stream** |||||
| VideoVLA | 5B | CogVideoX-5B | 未來影片潛表徵 + 動作 | SIMPLER |
| DreamZero | 14B | Wan2.1-I2V-14B | 未來影格 + 動作 | PolaRiS, GenieSim3.0 |
| Cosmos Policy | 2B | Cosmos-Predict2-2B | 未來潛表徵 + 動作 + 價值 | LIBERO, RoboCasa / ALOHA |
| GigaWorld-Policy | 5B | Wan2.2-5B | 未來潛表徵 + 動作 | RoboTwin 2.0 |
| X-WAM | 5B | Wan2.2-TI2V-5B | 未來 RGB-D + 動作 | RoboCasa, RoboTwin 2.0 |
| FRAPPE | 1B | RDT-1B | 未來表徵 + 動作 | RoboTwin 2.0 |
| **擴散：Multi-Stream** |||||
| LDA-1B | 1.6B | Qwen3-VL-4B + DINOv3-ViT-S | 未來觀測 + 動作 | RoboCasa-GR1 |
| LingBot-VA | 5.3B | Wan2.2-5B | 未來潛表徵 + 動作 | RoboTwin 2.0, LIBERO |
| DexWorldModel | — | DINOv3 + Wan2.2-5B | 未來潛特徵 + 動作 | RoboTwin |
| Motus | 8B | Wan2.2-2B + Qwen3-VL-2B | 未來潛表徵 + 動作 | RoboTwin 2.0, LIBERO-Long |
| AdaWorldPolicy | 2.8B | Cosmos-Predict2 | 未來影格 + 動作 + 力 | LIBERO-10, CALVIN |
| UD-VLA | 8B | Emu3 | 未來視覺 token + 離散動作 | CALVIN, LIBERO, SimplerEnv |
| Fast-WAM | 6B | Wan2.2-5B | 潛世界特徵 + 動作 | RoboTwin 2.0, LIBERO |
| WAV | 2.2B | Genie Envisioner | 未來軌跡 + 價值 + 動作 | LIBERO |
| Act2Goal | 1.76B | Genie Envisioner | 未來潛表徵 + 動作 | RoboTwin 2.0 |
| UVA | 0.5B | Shared Transformer | 未來影像潛表徵 + 動作 | PushT, LIBERO-10 |
| PhysGen | 0.73B | NOVA | 未來影格 + 動作 | LIBERO, ManiSkill |

**觀察**：Joint WAM 大量建立在**預訓練影片生成模型**（Wan 2.x、Cosmos-Predict2、CogVideoX）上，規模多在 2–14B；LIBERO 與 RoboTwin 2.0 是最常用的模擬評測。

</details>

### 3.3 架構設計的幾條主線（個人整理）

| 設計問題 | 觀察到的趨勢 |
|---|---|
| **預測什麼？** | RGB 影格 → 潛影片 → DINO/DINOv3 語意特徵（LDA-1B、DexWorldModel）→ JEPA 潛表徵（VLA-JEPA）；也有加深度、法向、遮罩、觸覺、力 |
| **推論時要不要生成未來？** | 越來越多方法**只在訓練時**用未來預測當輔助監督，推論時丟掉（FLARE、Fast-WAM、GigaWorld-Policy、Being-H0.7、UVA） |
| **世界與動作的噪聲排程** | 從共享噪聲走向**解耦／非同步噪聲**（UWM、DUST、Motus、X-WAM），一個模型可切換多種功能 |
| **閉環漂移** | 用真實觀測取代想像影格（DreamZero、LingBot-VA） |
| **長時程記憶** | KV-cache → TTT 記憶（DexWorldModel）、多尺度時間雜湊（Act2Goal） |
| **額外 expert** | 語意（Motus）、力（AdaWorldPolicy）、價值（Cosmos Policy、WAV、AIM） |

---

## 4. 訓練資料（Sec. 5）

![Fig.7 WAM 資料版圖](figs/WAMReview/fig7.png)

*圖 7：四類資料在「轉移難度」（Y 軸，越上越容易對應到機器人）與「擴展難度」（X 軸，越右越便宜可擴展）上的權衡。*

**WAM 的資料優勢**：VLA 需要成對的 $(o_t, a_t)$；純世界模型只需 $(o_t, o_{t+1})$ 但缺乏控制 grounding。WAM 可以**同時吃** $(o_t, a_t, o_{t+1})$ 三元組和大量無動作影片，所以資料策略的重點是「**混合**」嚴格耦合的示範與不受限的觀測。

| 資料類型 | 特點 | 代表資料集 | 對 WAM 的價值 |
|---|---|---|---|
| **機器人遙操作** | 品質最高、設置複雜、昂貴 | QT-Opt、RT-1、BridgeData v2、**OXE**（22 種機器人、>100 萬軌跡）、**DROID**、RH20T、AgiBot World、UnifoLM-WBT（人形） | 精確的動作-狀態對齊，幾乎沒有 sim-to-real gap；形態多樣性逼模型把物理定律和特定運動學分開；多模態（音訊、觸覺、3D）補足純 RGB 的部分可觀測性 |
| **可攜式人類示範（UMI）** | 保真度好、成本低 | **UMI**、FastUMI-100K、**RealOmin**（百萬級、3000+ 家庭）、Hoi!、**RDT2**（約 1 萬小時）、DexUMI、UMI on Legs | 兼具第一人稱影片的環境多樣性與公分級動作約束 |
| **模擬** | 易擴展、有 domain gap | MimicGen、ManiSkill2、RoboCasa、**RoboTwin 2.0**、SynGrasp-1B（1000 萬抓取軌跡）、InternData-A1（63 萬軌跡）、**TesserAct**（28.5 萬 RGB-D-N 片段）、TLA（觸覺） | 物理引擎本身就是精確的世界模型；提供完美深度、6D 位姿等特權資訊；domain randomization |
| **人類／第一人稱影片** | 規模最大、轉移最難 | SSv2、EPIC-KITCHENS、**Ego4D**（3600+ 小時）、HowTo100M、Ego-Exo4D、**DreamDojo**（4.4 萬小時）、**EgoDex**（829 小時、3D 手指追蹤）、UniHand | 被動學直覺物理（物體恆存、重力）；有 3D 手部標註的資料可以把人手當通用末端執行器，學動作條件動態 |

> 論文附有 Table 4–7 詳列每個資料集的模態、規模、具身型態，需要時可回原文 p.28–35 查閱。

---

## 5. 評測（Sec. 6）

**核心問題**：理想上應同時評估「預測未來的保真度」「動作效果」以及**兩者之間的因果對齊**，但目前**沒有聯合評測協定**，現有做法是分開評估。

### 5.1 世界建模能力

| 層次 | 問的問題 | 指標/基準 |
|---|---|---|
| **視覺保真度** | 看起來真不真？ | 像素：PSNR、SSIM；感知/語意：LPIPS、DreamSim、DINO 相似度；分布：**FVD** |
| **物理常識** | 行為合不合物理？ | 物體動態：VideoPhy（固體/流體互動）、PhyGenBench（PhyGenEval 自動評）、VBench-2.0、WorldModelBench（5 條物理定律檢查）、Physics-IQ（真實影片）；運動軌跡：WorldScore、**EWMBench**（以末端執行器軌跡評 HSD、nDTW、DYN） |
| **動作合理性** ⭐ WAM 特有 | 生成影片是否保留足夠的**可執行動作資訊**？ | WorldSimBench（Implicit Manipulative Evaluation）、**Wow, wo, val!** 的 **IDM 圖靈測試**：用 IDM 從生成影片推動作後實際執行。結果顯示**許多視覺上很逼真的模型成功率幾乎為零** |

### 5.2 動作策略能力（40+ 個基準，2019–2026）

| 類別 | 代表基準 |
|---|---|
| **一般操作** | MetaWorld、RLBench、Robomimic、CALVIN、**LIBERO**（及 LIBERO-plus/pro/X 擾動版）、ManiSkill 1/2/3、RoboCasa、RoboVerse、COLOSSEUM、AGNOSTOS（跨任務 zero-shot）、GemBench、**SimplerEnv**（real-to-sim）、PolaRiS（Gaussian Splatting 重建真實場景）、RoboMME（記憶） |
| **雙臂/人形** | **RoboTwin**、BiGym、HumanoidBench、HumanoidGen |
| **行動操作** | ManipulaTHOR、HomeRobot、BEHAVIOR-1K |
| **接觸/變形** | SoftGym、PlasticineLab、DaXBench、TacSL、ManiFeel（觸覺） |
| **實機** | RoboArena、RoboChallenge（30 任務、4 平台）、Maniparena（10,812 條實機軌跡） |

**基準設計的轉變**：從「策略能不能完成任務」→「資料規模如何影響能力」→「擾動下的穩健性」→「重建真實場景而非合成任務」。

---

## 6. 開放挑戰與機會（Sec. 7）⭐

| # | 挑戰 | 問題 | 作者提出的方向 |
|---|---|---|---|
| 1 | **架構耦合** | 沒有在相同規模、資料、評測下比較 cascaded 與 joint 的對照研究；**顯式像素預測是否必要**仍不清楚 | 已有證據顯示世界建模的效用可能主要來自**訓練時的輔助梯度**，推論時拿掉預測頭不一定會掉分 → 走向 **JEPA 式潛空間預測**；但潛空間是否能維持和生成式一樣的 grounding 仍待驗證 |
| 2 | **多模態物理狀態表徵** | 幾乎都只預測 RGB，但觸覺、力、聲音、材料柔順度在像素中看不見，而這正是接觸任務最需要的 | **模態自適應預測**：有感測器時做多模態預測，沒有時平滑退化成純視覺 |
| 3 | **資料利用與混合設計** | 各資料源的邊際貢獻？人類影片的好處是語意還是動態？課程該怎麼排？ | 把人類影片的價值分成三層：(1) 低階物理先驗，(2) 中階因果動態，(3) 高階任務邏輯；發展**具身感知的過濾機制**，抽出通用物理、抑制運動學上不相容的行為 |
| 4 | **長時程規劃與時間抽象** | 長 rollout 的分布漂移、動作誤差累積、長軌跡生成的計算量太大 | 三條路：(1) 模組化階層（VLM 規劃 + WAM 執行）；(2) 內生階層 WAM（多解析度預測）；(3) 擴展時間上下文（避免注意力的二次方成本） |
| 5 | **推論延遲** | 「延遲稅」：DreamZero 經大量最佳化才到 **~7 Hz**，非生成式 VLA 是 **50 Hz** | 下游控制**到底需要多高的預測保真度**？→ 找出**最小充分世界模型**；**任務自適應預測保真度** |
| 6 | **評測方法** | 世界建模用 PSNR/FVD（懸空物體也可能拿高分），動作只看成功率，兩者脫節 | 提出耦合指標：**Counterfactual Consistency**（擾動想像中的未來，看動作是否跟著調整）、**Foresight-Conditioned Success**（執行軌跡是否真的遵循生成的視覺計畫）；建立評估「想像與執行意圖對齊」的共同基準 |
| 7 | **安全與可靠部署** | 模型若**自信地想像出錯誤的未來**，可能執行一長串難以中斷的動作，後果比反應式 VLA 更嚴重 | **預測整合式安全（prediction-integrated safety）**：把對想像未來的不確定性估計當作安全監控器的一級輸入，在執行**前**驗證動作 |

---

## 7. 結論

本文是第一篇系統性的 WAM 綜述：(1) 形式化定義 WAM 並與 VAM、Video Policy、AWM 區分；(2) 提出 Cascaded / Joint 兩大分類，依生成模態、條件機制、動作解碼策略細分；(3) 整理四類訓練資料；(4) 歸納視覺保真度、物理常識、動作合理性三層評測；(5) 提出七大開放挑戰。

---

## 我的筆記與延伸思考

### 與本資料夾其他論文的對應

| 已讀論文 | 在本綜述中的位置 |
|---|---|
| **LaWAM** | 不在本綜述內（較晚發表），但屬於 **Cascaded-Implicit / Hidden-State** 的交界：用 LAM decoder 在 DINOv3 空間預測子目標，與 **LDA-1B、DexWorldModel**（同樣用 DINO 潛空間）是同一趨勢 |
| **LiLa-WAM** | 同樣晚於本綜述而未收錄；歸類上對應 **Unified Stream - Implicit Future Prediction**（同 FLARE）：foresight token 只在訓練時監督，推論丟棄 |
| **LeWorldModel** | 在 Sec. 3.2.1 被列為 JEPA 系世界模型代表（SIGReg） |
| **VLA-JEPA** | 本綜述中唯一的 **Predictive Latent Representation** 自回歸 Joint WAM |
| **DINOv3** | LDA-1B（DINOv3-ViT-S）、DexWorldModel 的世界表徵 |
| **RobustVLA** | Sec. 6.2 提到 LIBERO-plus 等擾動基準，與 RobustVLA 的擾動評測同一方向 |
| **ActProbe / FIPER / Guardian / Robometer** | 直接對應挑戰 #7「預測整合式安全」與 Sec. 3.3 的「WM 當獎勵模型」（SRPO、VIPER） |

### 對專題可能有用的觀察

1. **「推論時丟掉未來預測」是明確趨勢**（挑戰 #1 + Fast-WAM / FLARE / LiLa-WAM），說明世界建模主要是**表徵正則化**。可以設計實驗：在 LiLa-WAM 上比較「推論時保留 vs. 丟掉 foresight」在**擾動下**的差距，看世界建模在 OOD 時是否比較有用。
2. **挑戰 #6 的 Counterfactual Consistency 是很好切入的評測題目**：擾動 WAM 預測的潛空間子目標（例如 LaWAM 的 subgoal），觀察動作是否相應改變，藉此檢驗動作是否真的 grounded 在預測上。
3. **挑戰 #7 與失敗偵測連結**：WAM 的「想像 vs. 實際觀測」差異（AdaWorldPolicy 已用來做線上自適應）可以當作**免訓練的失敗訊號**，與 FIPER（RND + 動作熵）、ActProbe（動作 chunk 特徵）比較。這和 00_README 中的切入點 #5 一致，本綜述提供了文獻支持。
4. **IDM 圖靈測試（Wow, wo, val!）** 指出「視覺逼真 ≠ 可執行」，這可以作為「為什麼不用像素保真度評估 WAM」的引用依據。
