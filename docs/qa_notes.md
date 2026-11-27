# 口頭報告提問與回覆整理

老師、助教可能問或已問的問題，以及目前的回覆口徑。新增提問時附日期與提問者。

## 助教：foresight residual 到底是什麼與什麼的差異？
**疑問**：foresight token 和 action token 在同一個 DiT stream 聯合訓練，解碼出的「未來畫面特徵」可能主要編碼動作計畫，也可能只是延續目前畫面。兩種情況下 residual 意義不同，會決定題目是否成立。

**回覆**：
- 比較的兩邊：decoder 解碼出的 32 步後 300 個 DINOv3 patch 特徵 vs. 當時實際畫面的 DINOv3 特徵（cosine 距離、取平均），兩邊都在觀測特徵空間；代入的是實際執行過的動作。
- 同意預測可能主要由畫面決定（LiLa-WAM 論文：換掉動作後相似度仍約 0.85）。此時 residual 應解讀為「畫面偏離了任務典型的成功過程」，而非「動作沒有造成預期結果」。
- 題目仍成立：模型從成功示範學習，失敗偏離典型過程時 residual 仍升高；benign shift 同樣表現為畫面差異，這正是學習與監控衝突的來源。
- 真正的風險是預測接近「照抄目前畫面」，使正常操作時 residual 也偏高（SNR 問題）。用 G0 檢驗，並提議比較「實際動作 vs. 隨機動作」的 residual 量化動作貢獻（見 decisions.md 待決定）。

## 只做比較實驗不夠有趣？
D 的空間方向最有延伸性：把每個 patch 的 residual 拆成全域成分 g（由背景 patch 的穩健統計估計，拿去學）與局部成分 lₚ（只在 task region 用來 alarm）；或以「預測隨動作改變的區域」定義 task region；或結合 C 的成敗 label 學 patch 層級 gate。適用於任何有空間預測的 WAM，但本專題只能在 LiLa-WAM 上驗證。

## benign shift 整張畫面都有，為何 D 不用扣除法？
adapter 是全畫面共用的，從背景學到的 shift 會連帶修正 task region（此為待驗證的假設）。扣除法的問題：DINOv3 特徵空間中不同物體受同一 shift 的影響不同；只能處理均勻變化；只修正監控、不帶來適應效益。可作為免訓練的 D 對照，成本很低。

## 方法只能用在 LiLa-WAM？是 benchmark paper 嗎？
- A、B、C 只需要預測誤差，任何 WAM 都適用（也在 LeWorldModel 上測）；D 需要 patch 層級預測。只屬於 LiLa-WAM 的是具體數值。
- 定位是實證分析研究：量測現象、公平比較、可重複使用的評估流程；不是新資料集 benchmark。

## 只用 RoboTwin 會不會太侷限？
是限制（proposal 6.4）。選它是因為 LiLa-WAM 官方 checkpoint 在其上訓練、成功率已重現、成敗 label 可靠。4 個操作類型不同的任務、4 種情境、加上 LeWorldModel 在其他模擬環境，降低侷限。研究的是機制，單一 benchmark 主要影響具體數值。

## 第二平台 LeWorldModel 如何檢查推廣性？它也有 residual 嗎？
- 架構差異大（15M、像素端到端、全域向量、CEM 規劃），比較方向而非數值：Naive-TTT 的 AUROC 是否同樣下降、A–C 的排名與失效情境是否一致。
- Residual = predictor 預測的下一步 embedding 與實際 embedding 的距離（即其訓練 loss）。注意其 encoder 非凍結，TTT 宜只更新 predictor。

## 為何自己命名 foresight residual、monitor blinding？
同一個量在 monitoring 研究叫 innovation / anomaly score，在 TTT 研究叫 self-supervised / foresight loss，名字不同使兩派沒意識到共用同一訊號；命名才能把衝突變成可量測的研究問題（RQ1）。現象歸功 Han et al.，我們只命名並在機器人上量測。

## LiLa-WAM 可靠嗎？
選它是因為研究需要的性質（可量測 residual、預測目標凍結、adapter 介入點、patch 層級預測），成功率已在三個任務重現。它是 2026 年的 arXiv preprint，發表狀態尚未查證。預測對動作不敏感是已知風險，由 G0 檢驗。

## A–D 是基於 WAM 論文嗎？
不是。A 來自 Han et al. 的發現（frozen model 訊號最清楚）、A2 用 ACI、B 是監控上常見的時間分離做法、C 改編自 CANDI、D 參考 PATCH（VANE 方向相反）。WAM 論文提供平台（LiLa-WAM 的 decoder 與 attention）和動機（WAM survey open challenge #7）。
