# 名詞與符號

| 名詞 | 意義 |
|---|---|
| WAM（world action model） | 同時建模 p(o′, a \| o, l)：輸出動作，也預測動作執行後的未來觀測 |
| foresight residual | WAM 預測的未來特徵與實際觀測特徵的差距；本研究的命名。在 LiLa-WAM 上即訓練時 foresight cosine loss 在部署時的對應量 |
| monitor blinding | TTT 把失敗也學進去，使自己的 monitor 不再 alarm；本研究的命名，現象由 Han et al. 在時間序列上觀察到 |
| benign shift | 不影響任務的環境變化（燈光、材質、模糊、雜訊） |
| SNR gain | TTT 吸收 benign shift 後背景 residual 下降，失敗相對更明顯 |
| failure absorption | TTT 在失敗片段上學習，壓低失敗本身的 residual |
| No-TTT / Naive-TTT | reference point：只監控不更新 / 不加區分地每次 replan 都更新 |
| frozen copy | 原則 A 中不更新、只負責監控的模型副本（共用 DINOv3） |
| ACI | Adaptive Conformal Inference；A2 用它依 episode 成敗調整 threshold：αₑ₊₁ = αₑ + γ(α − errₑ) |
| EMA baseline bₖ | 原則 B 的慢成分：bₖ = (1 − β)bₖ₋₁ + βrₖ，b₀ = r₀；快成分 cₖ = rₖ − bₖ₋₁ |
| H / L | 原則 D 的高 / 低 relevance patch 集合；H = attention top-K（K = 32）再向外擴一圈 |
| replan / chunk | LiLa-WAM 每 16 步 replan 一次，每次預測 32 步動作、只執行前 16 步 |
| episode stream | 同一任務 × scenario 的 80 個 episode 依序組成的串流；adapter 只在串流開始時重置 |
| offline replay | 用錄好的畫面與動作重播，TTT 照常更新 adapter，但動作不影響畫面 |
| closed-loop | 在模擬器中實際執行，量 success rate（RQ3） |
| G0 / G2 | Stop-loss gates：residual 可用 / blinding 存在（定義見 CLAUDE.md） |
| Clean / Shift / Onset / Mixed | 只有自然失敗 / 從頭就有 image perturbation / perturbation 中途才出現 / image perturbation 加 action noise |
