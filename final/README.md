# 腦波控制簡報系統 — BCI Reader Controller (real-time)

Biomedical Engineering Lab · Group 4 · Final Project

利用 BrainLink 單通道 EEG 訊號**即時**控制簡報的原型系統，並內建「放空懲罰」
彩蛋：偵測到放鬆（放空發呆）時會跳出鬼嚇你，逼你回神專注。

與 Exp 3 的差異：Exp 3 用 `brainlink.exe` 錄 20 秒寫成 .txt 再離線分類；
本系統改用 **Macrotellect BrainLinkParser SDK 即時 streaming**，直接接收
512 Hz 原始訊號，以滑動視窗（預設 4 秒、每 2 秒分類一次）即時反應。

## 控制對應

| 模式 | EEG 狀態 | 動作 |
|------|---------|------|
| 正常 | Blink 眨眼 | 下一頁（最後一頁眨眼 → 健身結算）|
| 正常 | Relax 放鬆 | 召喚鬼（jumpscare）👻，並消減健身小人肌肉 |
| 正常 | Focus 專注 | 健身練壯 💪（累積經驗、小人變壯）|
| 鬼出現中 | Blink 眨眼 | 趕走鬼（回正常模式，不翻頁）|
| — | 鍵盤 `←` / 按鈕 | 上一頁（手動）|

### 健身小人系統（專注練壯）

讀簡報時若持續專注，畫面右下角的健身小人會做臥推 / 二頭彎舉 / 伏地挺身（三動作
輪流），並隨專注時間變壯：

- **經驗**：連續專注 3 個視窗（約 6 秒）= +1 經驗
- **升級**：1.5 倍遞增曲線（Lv1→2 需 2 點，之後 3/4/7/10/15/23/34/51），上限 **Lv10**
- **鬼消肌**：放空召喚鬼時，鬼一出現先扣 1 經驗，之後每 3 視窗（約 6 秒）再扣 1，
  最低 Lv1（不會消失）
- **結算**：讀到最後一頁眨眼 → 顯示「Lv1 瘦子 → 最終體格」對照，加上專注/放鬆/眨眼/鬼出現的累計時間、專注率，以及一條彩色時間軸（綠=專注、灰=放鬆、藍=眨眼、紅=鬼）

小人是程式即時繪製的線條人（非 GIF），肌肉隨等級明顯變化，10 級從瘦到猛男。

**設計理念**：讀簡報時若放空（Relax），系統視為分心並以鬼跳出懲罰；被嚇到後
主動眨眼即可趕走鬼。專注（Focus）不綁翻頁，避免「讀到一半被自動翻頁打斷」的
反直覺行為。翻頁節奏由眨眼（下一頁）與鍵盤（上一頁）掌握。

## 安裝

```bash
pip install numpy scipy scikit-learn pillow python-pptx matplotlib seaborn
pip install cushy-serial            # 即時串流用（連 BrainLink 時需要）
# 另需 BrainLinkParser SDK（.pyd Windows / .so macOS），放在專案資料夾或 PYTHONPATH
#   下載：https://github.com/Macrotellect/BrainLinkParser-Python
# 渲染簡報另需 LibreOffice (soffice) + poppler-utils (pdftoppm)
```

> ⚠️ BrainLinkParser SDK 僅支援 **Windows / macOS + 實體 BrainLink 裝置**（Python 3.11）。
> 沒有裝置或在 Linux 上，請用下方「模擬串流」模式驗證整個流程。

## 使用方式

### 模式 1: 即時使用（連 BrainLink 裝置）

先用藍牙配對 BrainLink，找到它的**輸出** COM 埠（見 SDK README 的 FAQ）：

```bash
# Windows
python reader.py --pptx demo_slides.pptx --port COM3
# macOS
python reader.py --pptx demo_slides.pptx --port /dev/cu.BrainLink_Pro
```

原始訊號會持續串入，系統每 ~2 秒對最近 4 秒的視窗分類一次並做出動作。

### 模式 2: 模擬串流（無裝置，任何 OS）

把 dataset 當成假的即時串流重放，整條 pipeline 照常運作：

```bash
python reader.py --pptx demo_slides.pptx --simulate ./bci_dataset_114-2_any
python reader.py --pptx demo_slides.pptx --simulate ./bci_dataset_114-2_any --sim_speed 20
```

適合開發測試，也可當 demo 影片在沒接裝置時的後備。

### 模式 3: 手動 Demo

```bash
python reader.py --pptx demo_slides.pptx --demo
```

底部多出「模擬 Blink / Relax / Focus」按鈕，可直接點來示範；也有固定的
「召喚鬼 / 趕走鬼」按鈕。

### 自訂鬼圖

```bash
python reader.py --pptx demo_slides.pptx --demo --ghost my_scary_ghost.png
```

`--ghost` 指定含透明背景的 PNG 當 jumpscare 鬼圖；不指定時用內建程序化白鬼。

### 進階參數

- `--window_sec` 滑動視窗長度（秒，預設 4）
- `--step_sec` 多久分類一次（秒，預設 2）
- `--sim_speed` 模擬串流播放倍速（預設 8）
- `--fit_size` 健身小人卡片大小（佔畫面寬比例，0.10–0.40，預設 0.18，越小越不擋簡報）

## 鍵盤 fallback

- `→` 下一頁　`←` 上一頁　`空白鍵` 趕走鬼　`Esc` 結束

## Task 1: 模型訓練 (LOSO)

```bash
python train_loso.py --data_root ./bci_dataset_114-2_any --outdir ./report_outputs
```

輸出（到 `report_outputs/`）：

- `bci_results_loso.png` — 三宮格圖（比照 Exp 3 Figure 2 樣式）：
  每位受試者準確率長條圖 + 聚合混淆矩陣 + 各 fold 訓練 loss 曲線
- `metrics_report.txt` — precision/recall/F1、平均訓練時間、平均推論時間、每人準確率
- `model.pkl` — 用全部 18 位受試者重新訓練的部署模型（覆蓋根目錄 model.pkl 即可給 reader 用）

## 檔案結構

```
bci_reader/
├── reader.py            # 主程式 (tkinter GUI)，即時串流 + 鬼 jumpscare
├── brainlink_stream.py  # 即時 EEG 來源：BrainLinkStream(硬體) / SimulatedStream(模擬)
├── features.py          # 24 維特徵擷取（訓練/推論共用）
├── classifier.py        # 載入模型、對視窗做預測
├── state_machine.py     # 預測 → 動作對應（模式、debounce、edge-trigger、冷卻）
├── fitness.py           # 健身小人系統（升級邏輯 + 程式繪圖）
├── slide_renderer.py    # pptx/pdf → png (LibreOffice / poppler)
├── train_loso.py        # Task 1: LOSO 交叉驗證訓練腳本（產三宮格圖）
├── model.pkl            # 訓練好的 bundle (scaler + SelectKBest + MLP)
├── demo_slides.pptx     # Demo 用中文簡報
├── test_integration.py  # 各模組整合測試（headless 可跑）
├── e2e_test.py          # 模擬串流的 GUI 全流程測試（需顯示器）
├── bci_dataset_114-2_any/   # 18 位受試者資料
└── README.md
```

## 設計重點

**從 file-watcher 改成即時 streaming**

Exp 3 的 brainlink.exe 是任務導向（錄 20 秒寫一個 .txt）。本系統直接用
BrainLinkParser 的 `raw_callback` 接 512 Hz 原始樣本，存進滑動緩衝區，
每 `step_sec` 秒對最近 `window_sec` 秒的視窗分類一次，反應更即時。
`brainlink_stream.py` 用同一介面提供「硬體」與「模擬」兩種來源，
模擬來源讓沒有裝置時也能跑完整 pipeline。

**Edge-triggered 動作（重要）**

串流是連續的，同一狀態（例如持續眨眼）會產生很多視窗。若每個視窗都觸發
就會狂翻頁。state_machine.py 因此改成「狀態轉變才觸發一次」（edge-triggered），
而非「每個視窗都觸發」（level-triggered）。

**抗誤觸發機制 (state_machine.py)**

1. **信心度閾值** (預設 0.45)：confidence 太低拒絕動作
2. **debounce（per-class，分狀態）**：同一類別連續 N 個視窗才算數，壓制單一視窗誤判。
    每個視窗約 2 秒（step_sec=2），門檻分開設定：
    - 放鬆 Relax：5 個視窗 ≈ **10 秒**（要持續放空才召喚鬼，避免短暫分神就被嚇）
    - 專注 Focus：5 個視窗 ≈ 10 秒（目前專注不綁動作，此門檻為保留）
    - 眨眼 Blink：1 個視窗 ≈ **2 秒**（翻頁/趕鬼要快，眨眼維持約 2 秒即觸發）
3. **edge-trigger**：每次進入某狀態只觸發一次，避免連發
4. **冷卻時間** (預設 1 秒)：兩次動作的最小間隔

**鬼的開關用模式 (mode) 區分**

眨眼在正常模式是「下一頁」，鬼出現中改成「趕走鬼」。以 `mode` 旗標
（normal / ghost）切換，眨眼一鍵兩用不衝突；鬼出現時其他狀態被忽略，
只有眨眼能解除。

## 模型效能 (Task 1)

新 dataset（`bci_dataset_114-2`）LOSO cross-validation。我們發現「專注」類別
recall 偏低，經 β/α（beta/alpha 注意力指標）分析，**S09、S13、S14** 三位受試者
專注期的 β/α 相對放鬆無提升（S14 甚至更低），判定其未有效執行專注任務，屬資料
採集品質問題，故於受試者層級整人排除（不刪個別 trial，以避免挑選測試資料）。

| 指標 | 全 18 人 | 剔除 S09/S13/S14 後（15 人）|
|------|---------|------------------------------|
| 平均準確率 | 75.7% ± 15.7% | **78.2% ± 10.9%**（尺度不變特徵）|
| Relax F1 | 0.80 | 0.78 |
| Focus F1 | 0.68 | **0.75** |
| Blink F1 | 0.79 | 0.81 |
| 平均訓練時間 | ~1.4 s/fold | ~1.2 s/fold |

> **重要：特徵改為尺度不變（scale-invariant）。** dataset 來自 brainlink.exe
> （訊號 std ~30–260），但實機用 BrainLinkParser 的 raw 是 ±2048（std ~400），
> 振幅差約 15 倍。若特徵含絕對振幅（rms/ptp/變異數/絕對頻段能量），實機時放鬆
> 會被當高活動類、判成專注且信心飽和。因此 `features.py` 改為：訊號先 z-score、
> 24 維特徵全部只用「形狀 / 相對頻段 / 比值」（crest factor、kurtosis、相對頻段
> 功率、theta/beta 等），完全不依賴絕對振幅。代價是 dataset 上少約 5%（那 5% 來自
> 一個跨裝置無法複製的振幅線索），換來實機尺度不影響分類。已驗證：同一訊號放大
> 15 倍+加偏移，分類結果完全相同。

部署模型（`model.pkl`）採用剔除後的 15 人重新訓練。重現指令：

```bash
# 全 18 人（基準對照）
python train_loso.py --data_root ./bci_dataset_114-2_any --outdir ./report_outputs_all
# 剔除 3 人（部署版）
python train_loso.py --data_root ./bci_dataset_114-2_any --exclude S09 S13 S14 --outdir ./report_outputs
```

圖表見 `report_outputs/bci_results_loso.png`（三宮格，比照 Exp 3 Figure 2）。
`report_outputs_all/` 保留全 18 人的結果供報告做剔除前後對照。

### 為什麼「專注」最難分

眨眼是生理動作（肌電 artifact 大、好認，recall 接近滿分）；放鬆是降低腦部活動；
但「專注」是主觀心理狀態，每人方式不同，類內變異最大，是 BCI 的已知難點。

### 與 Exp 3 比較

| 項目 | Exp 3（你們組 main.py）| 本版 reader pipeline |
|------|------------------------|----------------------|
| 特徵 | 5 維 (alpha/beta/ratio/var/ptp) | 24 維 (時域+頻域+Hjorth+熵...) |
| 切片 | 4 s + 75% overlap | 推論用滑動視窗 4 s |
| 平均準確率 | 0.794（3 受試者）| 0.833（15 受試者，剔除無效採集後）|
| 控制方式 | brainlink.exe 錄檔離線 | BrainLinkParser 即時串流 |

> 註：兩者受試者母體不同，準確率非直接可比。重點是本版把離線分類延伸為即時控制系統。
