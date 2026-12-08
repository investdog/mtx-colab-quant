# 📈 mtx-colab-quant — 小台指期 (MTX) Google Colab 量化回測與訊號推播框架

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/investdog/mtx-colab-quant/blob/main/notebooks/mtx_colab_backtest.ipynb)

專為 **台灣期貨交易所 (TAIFEX) 小型臺指期貨 (`MTX`)** 打造的模組化 Python 量化研發與回測專案，支援一鍵在 **Google Colab** 開啟互動式實驗室，並能無縫銜接 **Google Drive Parquet 資料快取** 與 **GitHub Actions + LINE Messaging API 每日盤後自動訊號推播**。

---

## ✨ 核心設計亮點（針對台指期實戰痛點）

1. **支援三大台指期契約一鍵切換**（內建期交所最新規格與保證金水位監控）：
   | 代碼 | 商品名稱 | 契約乘數 | 原始保證金參考 | 維持保證金參考 | 期交稅率 |
   | :--- | :--- | :---: | :---: | :---: | :---: |
   | **`MTX`** | **小型臺指期貨 (小台)** | **NT$50 / 點** | NT$175,250 | NT$134,500 | 0.00002 (十萬分之二) |
   | **`TMF`** | 微型臺指期貨 (微台) | NT$10 / 點 | NT$35,050 | NT$26,900 | 0.00002 (十萬分之二) |
   | **`TX`** | 臺股期貨 (大台) | NT$200 / 點 | NT$701,000 | NT$538,000 | 0.00002 (十萬分之二) |

2. **自動組裝「近月連續合約」與三種時段模式 (`session_mode`)**：
   - 自動剔除週小台 (`202612W2`) 與跨月價差單 (`202612/202701`) 雜訊。
   - `full_day`（預設）：將 **夜盤 (15:00~05:00) + 日盤 (08:45~13:45)** 合併為完整交易日 K 線。
   - `day_only`：僅擷取日盤 K 線。
   - `split_session`：拆分為夜盤收盤 (05:00) 與日盤收盤 (13:45) **每日雙 K 線**，提升波段反應速度。

3. **巴拿馬換月價差前複權 (`back_adjust=True`)**：
   - 台股每年 6～8 月除權息旺季，遠月期貨常有數百點逆價差；若直接拼接會產生「假跳空暴跌訊號」與虛假損益。
   - 本引擎自動計算結算換月日新舊合約同日價差 (`roll_gap`) 進行前複權平移，並保留真實未調整點位 (`Raw_Open` / `Raw_Close`) 精準計算期交稅與跨月轉倉成本。

4. **杜絕未來函數 & 防過擬合工具箱**：
   - 預設採用 `fill_at="next_open"`（當根收盤確認訊號、下一根開盤價加計滑價成交）。
   - 內建 **2D 雙參數網格熱力圖**（尋找穩健參數高原）與 **Walk-Forward 滾動視窗樣本外驗證**。

---

## 🚀 三種串接 Google Colab 的使用方式

### 方式一：瀏覽器一鍵開啟 Colab（最快速）
1. 點擊上方 **`Open in Colab`** 徽章開啟 [`notebooks/mtx_colab_backtest.ipynb`](notebooks/mtx_colab_backtest.ipynb)。
2. 若希望將歷史期貨資料永久快取在自己的雲端硬碟，將第一格的 `MOUNT_GOOGLE_DRIVE` 勾選為 `True`，系統會自動把行情存成 `/content/drive/MyDrive/mtx_quant_data/MTX_raw_futures_daily.parquet`，之後每次重開秒讀並自動增量補齊最新交易日。
3. 透過表單下拉選單即可切換商品（`MTX` / `TMF` / `TX`）、時段、口數與策略，直接渲染互動式 K 線買賣點與權益曲線圖。

### 方式二：本地 VS Code 直連 Colab 雲端算力
1. 在 VS Code 安裝官方擴充套件 **`Google Colab` (`Google.colab`)** 與 **`Jupyter`**。
2. Clone 本專案並在 VS Code 打開 `notebooks/mtx_colab_backtest.ipynb`。
3. 點擊右上角 **Select Kernel ➔ Colab ➔ Auto Connect**，即可在本地 IDE 寫策略、用雲端 Colab Runtime 跑網格最佳化。

### 方式三：Google Colab CLI 終端機自動化跑回測
適合在 Linux / macOS 終端機將本地改好的策略直接丟上 Colab 跑完並抓回 HTML 互動報表：
```bash
pip install google-colab-cli

colab new -s mtx
colab exec -s mtx <<< "!git clone https://github.com/investdog/mtx-colab-quant.git /content/mtx-colab-quant && pip install -q -r /content/mtx-colab-quant/requirements.txt"
colab exec -s mtx <<< "%cd /content/mtx-colab-quant && python scripts/run_backtest_cli.py --symbol MTX --strategy ema_atr_trend"
colab download -s mtx /content/mtx-colab-quant/outputs/mtx_ema_atr_trend_dashboard.html ./mtx_dashboard.html
colab stop -s mtx
```

---

## 📂 專案目錄結構

```text
mtx-colab-quant/
├── notebooks/
│   └── mtx_colab_backtest.ipynb   # Google Colab 互動式表單回測實驗室
├── src/
│   ├── config.py                  # 小台(MTX) / 微台(TMF) / 大台(TX) 合約乘數、保證金、手續費與期交稅設定
│   ├── data_loader.py             # FinMind 資料抓取、Google Drive Parquet 增量快取、換月前複權組裝與分K重取樣
│   ├── strategies.py              # 4 種台指期多空策略 (EMA+ATR 移動停損 / 唐奇安海龜突破 / 布林突破 / RSI 順勢拉回)
│   ├── backtester.py              # 逐根盯市點數回測器、雙參數網格最佳化 (Grid Search)、滾動驗證 (Walk-Forward)
│   ├── visualizer.py              # Plotly 紅漲綠跌 K 線進出點、權益曲線、水下回撤與參數熱力圖
│   └── notifier.py                # LINE Messaging API 盤後量化訊號推播模組
├── scripts/
│   ├── run_backtest_cli.py        # 命令列多策略排行榜與 HTML 報表輸出
│   └── daily_signal_notify.py     # 最新多空部位訊號計算與 LINE 推播腳本
├── .github/workflows/
│   └── daily_mtx_signal.yml       # GitHub Actions 排程自動發送 LINE 訊號範本
└── tests/
    └── test_mtx_engine.py         # 期交稅、換月前複權與無未來函數損益單元測試
```

---

## 🔔 啟用每日盤後 LINE 自動訊號推播

當你在 Colab 驗證完滿意的策略後，無須租用伺服器即可透過 GitHub Actions 每日收盤推播：
1. 到本 GitHub Repository 的 **Settings ➔ Secrets and variables ➔ Actions** 新增：
   - `LINE_CHANNEL_ACCESS_TOKEN`：你的 LINE 官方帳號 Channel Access Token。
   - `LINE_USER_ID`（選填）：若設定則單獨 Push 給你；未設定則預設 Broadcast 給官方帳號好友。
   - `FINMIND_TOKEN`（選填）：填入免費註冊的 FinMind Token 可提升 API 請求額度。
2. 至 **Actions ➔ Daily MTX Signal LINE Notification** 點擊 **Run workflow** 即可立即測試推播。
3. 測試無誤後，將 [`.github/workflows/daily_mtx_signal.yml`](.github/workflows/daily_mtx_signal.yml) 內的 `schedule` 註解打開，即可於每個交易日台股收盤後自動收到小台多空部位訊號！

---

## ⏱️ 進階擴充：匯入永豐 Shioaji 1 分 K 跑當沖 / 分 K 波段

若你有使用永豐金 `Shioaji` 抓取小台 1 分 K 存放在 Google Drive（例如 `mtx_1min.parquet`），可直接呼叫內建的 `resample_kbars` 轉成 15 分 K 或 60 分 K 套用同一套回測器：

```python
import pandas as pd
from src.data_loader import resample_kbars
from src.strategies import ema_atr_trend_strategy
from src.backtester import MTXBacktester

df_1m = pd.read_parquet("/content/drive/MyDrive/mtx_quant_data/mtx_1min.parquet")
df_15m = resample_kbars(df_1m, timeframe="15min")

bt = MTXBacktester(initial_capital=600_000, contracts=1)
res = bt.run(ema_atr_trend_strategy(df_15m, fast_period=12, slow_period=48))
print(res.summary_series())
```
