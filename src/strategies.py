"""專為小台指期 (MTX) 設計的多空雙向策略庫.

每個策略函式接收連續合約 DataFrame，回傳附加了指標欄位 (`ind_*`) 與目標部位欄位 `signal` 的 DataFrame：
- `signal = 1`  : 持有做多部位
- `signal = -1` : 持有做空部位（若 `allow_short=False` 則自動轉為 `0` 空手）
- `signal = 0`  : 空手觀望

注意：回測引擎預設於「訊號產生後的下一根 K 棒開盤價 (`next_open`)」成交，嚴格杜絕未來函數。
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np
import pandas as pd


def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """計算真實波動幅度均值 (Average True Range, ATR)."""
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def calc_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """計算相對強弱指標 (Wilder RSI)."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def ema_atr_trend_strategy(
    df: pd.DataFrame,
    fast_period: int = 10,
    slow_period: int = 30,
    atr_period: int = 14,
    atr_mult: float = 2.5,
    allow_short: bool = True,
) -> pd.DataFrame:
    """策略 1：雙 EMA 均線趨勢追蹤 + ATR 移動停損策略.

    - 多頭進場：快線 (`EMA_fast`) 向上金叉慢線 (`EMA_slow`)
    - 多頭出場：跌破「持倉期間最高收盤價 - `atr_mult` × ATR」移動停損，或快線死叉慢線
    - 空頭進場：`allow_short=True` 時，快線向下死叉慢線
    - 空頭出場：突破「持倉期間最低收盤價 + `atr_mult` × ATR」移動停損，或快線金叉慢線
    """
    out = df.copy()
    close = out["Close"].to_numpy(dtype=float)
    ema_fast = out["Close"].ewm(span=fast_period, adjust=False).mean()
    ema_slow = out["Close"].ewm(span=slow_period, adjust=False).mean()
    atr = calc_atr(out, period=atr_period)

    out["ind_ema_fast"] = ema_fast
    out["ind_ema_slow"] = ema_slow
    out["ind_atr"] = atr

    fast_arr = ema_fast.to_numpy(dtype=float)
    slow_arr = ema_slow.to_numpy(dtype=float)
    atr_arr = atr.to_numpy(dtype=float)

    signals = np.zeros(len(out), dtype=int)
    pos = 0
    peak_price = 0.0
    trough_price = 0.0
    warmup = max(fast_period, slow_period, atr_period)

    for i in range(warmup, len(out)):
        bull_cross = fast_arr[i] > slow_arr[i] and fast_arr[i - 1] <= slow_arr[i - 1]
        bear_cross = fast_arr[i] < slow_arr[i] and fast_arr[i - 1] >= slow_arr[i - 1]
        cur_atr = atr_arr[i] if not np.isnan(atr_arr[i]) else 0.0

        if pos == 1:
            peak_price = max(peak_price, close[i])
            stop_hit = cur_atr > 0 and close[i] < (peak_price - atr_mult * cur_atr)
            if bear_cross:
                pos = -1 if allow_short else 0
                trough_price = close[i]
            elif stop_hit:
                pos = 0
        elif pos == -1:
            trough_price = min(trough_price, close[i])
            stop_hit = cur_atr > 0 and close[i] > (trough_price + atr_mult * cur_atr)
            if bull_cross:
                pos = 1
                peak_price = close[i]
            elif stop_hit:
                pos = 0
        else:
            if bull_cross:
                pos = 1
                peak_price = close[i]
            elif bear_cross and allow_short:
                pos = -1
                trough_price = close[i]

        signals[i] = pos

    out["signal"] = signals
    return out


def donchian_breakout_strategy(
    df: pd.DataFrame,
    entry_period: int = 20,
    exit_period: int = 10,
    allow_short: bool = True,
) -> pd.DataFrame:
    """策略 2：唐奇安通道突破策略 (Donchian Channel / 海龜期貨法則).

    - 收盤價突破過去 `entry_period` 根最高價 → 做多 (+1)
    - 多單跌破過去 `exit_period` 根最低價 → 平倉 (0)
    - 收盤價跌破過去 `entry_period` 根最低價 → 做空 (-1，若 `allow_short=True`)
    - 空單突破過去 `exit_period` 根最高價 → 平倉 (0)
    """
    out = df.copy()
    # 使用 shift(1) 取「前 N 根」高低點通道，確保當根突破比較不含未來資訊
    upper_entry = out["High"].rolling(entry_period).max().shift(1)
    lower_entry = out["Low"].rolling(entry_period).min().shift(1)
    upper_exit = out["High"].rolling(exit_period).max().shift(1)
    lower_exit = out["Low"].rolling(exit_period).min().shift(1)

    out["ind_dc_upper"] = upper_entry
    out["ind_dc_lower"] = lower_entry

    close = out["Close"].to_numpy(dtype=float)
    ue = upper_entry.to_numpy(dtype=float)
    le = lower_entry.to_numpy(dtype=float)
    ux = upper_exit.to_numpy(dtype=float)
    lx = lower_exit.to_numpy(dtype=float)

    signals = np.zeros(len(out), dtype=int)
    pos = 0
    warmup = max(entry_period, exit_period) + 1

    for i in range(warmup, len(out)):
        if pos == 1:
            if close[i] < le[i] and allow_short:
                pos = -1
            elif close[i] < lx[i]:
                pos = 0
        elif pos == -1:
            if close[i] > ue[i]:
                pos = 1
            elif close[i] > ux[i]:
                pos = 0
        else:
            if close[i] > ue[i]:
                pos = 1
            elif close[i] < le[i] and allow_short:
                pos = -1
        signals[i] = pos

    out["signal"] = signals
    return out


def bollinger_squeeze_strategy(
    df: pd.DataFrame,
    period: int = 20,
    num_std: float = 2.0,
    allow_short: bool = True,
) -> pd.DataFrame:
    """策略 3：布林通道動能突破策略 (Bollinger Band Trend Breakout).

    台指期具明顯波段趨勢特性：
    - 收盤突破布林上軌 → 順勢做多 (+1)，跌破中軌 (均線) 平倉出場
    - 收盤跌破布林下軌 → 順勢做空 (-1)，站回中軌 (均線) 平倉出場
    """
    out = df.copy()
    mid = out["Close"].rolling(period).mean()
    std = out["Close"].rolling(period).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std

    out["ind_bb_upper"] = upper
    out["ind_bb_mid"] = mid
    out["ind_bb_lower"] = lower

    close = out["Close"].to_numpy(dtype=float)
    u_arr = upper.to_numpy(dtype=float)
    m_arr = mid.to_numpy(dtype=float)
    l_arr = lower.to_numpy(dtype=float)

    signals = np.zeros(len(out), dtype=int)
    pos = 0

    for i in range(period, len(out)):
        if pos == 1:
            if close[i] < l_arr[i] and allow_short:
                pos = -1
            elif close[i] < m_arr[i]:
                pos = 0
        elif pos == -1:
            if close[i] > u_arr[i]:
                pos = 1
            elif close[i] > m_arr[i]:
                pos = 0
        else:
            if close[i] > u_arr[i]:
                pos = 1
            elif close[i] < l_arr[i] and allow_short:
                pos = -1
        signals[i] = pos

    out["signal"] = signals
    return out


def rsi_pullback_strategy(
    df: pd.DataFrame,
    trend_period: int = 60,
    rsi_period: int = 6,
    oversold: float = 30.0,
    overbought: float = 75.0,
    allow_short: bool = False,
) -> pd.DataFrame:
    """策略 4：長均線趨勢濾網 + 短週期 RSI 順勢拉回買進策略.

    - 多頭環境 (`Close > MA_trend`) 且短線急跌超賣 (`RSI < oversold`) → 逢低承接做多 (+1)
    - 短線過熱 (`RSI > overbought`) 或趨勢跌破季線 (`Close < MA_trend`) → 獲利/停損平倉 (0)
    - 若開啟 `allow_short=True`，則於空頭環境 (`Close < MA_trend`) 反彈過熱時順勢放空
    """
    out = df.copy()
    trend_ma = out["Close"].rolling(trend_period).mean()
    rsi = calc_rsi(out["Close"], period=rsi_period)

    out["ind_trend_ma"] = trend_ma
    out["ind_rsi"] = rsi

    close = out["Close"].to_numpy(dtype=float)
    ma_arr = trend_ma.to_numpy(dtype=float)
    rsi_arr = rsi.to_numpy(dtype=float)

    signals = np.zeros(len(out), dtype=int)
    pos = 0
    warmup = max(trend_period, rsi_period)

    for i in range(warmup, len(out)):
        if pos == 1:
            if rsi_arr[i] > overbought or close[i] < ma_arr[i]:
                pos = 0
        elif pos == -1:
            if rsi_arr[i] < oversold or close[i] > ma_arr[i]:
                pos = 0
        else:
            if close[i] > ma_arr[i] and rsi_arr[i] < oversold:
                pos = 1
            elif allow_short and close[i] < ma_arr[i] and rsi_arr[i] > overbought:
                pos = -1
        signals[i] = pos

    out["signal"] = signals
    return out


STRATEGY_REGISTRY: Dict[str, Callable[..., pd.DataFrame]] = {
    "ema_atr_trend": ema_atr_trend_strategy,
    "donchian_breakout": donchian_breakout_strategy,
    "bollinger_squeeze": bollinger_squeeze_strategy,
    "rsi_pullback": rsi_pullback_strategy,
}
