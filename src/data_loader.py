"""小台指期 (MTX) 歷史資料抓取、Google Drive Parquet 快取與連續近月合約組裝模組.

支援三大核心功能：
1. 免金鑰（或帶入 FINMIND_TOKEN）從 FinMind 抓取期交所 `TaiwanFuturesDaily` 歷史日盤/夜盤行情
2. 自動過濾價差單 (`202612/202701`) 與週小台 (`202612W2`)，組裝標準「近月連續合約」
3. 支援「巴拿馬前複權換月調整 (Panama Back-Adjustment)」，消除除權息逆價差換月造成的假跳空，
   同時保留 `Raw_Open/High/Low/Close` 供期交稅與保證金精準計算。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
import requests

FINMIND_API_URL = "https://api.finmindtrade.com/api/v4/data"
SessionMode = Literal["full_day", "day_only", "split_session"]


def resolve_cache_dir(custom_dir: Optional[str] = None) -> Path:
    """自動判斷儲存路徑：若已掛載 Google Colab Drive 則優先存入雲端硬碟."""
    if custom_dir:
        path = Path(custom_dir)
    elif Path("/content/drive/MyDrive").exists():
        path = Path("/content/drive/MyDrive/mtx_quant_data")
    else:
        path = Path("./data")
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_secret_or_env(key: str, default: str = "") -> str:
    """優先從環境變數讀取金鑰；若在 Google Colab 環境則自動嘗試讀取 Colab Secrets."""
    val = os.environ.get(key, "").strip()
    if val:
        return val
    try:
        from google.colab import userdata  # type: ignore

        secret_val = userdata.get(key)
        if secret_val:
            return str(secret_val).strip()
    except Exception:
        pass
    return default


def fetch_finmind_futures_raw(
    data_id: str = "MTX",
    start_date: str = "2021-01-01",
    end_date: Optional[str] = None,
    token: Optional[str] = None,
) -> pd.DataFrame:
    """從 FinMind API 抓取期交所臺指期貨原始行情表 (含日盤與夜盤)."""
    api_token = token if token is not None else get_secret_or_env("FINMIND_TOKEN")
    params = {
        "dataset": "TaiwanFuturesDaily",
        "data_id": data_id,
        "start_date": start_date,
    }
    if end_date:
        params["end_date"] = end_date
    if api_token:
        params["token"] = api_token

    resp = requests.get(FINMIND_API_URL, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("status") != 200:
        raise RuntimeError(f"FinMind API 回傳錯誤: {payload.get('msg', payload)}")

    rows = payload.get("data", [])
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _aggregate_sessions(raw_df: pd.DataFrame, session_mode: SessionMode) -> pd.DataFrame:
    """將原始日盤 (`position`) 與夜盤 (`after_market`) 依指定模式合併或拆分為標準 K 線."""
    df = raw_df.copy()
    df["contract_date"] = df["contract_date"].astype(str).str.strip()
    # 僅保留標準 6 碼月合約 (排除週契約如 202612W1 與跨月價差單如 202612/202701)
    df = df[df["contract_date"].str.fullmatch(r"\d{6}")].copy()

    for col in ["open", "max", "min", "close", "volume", "settlement_price", "open_interest"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # 過濾無成交或無效報價列
    df = df[(df["close"] > 0) & (df["open"] > 0) & (df["volume"] > 0)].copy()
    if df.empty:
        raise ValueError("過濾後無有效的月合約期貨資料，請確認日期區間是否正確。")

    if session_mode == "day_only":
        day_df = df[df["trading_session"] == "position"].copy()
        day_df["datetime"] = pd.to_datetime(day_df["date"])
        day_df = day_df.rename(
            columns={
                "open": "Open",
                "max": "High",
                "min": "Low",
                "close": "Close",
                "volume": "Volume",
                "open_interest": "OpenInterest",
                "settlement_price": "Settlement",
            }
        )
        day_df["Session"] = "day"
        return day_df[
            ["datetime", "date", "contract_date", "Session", "Open", "High", "Low", "Close", "Volume", "OpenInterest", "Settlement"]
        ].sort_values(["datetime", "contract_date"])

    if session_mode == "split_session":
        # 同一交易日內，TAIFEX 夜盤 (15:00~05:00) 先發生，日盤 (08:45~13:45) 後發生
        time_suffix = np.where(df["trading_session"] == "after_market", " 05:00:00", " 13:45:00")
        df["datetime"] = pd.to_datetime(df["date"] + time_suffix)
        df["Session"] = np.where(df["trading_session"] == "after_market", "night", "day")
        df = df.rename(
            columns={
                "open": "Open",
                "max": "High",
                "min": "Low",
                "close": "Close",
                "volume": "Volume",
                "open_interest": "OpenInterest",
                "settlement_price": "Settlement",
            }
        )
        return df[
            ["datetime", "date", "contract_date", "Session", "Open", "High", "Low", "Close", "Volume", "OpenInterest", "Settlement"]
        ].sort_values(["datetime", "contract_date"])

    if session_mode == "full_day":
        # 將同一交易日 (date, contract_date) 的夜盤與日盤合併為完整全盤日 K
        pos = df[df["trading_session"] == "position"].set_index(["date", "contract_date"])
        aft = df[df["trading_session"] == "after_market"].set_index(["date", "contract_date"])

        # 以已完成日盤收盤的交易日為主，確保日 K 完整
        merged = pos[["open", "max", "min", "close", "volume", "open_interest", "settlement_price"]].copy()
        merged = merged.rename(
            columns={
                "open": "pos_open",
                "max": "pos_high",
                "min": "pos_low",
                "close": "Close",
                "volume": "pos_vol",
                "open_interest": "OpenInterest",
                "settlement_price": "Settlement",
            }
        )
        aft_sub = aft[["open", "max", "min", "volume"]].rename(
            columns={"open": "aft_open", "max": "aft_high", "min": "aft_low", "volume": "aft_vol"}
        )
        merged = merged.join(aft_sub, how="left")

        has_aft = merged["aft_open"].notna() & (merged["aft_open"] > 0)
        merged["Open"] = np.where(has_aft, merged["aft_open"], merged["pos_open"])
        merged["High"] = np.where(has_aft, np.maximum(merged["pos_high"], merged["aft_high"]), merged["pos_high"])
        merged["Low"] = np.where(has_aft, np.minimum(merged["pos_low"], merged["aft_low"]), merged["pos_low"])
        merged["Volume"] = merged["pos_vol"] + merged["aft_vol"].fillna(0.0)
        merged["Session"] = "full_day"

        out = merged.reset_index()
        out["datetime"] = pd.to_datetime(out["date"])
        return out[
            ["datetime", "date", "contract_date", "Session", "Open", "High", "Low", "Close", "Volume", "OpenInterest", "Settlement"]
        ].sort_values(["datetime", "contract_date"])

    raise ValueError(f"不支援的 session_mode: {session_mode}")


def build_continuous_contract(
    bars_all_months: pd.DataFrame,
    back_adjust: bool = True,
) -> pd.DataFrame:
    """從各月份合約 K 線組裝「近月連續合約」，並計算巴拿馬換月前複權價差."""
    df = bars_all_months.sort_values(["datetime", "contract_date"]).copy()

    # 建立 (datetime, contract_date) -> Close 查找表，供換月日計算新舊合約同日收盤價差
    close_lookup = df.set_index(["datetime", "contract_date"])["Close"].to_dict()

    selected_rows = []
    current_contract = ""

    for dt, group in df.groupby("datetime", sort=True):
        # 確保合約月份單調遞增（不回頭）
        candidates = group[group["contract_date"] >= current_contract] if current_contract else group
        if candidates.empty:
            candidates = group
        # 選取最小到期月份（即標準近月合約）
        front_row = candidates.iloc[0]
        current_contract = str(front_row["contract_date"])
        selected_rows.append(front_row)

    cont = pd.DataFrame(selected_rows).reset_index(drop=True)
    cont["Raw_Open"] = cont["Open"].astype(float)
    cont["Raw_High"] = cont["High"].astype(float)
    cont["Raw_Low"] = cont["Low"].astype(float)
    cont["Raw_Close"] = cont["Close"].astype(float)

    # 偵測換月點並計算新舊合約於前一根 K 棒同時間的價差 (C_new - C_old)
    is_rollover = np.zeros(len(cont), dtype=bool)
    roll_gaps = np.zeros(len(cont), dtype=float)

    contracts = cont["contract_date"].tolist()
    dts = cont["datetime"].tolist()
    for i in range(1, len(cont)):
        if contracts[i] != contracts[i - 1]:
            is_rollover[i] = True
            prev_dt = dts[i - 1]
            old_c = contracts[i - 1]
            new_c = contracts[i]
            if (prev_dt, new_c) in close_lookup and (prev_dt, old_c) in close_lookup:
                roll_gaps[i] = float(close_lookup[(prev_dt, new_c)] - close_lookup[(prev_dt, old_c)])
            else:
                roll_gaps[i] = 0.0

    cont["is_rollover"] = is_rollover
    cont["roll_gap"] = roll_gaps

    if back_adjust and len(cont) > 1:
        # 巴拿馬前複權：最新合約價差修正量為 0，往歷史方向累加換月價差
        # 若換月時新合約較舊合約逆價差 -200 點 (roll_gap = -200)，歷史舊合約全部平移 -200 點以消除假跳空
        future_gaps_cumsum = np.cumsum(roll_gaps[::-1])[::-1]
        # 第 i 根 K 棒需要加上 (i+1 .. N-1) 所有後續換月的 roll_gap 總和
        adj_shift = np.zeros(len(cont), dtype=float)
        adj_shift[:-1] = future_gaps_cumsum[1:]

        cont["adj_shift"] = adj_shift
        cont["Open"] = cont["Raw_Open"] + adj_shift
        cont["High"] = cont["Raw_High"] + adj_shift
        cont["Low"] = cont["Raw_Low"] + adj_shift
        cont["Close"] = cont["Raw_Close"] + adj_shift
    else:
        cont["adj_shift"] = 0.0

    cont = cont.set_index("datetime")
    cont.index.name = "Datetime"
    return cont


def load_mtx_continuous(
    symbol: str = "MTX",
    start_date: str = "2022-01-01",
    end_date: Optional[str] = None,
    session_mode: SessionMode = "full_day",
    back_adjust: bool = True,
    cache_dir: Optional[str] = None,
    use_cache: bool = True,
    force_refresh: bool = False,
    token: Optional[str] = None,
) -> pd.DataFrame:
    """載入小台指期（或大台 TX）連續近月 K 線，支援 Google Drive Parquet 自動增量快取.

    Parameters
    ----------
    symbol : str
        期貨商品代碼（"MTX" 小台、"TX" 大台；若傳入 "TMF" 則以 MTX 連續點位作為歷史序列）。
    start_date : str
        起始日期 (YYYY-MM-DD)。
    end_date : str, optional
        結束日期 (YYYY-MM-DD)。
    session_mode : {"full_day", "day_only", "split_session"}
        - "full_day": 夜盤 + 日盤合併為完整交易日 K 線（預設，最適合留倉波段回測）
        - "day_only": 僅取 08:45~13:45 日盤 K 線
        - "split_session": 拆為夜盤 (05:00) 與日盤 (13:45) 雙 K 線
    back_adjust : bool
        是否進行巴拿馬換月前複權調整（預設 True，強烈建議開啟以消除除權息換月假跳空）。
    cache_dir : str, optional
        自訂 Parquet 快取資料夾（未指定時在 Colab 自動存入 `/content/drive/MyDrive/mtx_quant_data`）。
    """
    data_id = "TX" if symbol.upper() == "TX" else "MTX"
    resolved_dir = resolve_cache_dir(cache_dir)
    raw_cache_file = resolved_dir / f"{data_id}_raw_futures_daily.parquet"

    raw_df = pd.DataFrame()
    if use_cache and not force_refresh and raw_cache_file.exists():
        cached = pd.read_parquet(raw_cache_file)
        if not cached.empty:
            cached_min = str(cached["date"].min())
            cached_max = str(cached["date"].max())
            # 若快取已涵蓋起始日，僅增量補抓最新幾天資料
            if cached_min <= start_date:
                incremental = fetch_finmind_futures_raw(
                    data_id=data_id,
                    start_date=cached_max,
                    end_date=end_date,
                    token=token,
                )
                if not incremental.empty:
                    raw_df = (
                        pd.concat([cached, incremental], ignore_index=True)
                        .drop_duplicates(subset=["date", "contract_date", "trading_session"], keep="last")
                        .sort_values(["date", "contract_date"])
                    )
                    raw_df.to_parquet(raw_cache_file, index=False)
                else:
                    raw_df = cached

    if raw_df.empty:
        raw_df = fetch_finmind_futures_raw(
            data_id=data_id,
            start_date=start_date,
            end_date=end_date,
            token=token,
        )
        if raw_df.empty:
            raise RuntimeError(f"無法從 FinMind 取得 {data_id} ({start_date} ~ {end_date}) 期貨資料。")
        if use_cache:
            raw_df.to_parquet(raw_cache_file, index=False)

    # 依指定日期範圍切片後組裝連續合約
    filtered = raw_df[raw_df["date"] >= start_date].copy()
    if end_date:
        filtered = filtered[filtered["date"] <= end_date].copy()

    session_bars = _aggregate_sessions(filtered, session_mode=session_mode)
    continuous_df = build_continuous_contract(session_bars, back_adjust=back_adjust)
    return continuous_df


def resample_kbars(df: pd.DataFrame, timeframe: str = "15min") -> pd.DataFrame:
    """將 1 分 K 資料（例如從永豐 Shioaji 匯出的 Parquet/CSV）重取樣為 5m / 15m / 60m K 線."""
    work = df.copy()
    if not isinstance(work.index, pd.DatetimeIndex):
        dt_col = next((c for c in ["ts", "datetime", "Datetime", "Date"] if c in work.columns), None)
        if not dt_col:
            raise ValueError("DataFrame 缺少時間索引或 datetime/ts 欄位。")
        work[dt_col] = pd.to_datetime(work[dt_col])
        work = work.set_index(dt_col)

    col_map = {c.lower(): c for c in work.columns}
    agg_rules = {
        col_map.get("open", "Open"): "first",
        col_map.get("high", "High"): "max",
        col_map.get("low", "Low"): "min",
        col_map.get("close", "Close"): "last",
    }
    if "volume" in col_map:
        agg_rules[col_map["volume"]] = "sum"

    resampled = work.resample(timeframe, label="right", closed="right").agg(agg_rules).dropna()
    resampled.columns = [c.capitalize() for c in resampled.columns]
    for raw_col, base_col in [("Raw_Open", "Open"), ("Raw_High", "High"), ("Raw_Low", "Low"), ("Raw_Close", "Close")]:
        if raw_col not in resampled.columns:
            resampled[raw_col] = resampled[base_col]
    if "is_rollover" not in resampled.columns:
        resampled["is_rollover"] = False
    return resampled
