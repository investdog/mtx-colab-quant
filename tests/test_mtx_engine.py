"""小台指期 (MTX) 資料組裝、換月價差前複權與點數回測引擎單元測試."""

from __future__ import annotations

import pandas as pd
import pytest

from src.backtester import MTXBacktester
from src.config import get_contract_config
from src.data_loader import _aggregate_sessions, build_continuous_contract


def test_mtx_cost_and_tax_calculation() -> None:
    """驗證小台指 50 元/點、十萬分之二期交稅與滑價計算."""
    cfg = get_contract_config("MTX", fee_per_side=20.0, tax_rate=0.00002, slippage_points=1.0)
    # 指數 20,000 點 -> 合約價值 1,000,000 -> 期交稅 20 元 + 手續費 20 元 + 滑價 1點(50元) = 90 元
    assert cfg.calc_side_cost_ntd(20_000.0, contracts=1) == 90.0
    assert cfg.calc_side_cost_ntd(20_000.0, contracts=2) == 180.0


def test_session_aggregation_and_panama_back_adjust() -> None:
    """驗證夜盤+日盤全盤合併、排除週選/價差單，以及換月逆價差巴拿馬前複權."""
    raw = pd.DataFrame(
        [
            # Day 1: 202607 近月 (夜盤開 23100, 日盤收 23000) + 價差單與週小台雜訊
            {"date": "2026-07-15", "contract_date": "202607", "trading_session": "after_market", "open": 23100, "max": 23150, "min": 23020, "close": 23050, "volume": 50000, "open_interest": 0, "settlement_price": 0},
            {"date": "2026-07-15", "contract_date": "202607", "trading_session": "position", "open": 23040, "max": 23080, "min": 22950, "close": 23000, "volume": 80000, "open_interest": 25000, "settlement_price": 23000},
            {"date": "2026-07-15", "contract_date": "202608", "trading_session": "position", "open": 22840, "max": 22880, "min": 22750, "close": 22800, "volume": 10000, "open_interest": 8000, "settlement_price": 22800},
            {"date": "2026-07-15", "contract_date": "202607/202608", "trading_session": "position", "open": -200, "max": -190, "min": -210, "close": -200, "volume": 500, "open_interest": 0, "settlement_price": 0},
            {"date": "2026-07-15", "contract_date": "202607W4", "trading_session": "position", "open": 22990, "max": 23010, "min": 22900, "close": 22950, "volume": 3000, "open_interest": 1000, "settlement_price": 22950},
            # Day 2 (換月後 202608 成為近月，實際從 22800 漲到 22860，真實現貨漲 +60 點)
            {"date": "2026-07-16", "contract_date": "202608", "trading_session": "after_market", "open": 22810, "max": 22850, "min": 22790, "close": 22830, "volume": 45000, "open_interest": 0, "settlement_price": 0},
            {"date": "2026-07-16", "contract_date": "202608", "trading_session": "position", "open": 22835, "max": 22890, "min": 22820, "close": 22860, "volume": 75000, "open_interest": 28000, "settlement_price": 22860},
        ]
    )

    agg = _aggregate_sessions(raw, session_mode="full_day")
    cont = build_continuous_contract(agg, back_adjust=True)

    assert len(cont) == 2
    assert list(cont["contract_date"]) == ["202607", "202608"]
    # Day 1 合併全盤：Open 應為夜盤開盤 23100，High 23150，Low 22950，Raw_Close 23000
    assert cont["Raw_Open"].iloc[0] == 23100.0
    assert cont["Raw_High"].iloc[0] == 23150.0
    assert cont["Raw_Low"].iloc[0] == 22950.0
    assert cont["Raw_Close"].iloc[0] == 23000.0
    # 換月逆價差 roll_gap = 22800 - 23000 = -200，前複權後 Day 1 Close 應平移為 22800，使 Day 2 Close - Day 1 Close = +60 點！
    assert bool(cont["is_rollover"].iloc[1]) is True
    assert cont["roll_gap"].iloc[1] == -200.0
    assert cont["Close"].iloc[0] == 22800.0
    assert cont["Close"].iloc[1] - cont["Close"].iloc[0] == pytest.approx(60.0)


def test_backtester_next_open_no_lookahead_and_exact_pnl() -> None:
    """驗證 next_open 成交無未來函數，且逐日盯市權益與已平倉交易損益完全吻合."""
    idx = pd.date_range("2026-01-01", periods=5, freq="D")
    df = pd.DataFrame(
        {
            "Open": [20000.0, 20050.0, 20120.0, 20200.0, 20180.0],
            "High": [20060.0, 20150.0, 20220.0, 20250.0, 20210.0],
            "Low": [19980.0, 20020.0, 20100.0, 20150.0, 20100.0],
            "Close": [20040.0, 20100.0, 20190.0, 20170.0, 20150.0],
            "Raw_Open": [20000.0, 20050.0, 20120.0, 20200.0, 20180.0],
            "Raw_Close": [20040.0, 20100.0, 20190.0, 20170.0, 20150.0],
            "is_rollover": [False, False, False, False, False],
            "contract_date": ["202601"] * 5,
            # Day 0 收盤發出做多訊號 -> Day 1 Open (20050) 進場
            # Day 2 收盤發出平倉訊號 -> Day 3 Open (20200) 出場 -> 獲利 +150 點 = +7,500 元
            "signal": [1, 1, 0, 0, 0],
        },
        index=idx,
    )

    cfg = get_contract_config("MTX", fee_per_side=20.0, tax_rate=0.0, slippage_points=0.0)
    bt = MTXBacktester(config=cfg, initial_capital=300_000.0, contracts=1, fill_at="next_open")
    res = bt.run(df)

    assert len(res.trades_df) == 1
    trade = res.trades_df.iloc[0]
    assert trade["entry_price"] == 20050.0
    assert trade["exit_price"] == 20200.0
    assert trade["points"] == 150.0
    assert trade["gross_pnl_ntd"] == 7500.0
    assert trade["cost_ntd"] == 40.0
    assert trade["net_pnl_ntd"] == 7460.0
    assert res.metrics["final_equity"] == 307_460.0
