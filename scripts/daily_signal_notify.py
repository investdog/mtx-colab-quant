#!/usr/bin/env python3
"""每日盤後小台指期 (MTX) 最新訊號計算與 LINE Messaging API 推播腳本."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.backtester import MTXBacktester
from src.config import get_contract_config
from src.data_loader import load_mtx_continuous
from src.notifier import format_mtx_signal_message, send_line_message
from src.strategies import STRATEGY_REGISTRY


def main() -> None:
    parser = argparse.ArgumentParser(description="計算最新 MTX 小台指期策略訊號並推播至 LINE")
    parser.add_argument("--symbol", default="MTX", choices=["MTX", "TX", "TMF"])
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--session", default="full_day", choices=["full_day", "day_only", "split_session"])
    parser.add_argument("--strategy", default="donchian_breakout", choices=list(STRATEGY_REGISTRY.keys()))
    parser.add_argument("--send-line", action="store_true", help="實際透過 LINE Messaging API 發送推播")
    args = parser.parse_args()

    cfg = get_contract_config(args.symbol)
    df = load_mtx_continuous(symbol=args.symbol, start_date=args.start, session_mode=args.session)
    strat_fn = STRATEGY_REGISTRY[args.strategy]
    strat_df = strat_fn(df)

    bt = MTXBacktester(config=cfg, initial_capital=600_000.0, contracts=1)
    result = bt.run(strat_df)

    msg = format_mtx_signal_message(result, strategy_name=args.strategy)
    print(msg)

    if args.send_line:
        res = send_line_message(msg, dry_run=False)
        print(f"\n✅ LINE 推播成功: {res}")
    else:
        print("\nℹ️ 目前為預覽模式 (dry-run)，加上 `--send-line` 即可實際發送至 LINE。")


if __name__ == "__main__":
    main()
