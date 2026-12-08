#!/usr/bin/env python3
"""小台指期 (MTX) 命令列一鍵回測與多策略排行榜腳本.

可直接於本地終端機執行，或搭配 Google Colab CLI 丟上雲端執行：
    colab new -s mtx
    colab install -s mtx -r requirements.txt
    colab upload -s mtx . /content/mtx-colab-quant
    colab exec -s mtx -f scripts/run_backtest_cli.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd

from src.backtester import MTXBacktester, grid_search_optimize
from src.config import get_contract_config
from src.data_loader import load_mtx_continuous
from src.strategies import (
    STRATEGY_REGISTRY,
    donchian_breakout_strategy,
    ema_atr_trend_strategy,
)
from src.visualizer import plot_backtest_dashboard, plot_param_heatmap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="小台指期 (MTX) 多策略回測與互動報表產生器")
    parser.add_argument("--symbol", default="MTX", choices=["MTX", "TX", "TMF"], help="期貨商品代碼 (預設: MTX)")
    parser.add_argument("--start", default="2023-01-01", help="回測起始日期 YYYY-MM-DD")
    parser.add_argument(
        "--session",
        default="full_day",
        choices=["full_day", "day_only", "split_session"],
        help="K線時段模式：full_day(日夜合併) / day_only(僅日盤) / split_session(日夜雙K)",
    )
    parser.add_argument("--capital", type=float, default=600_000.0, help="初始權益資金 (預設: 600000 NT$，約 3.4 倍原始保證金)")
    parser.add_argument("--contracts", type=int, default=1, help="每次下單口數 (預設: 1 口)")
    parser.add_argument("--strategy", default="donchian_breakout", choices=list(STRATEGY_REGISTRY.keys()))
    parser.add_argument("--output-dir", default="outputs", help="HTML 互動圖表輸出資料夾")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_contract_config(args.symbol)
    print(f"📥 正在載入 {cfg.name} ({args.start} 起, 模式={args.session}) 連續近月合約...")
    df = load_mtx_continuous(symbol=args.symbol, start_date=args.start, session_mode=args.session)
    print(
        f"✅ 載入完成！共 {len(df)} 根 K 棒 | 最新日期: {str(df.index[-1])[:16]} | "
        f"最新近月合約: {df['contract_date'].iloc[-1]} | 收盤點位: {df['Raw_Close'].iloc[-1]:,.0f} 點 "
        f"(期間換月 {int(df['is_rollover'].sum())} 次)\n"
    )

    bt = MTXBacktester(config=cfg, initial_capital=args.capital, contracts=args.contracts, fill_at="next_open")

    # 1. 四大內建策略橫向評比排行榜
    leaderboard = []
    results_map = {}
    for name, fn in STRATEGY_REGISTRY.items():
        strat_df = fn(df)
        res = bt.run(strat_df)
        results_map[name] = res
        m = res.metrics
        leaderboard.append(
            {
                "策略名稱": name,
                "總淨利(NT$)": int(m["net_profit_ntd"]),
                "獲利點數": m["net_profit_points"],
                "年化報酬(%)": m["cagr_pct"],
                "MDD(%)": m["max_drawdown_pct"],
                "Sharpe": m["sharpe_ratio"],
                "勝率(%)": m["win_rate_pct"],
                "獲利因子": m["profit_factor"],
                "交易次數": m["total_trades"],
            }
        )

    lb_df = pd.DataFrame(leaderboard).sort_values("Sharpe", ascending=False).reset_index(drop=True)
    print("🏆 【小台指期四大策略橫向評比排行榜】")
    print(lb_df.to_string(index=False))
    print()

    # 2. 輸出指定主力策略詳細摘要與 HTML 互動儀表板
    chosen_res = results_map[args.strategy]
    print(f"📊 【主力策略詳細報告：{args.strategy}】")
    print(chosen_res.summary_series().to_string())
    print()

    out_dir = Path(args.output_dir)
    dash_path = out_dir / f"{args.symbol.lower()}_{args.strategy}_dashboard.html"
    plot_backtest_dashboard(chosen_res, save_html_path=str(dash_path))

    # 3. 示範雙參數網格最佳化與熱力圖
    if args.strategy == "donchian_breakout":
        grid_df = grid_search_optimize(
            df,
            strategy_fn=donchian_breakout_strategy,
            param_grid={"entry_period": [10, 15, 20, 25, 30, 40], "exit_period": [5, 8, 10, 15, 20]},
            backtester=bt,
            constraint_fn=lambda p: p["exit_period"] < p["entry_period"],
        )
        x_col, y_col = "entry_period", "exit_period"
    else:
        grid_df = grid_search_optimize(
            df,
            strategy_fn=ema_atr_trend_strategy,
            param_grid={"fast_period": [5, 8, 10, 15, 20], "slow_period": [20, 30, 40, 50, 60]},
            backtester=bt,
            constraint_fn=lambda p: p["fast_period"] < p["slow_period"],
        )
        x_col, y_col = "slow_period", "fast_period"

    heat_path = out_dir / f"{args.symbol.lower()}_param_heatmap.html"
    plot_param_heatmap(grid_df, x_col=x_col, y_col=y_col, metric_col="sharpe_ratio", save_html_path=str(heat_path))
    print(f"💾 互動式 K 線回測報表已儲存至: {dash_path}")
    print(f"💾 參數最佳化熱力圖已儲存至  : {heat_path}")


if __name__ == "__main__":
    main()
