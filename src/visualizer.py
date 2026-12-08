"""Plotly 互動式量化回測圖表與參數熱力圖模組（支援 Google Colab 直接內嵌顯示與獨立 HTML 匯出）.

採用台灣期貨市場習慣之「紅漲綠跌」配色。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .backtester import BacktestResult


def plot_backtest_dashboard(
    result: BacktestResult,
    title: Optional[str] = None,
    save_html_path: Optional[str] = None,
) -> go.Figure:
    """建立三合一互動式回測儀表板（K線與進出場點 + 權益曲線 + 水下回撤圖）."""
    df = result.strategy_df
    eq = result.equity_df
    trades = result.trades_df
    m = result.metrics

    chart_title = title or (
        f"{result.config.name} 量化回測 | 淨利: NT${m['net_profit_ntd']:+,.0f} "
        f"({m['net_profit_points']:+,.0f} 點) | Sharpe: {m['sharpe_ratio']:.2f} | "
        f"MDD: {m['max_drawdown_pct']:.1f}% | 勝率: {m['win_rate_pct']:.1f}%"
    )

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.50, 0.30, 0.20],
        subplot_titles=(
            "連續近月 K 線・技術指標・多空進出場點（台股紅漲綠跌）",
            "帳戶權益曲線 (NT$) vs. 同口數買進持有基準",
            "水下回撤曲線 (Drawdown %)",
        ),
    )

    # 1. K 線圖（紅漲綠跌）
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="MTX 連續K線",
            increasing_line_color="#ef4444",
            decreasing_line_color="#10b981",
        ),
        row=1,
        col=1,
    )

    # 自動疊加價格尺度指標 (排除 RSI / ATR 等不同尺度的副圖指標)
    overlay_colors = ["#38bdf8", "#f59e0b", "#a78bfa", "#f472b6"]
    price_ind_cols = [
        c for c in df.columns if c.startswith("ind_") and not any(k in c for k in ["rsi", "atr"])
    ]
    for idx, col_name in enumerate(price_ind_cols):
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[col_name],
                mode="lines",
                name=col_name.replace("ind_", "").upper(),
                line=dict(width=1.4, color=overlay_colors[idx % len(overlay_colors)]),
            ),
            row=1,
            col=1,
        )

    # 標記進出場點
    if not trades.empty:
        long_entries = trades[trades["direction"] == "LONG"]
        short_entries = trades[trades["direction"] == "SHORT"]

        if not long_entries.empty:
            fig.add_trace(
                go.Scatter(
                    x=long_entries["entry_time"],
                    y=long_entries["entry_price"],
                    mode="markers",
                    name="做多進場 (LONG)",
                    marker=dict(symbol="triangle-up", size=11, color="#ef4444", line=dict(width=1, color="#ffffff")),
                    customdata=long_entries[["net_pnl_ntd", "points"]],
                    hovertemplate="做多進場 @ %{y:.0f}<br>該筆損益: NT$%{customdata[0]:+,.0f} (%{customdata[1]:+.0f}點)<extra></extra>",
                ),
                row=1,
                col=1,
            )

        if not short_entries.empty:
            fig.add_trace(
                go.Scatter(
                    x=short_entries["entry_time"],
                    y=short_entries["entry_price"],
                    mode="markers",
                    name="做空進場 (SHORT)",
                    marker=dict(symbol="triangle-down", size=11, color="#10b981", line=dict(width=1, color="#ffffff")),
                    customdata=short_entries[["net_pnl_ntd", "points"]],
                    hovertemplate="做空進場 @ %{y:.0f}<br>該筆損益: NT$%{customdata[0]:+,.0f} (%{customdata[1]:+.0f}點)<extra></extra>",
                ),
                row=1,
                col=1,
            )

        closed_trades = trades[trades["status"] == "CLOSED"]
        if not closed_trades.empty:
            fig.add_trace(
                go.Scatter(
                    x=closed_trades["exit_time"],
                    y=closed_trades["exit_price"],
                    mode="markers",
                    name="平倉出場 (EXIT)",
                    marker=dict(symbol="x", size=8, color="#eab308"),
                    customdata=closed_trades[["net_pnl_ntd", "points"]],
                    hovertemplate="平倉出場 @ %{y:.0f}<br>淨損益: NT$%{customdata[0]:+,.0f} (%{customdata[1]:+.0f}點)<extra></extra>",
                ),
                row=1,
                col=1,
            )

    # 2. 權益曲線 vs 買進持有
    fig.add_trace(
        go.Scatter(
            x=eq.index,
            y=eq["Equity"],
            mode="lines",
            name="策略權益 (NT$)",
            line=dict(color="#38bdf8", width=2.2),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=eq.index,
            y=eq["Benchmark_Equity"],
            mode="lines",
            name="買進持有同口數基準",
            line=dict(color="#94a3b8", width=1.3, dash="dot"),
        ),
        row=2,
        col=1,
    )

    # 3. 水下回撤圖
    fig.add_trace(
        go.Scatter(
            x=eq.index,
            y=eq["Drawdown_Pct"],
            mode="lines",
            fill="tozeroy",
            name="回撤 (%)",
            line=dict(color="#f43f5e", width=1.5),
            fillcolor="rgba(244, 63, 94, 0.25)",
        ),
        row=3,
        col=1,
    )

    fig.update_layout(
        title=dict(text=chart_title, font=dict(size=16)),
        template="plotly_dark",
        height=860,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=60, r=30, t=90, b=40),
    )
    fig.update_yaxes(title_text="指數點位", row=1, col=1)
    fig.update_yaxes(title_text="權益 (NT$)", row=2, col=1)
    fig.update_yaxes(title_text="MDD (%)", row=3, col=1)

    if save_html_path:
        out_path = Path(save_html_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(out_path), include_plotlyjs="cdn")

    return fig


def plot_param_heatmap(
    grid_df: pd.DataFrame,
    x_col: str,
    y_col: str,
    metric_col: str = "sharpe_ratio",
    title: Optional[str] = None,
    save_html_path: Optional[str] = None,
) -> go.Figure:
    """繪製雙參數網格最佳化熱力圖，協助尋找穩健的「參數高原」而非單一過擬合孤島."""
    pivot = grid_df.pivot(index=y_col, columns=x_col, values=metric_col)
    pivot = pivot.sort_index(ascending=True)

    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=[str(c) for c in pivot.columns],
            y=[str(r) for r in pivot.index],
            colorscale="RdYlGn",
            text=[[f"{val:.2f}" if pd.notna(val) else "" for val in row] for row in pivot.values],
            texttemplate="%{text}",
            colorbar=dict(title=metric_col),
        )
    )
    fig.update_layout(
        title=title or f"參數穩定度熱力圖 ({y_col} vs {x_col} → {metric_col})",
        xaxis_title=x_col,
        yaxis_title=y_col,
        template="plotly_dark",
        height=480,
    )

    if save_html_path:
        out_path = Path(save_html_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(out_path), include_plotlyjs="cdn")

    return fig
