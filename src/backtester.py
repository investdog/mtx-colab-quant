"""台指期貨 (小台 MTX / 大台 TX / 微台 TMF) 專屬精準點數與保證金回測引擎.

核心設計特色：
1. 真實期貨損益結構：`點數價差 × 每點價值 (小台 50 元) × 口數`
2. 真實台指期摩擦成本：
   - 單邊固定手續費（如 20 元/口）
   - 期貨交易稅（以當日原始未調整成交點位 `Raw_Price × 50 × 0.00002` 四捨五入計算）
   - 單邊滑價點數（如 1 點 = 50 元/口）
   - 跨月結算留倉轉倉成本（`is_rollover=True` 且持倉時自動扣除一買一賣轉倉摩擦）
3. 預設 `fill_at="next_open"`（訊號收盤確認、次根開盤價進出場），嚴格防止未來函數
4. 支援雙參數網格尋優 (`grid_search_optimize`) 與滾動視窗樣本外驗證 (`walk_forward_validate`)
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Callable, Dict, List, Literal, Optional

import numpy as np
import pandas as pd

from .config import CONTRACT_SPECS, FuturesConfig


@dataclass
class BacktestResult:
    """單次回測完整輸出結果."""

    config: FuturesConfig
    initial_capital: float
    contracts: int
    equity_df: pd.DataFrame          # 逐根 K 棒權益數、持倉口數、當期損益、回撤曲線
    trades_df: pd.DataFrame          # 每筆已平倉/結算交易明細表
    metrics: Dict[str, Any]          # 彙總績效指標字典
    strategy_df: pd.DataFrame        # 含技術指標與原始訊號的 K 線資料

    def summary_series(self) -> pd.Series:
        """回傳易讀的中文績效摘要 Series（適合在 Colab 直接顯示）."""
        m = self.metrics
        return pd.Series(
            {
                "交易商品": f"{self.config.name} ({self.config.point_value} 元/點)",
                "回測區間": f"{m['start_date']} ~ {m['end_date']} ({m['total_bars']} 根 K 棒)",
                "初始資金 (NT$)": f"{self.initial_capital:,.0f}",
                "期末權益 (NT$)": f"{m['final_equity']:,.0f}",
                "總淨利 (NT$)": f"{m['net_profit_ntd']:+,.0f} ({m['total_return_pct']:+.2f}%)",
                "累積淨獲利點數": f"{m['net_profit_points']:+,.1f} 點 (每口)",
                "年化報酬率 (CAGR)": f"{m['cagr_pct']:+.2f}%",
                "最大回撤 (MDD)": f"{m['max_drawdown_ntd']:,.0f} NT$ ({m['max_drawdown_pct']:.2f}%)",
                "夏普比率 (Sharpe)": f"{m['sharpe_ratio']:.2f}",
                "索提諾比率 (Sortino)": f"{m['sortino_ratio']:.2f}",
                "卡瑪比率 (Calmar)": f"{m['calmar_ratio']:.2f}",
                "總交易次數": f"{m['total_trades']} 筆 (多 {m['long_trades']} / 空 {m['short_trades']})",
                "整體勝率 (Win Rate)": f"{m['win_rate_pct']:.1f}% (多 {m['long_win_rate_pct']:.1f}% / 空 {m['short_win_rate_pct']:.1f}%)",
                "獲利因子 (Profit Factor)": f"{m['profit_factor']:.2f}",
                "平均每筆淨利 (NT$)": f"{m['avg_trade_ntd']:+,.0f}",
                "總交易摩擦成本 (手續費+稅+滑價)": f"{m['total_cost_ntd']:,.0f} NT$",
                "低於維持保證金次數": f"{m['margin_call_bars']} 次",
            }
        )


class MTXBacktester:
    """台指期貨點數/口數精準回測器."""

    def __init__(
        self,
        config: Optional[FuturesConfig] = None,
        initial_capital: float = 600_000.0,
        contracts: int = 1,
        fill_at: Literal["next_open", "close"] = "next_open",
        bars_per_year: Optional[int] = None,
    ) -> None:
        self.config = config or CONTRACT_SPECS["MTX"]
        self.initial_capital = float(initial_capital)
        self.contracts = int(contracts)
        self.fill_at = fill_at
        self.bars_per_year = bars_per_year

    def _infer_bars_per_year(self, index: pd.Index) -> float:
        if self.bars_per_year is not None:
            return float(self.bars_per_year)
        if isinstance(index, pd.DatetimeIndex) and len(index) > 5:
            span_days = max((index[-1] - index[0]).total_seconds() / 86400.0, 1.0)
            years = span_days / 365.25
            if years > 0:
                return max(len(index) / years, 1.0)
        return 245.0

    def run(self, strategy_df: pd.DataFrame) -> BacktestResult:
        """對已附加 `signal` (-1, 0, +1) 欄位的 K 線 DataFrame 執行逐根盯市 (Mark-to-Market) 回測."""
        if "signal" not in strategy_df.columns:
            raise ValueError("傳入的 DataFrame 缺少 `signal` 欄位，請先執行策略函式。")
        if len(strategy_df) < 3:
            raise ValueError("K 線資料筆數過少，無法執行回測。")

        df = strategy_df.copy()
        n = len(df)
        pv = float(self.config.point_value)
        qty = self.contracts

        open_p = df["Open"].to_numpy(dtype=float)
        close_p = df["Close"].to_numpy(dtype=float)
        raw_open = df["Raw_Open"].to_numpy(dtype=float) if "Raw_Open" in df.columns else open_p
        raw_close = df["Raw_Close"].to_numpy(dtype=float) if "Raw_Close" in df.columns else close_p
        is_roll = df["is_rollover"].to_numpy(dtype=bool) if "is_rollover" in df.columns else np.zeros(n, dtype=bool)
        contracts_col = (
            df["contract_date"].astype(str).to_numpy() if "contract_date" in df.columns else np.repeat("CONT", n)
        )
        sig = np.sign(df["signal"].to_numpy(dtype=float)).astype(int)

        bar_gross_pnl = np.zeros(n, dtype=float)
        bar_cost = np.zeros(n, dtype=float)
        bar_net_pnl = np.zeros(n, dtype=float)
        held_pos = np.zeros(n, dtype=int)
        equity = np.zeros(n, dtype=float)
        margin_call = np.zeros(n, dtype=bool)

        trades: List[Dict[str, Any]] = []
        active_trade: Optional[Dict[str, Any]] = None
        cur_equity = self.initial_capital
        cur_pos = 0  # 以簽號口數表示 (+qty, 0, -qty)

        dts = df.index.to_numpy()

        for i in range(n):
            if self.fill_at == "next_open":
                # 1. 前一收盤 -> 今日開盤的隔夜持倉損益
                if i > 0 and cur_pos != 0:
                    overnight_pnl = cur_pos * (open_p[i] - close_p[i - 1]) * pv
                    bar_gross_pnl[i] += overnight_pnl

                # 2. 若今日為換月首日且仍持有舊倉，計算結算轉倉摩擦成本（一平一開）
                if i > 0 and is_roll[i] and cur_pos != 0 and self.config.charge_rollover_cost:
                    roll_fee = 2.0 * self.config.calc_side_cost_ntd(raw_open[i], abs(cur_pos))
                    bar_cost[i] += roll_fee
                    if active_trade is not None:
                        active_trade["cost_ntd"] += roll_fee
                        active_trade["rollovers"] += 1

                # 3. 執行前一根收盤確認的目標訊號 sig[i-1]，於今日開盤價成交
                target_pos = ( int(sig[i - 1]) * qty ) if i > 0 else 0
                if target_pos != cur_pos:
                    # 先平掉既有部位
                    if cur_pos != 0 and active_trade is not None:
                        exit_cost = self.config.calc_side_cost_ntd(raw_open[i], abs(cur_pos))
                        bar_cost[i] += exit_cost
                        direction = 1 if cur_pos > 0 else -1
                        pts = direction * (open_p[i] - active_trade["entry_price"])
                        gross_ntd = pts * pv * abs(cur_pos)
                        total_trade_cost = active_trade["cost_ntd"] + exit_cost
                        trades.append(
                            {
                                "entry_time": active_trade["entry_time"],
                                "exit_time": dts[i],
                                "contract": active_trade["contract"],
                                "direction": "LONG" if direction > 0 else "SHORT",
                                "contracts": abs(cur_pos),
                                "entry_price": round(active_trade["entry_price"], 1),
                                "exit_price": round(float(open_p[i]), 1),
                                "raw_entry_price": round(active_trade["raw_entry_price"], 1),
                                "raw_exit_price": round(float(raw_open[i]), 1),
                                "points": round(float(pts), 1),
                                "gross_pnl_ntd": round(float(gross_ntd), 0),
                                "cost_ntd": round(float(total_trade_cost), 0),
                                "net_pnl_ntd": round(float(gross_ntd - total_trade_cost), 0),
                                "holding_bars": i - active_trade["entry_idx"],
                                "rollovers": active_trade["rollovers"],
                                "status": "CLOSED",
                            }
                        )
                        active_trade = None

                    # 再建立新方向部位
                    if target_pos != 0:
                        entry_cost = self.config.calc_side_cost_ntd(raw_open[i], abs(target_pos))
                        bar_cost[i] += entry_cost
                        active_trade = {
                            "entry_idx": i,
                            "entry_time": dts[i],
                            "contract": contracts_col[i],
                            "entry_price": float(open_p[i]),
                            "raw_entry_price": float(raw_open[i]),
                            "cost_ntd": entry_cost,
                            "rollovers": 0,
                        }
                    cur_pos = target_pos

                # 4. 今日開盤 -> 今日收盤的盤中持倉損益
                if cur_pos != 0:
                    intraday_pnl = cur_pos * (close_p[i] - open_p[i]) * pv
                    bar_gross_pnl[i] += intraday_pnl

            else:
                # fill_at == "close": 前一收盤 -> 今日收盤持倉損益，收盤時切換部位
                if i > 0 and cur_pos != 0:
                    bar_gross_pnl[i] += cur_pos * (close_p[i] - close_p[i - 1]) * pv
                    if is_roll[i] and self.config.charge_rollover_cost:
                        roll_fee = 2.0 * self.config.calc_side_cost_ntd(raw_close[i], abs(cur_pos))
                        bar_cost[i] += roll_fee
                        if active_trade is not None:
                            active_trade["cost_ntd"] += roll_fee
                            active_trade["rollovers"] += 1

                target_pos = int(sig[i]) * qty
                if target_pos != cur_pos:
                    if cur_pos != 0 and active_trade is not None:
                        exit_cost = self.config.calc_side_cost_ntd(raw_close[i], abs(cur_pos))
                        bar_cost[i] += exit_cost
                        direction = 1 if cur_pos > 0 else -1
                        pts = direction * (close_p[i] - active_trade["entry_price"])
                        gross_ntd = pts * pv * abs(cur_pos)
                        total_trade_cost = active_trade["cost_ntd"] + exit_cost
                        trades.append(
                            {
                                "entry_time": active_trade["entry_time"],
                                "exit_time": dts[i],
                                "contract": active_trade["contract"],
                                "direction": "LONG" if direction > 0 else "SHORT",
                                "contracts": abs(cur_pos),
                                "entry_price": round(active_trade["entry_price"], 1),
                                "exit_price": round(float(close_p[i]), 1),
                                "raw_entry_price": round(active_trade["raw_entry_price"], 1),
                                "raw_exit_price": round(float(raw_close[i]), 1),
                                "points": round(float(pts), 1),
                                "gross_pnl_ntd": round(float(gross_ntd), 0),
                                "cost_ntd": round(float(total_trade_cost), 0),
                                "net_pnl_ntd": round(float(gross_ntd - total_trade_cost), 0),
                                "holding_bars": i - active_trade["entry_idx"],
                                "rollovers": active_trade["rollovers"],
                                "status": "CLOSED",
                            }
                        )
                        active_trade = None

                    if target_pos != 0:
                        entry_cost = self.config.calc_side_cost_ntd(raw_close[i], abs(target_pos))
                        bar_cost[i] += entry_cost
                        active_trade = {
                            "entry_idx": i,
                            "entry_time": dts[i],
                            "contract": contracts_col[i],
                            "entry_price": float(close_p[i]),
                            "raw_entry_price": float(raw_close[i]),
                            "cost_ntd": entry_cost,
                            "rollovers": 0,
                        }
                    cur_pos = target_pos

            bar_net_pnl[i] = bar_gross_pnl[i] - bar_cost[i]
            cur_equity += bar_net_pnl[i]
            equity[i] = cur_equity
            held_pos[i] = cur_pos

            if cur_pos != 0 and cur_equity < (self.config.maintenance_margin * abs(cur_pos)):
                margin_call[i] = True

        # 若回測結束時仍有未平倉部位，記錄一筆 OPEN 狀態供檢視（不重複扣出場手續費，浮動損益已反映於 equity）
        if cur_pos != 0 and active_trade is not None:
            direction = 1 if cur_pos > 0 else -1
            pts = direction * (close_p[-1] - active_trade["entry_price"])
            gross_ntd = pts * pv * abs(cur_pos)
            trades.append(
                {
                    "entry_time": active_trade["entry_time"],
                    "exit_time": dts[-1],
                    "contract": active_trade["contract"],
                    "direction": "LONG" if direction > 0 else "SHORT",
                    "contracts": abs(cur_pos),
                    "entry_price": round(active_trade["entry_price"], 1),
                    "exit_price": round(float(close_p[-1]), 1),
                    "raw_entry_price": round(active_trade["raw_entry_price"], 1),
                    "raw_exit_price": round(float(raw_close[-1]), 1),
                    "points": round(float(pts), 1),
                    "gross_pnl_ntd": round(float(gross_ntd), 0),
                    "cost_ntd": round(float(active_trade["cost_ntd"]), 0),
                    "net_pnl_ntd": round(float(gross_ntd - active_trade["cost_ntd"]), 0),
                    "holding_bars": (n - 1) - active_trade["entry_idx"],
                    "rollovers": active_trade["rollovers"],
                    "status": "OPEN",
                }
            )

        running_peak = np.maximum.accumulate(np.maximum(equity, self.initial_capital))
        dd_ntd = equity - running_peak
        dd_pct = np.where(running_peak > 0, (dd_ntd / running_peak) * 100.0, 0.0)

        # 建立大盤單純買進持有 1 口多單基準線（同口數點值比較）
        bh_equity = self.initial_capital + (close_p - close_p[0]) * pv * qty

        equity_df = pd.DataFrame(
            {
                "Close": close_p,
                "Raw_Close": raw_close,
                "Position": held_pos,
                "Gross_PnL": bar_gross_pnl,
                "Cost": bar_cost,
                "Net_PnL": bar_net_pnl,
                "Equity": equity,
                "Benchmark_Equity": bh_equity,
                "Drawdown_NTD": dd_ntd,
                "Drawdown_Pct": dd_pct,
                "Margin_Call": margin_call,
            },
            index=df.index,
        )

        trades_df = pd.DataFrame(trades)
        metrics = self._compute_metrics(equity_df, trades_df)
        return BacktestResult(
            config=self.config,
            initial_capital=self.initial_capital,
            contracts=self.contracts,
            equity_df=equity_df,
            trades_df=trades_df,
            metrics=metrics,
            strategy_df=df,
        )

    def _compute_metrics(self, equity_df: pd.DataFrame, trades_df: pd.DataFrame) -> Dict[str, Any]:
        ann_factor = self._infer_bars_per_year(equity_df.index)
        final_eq = float(equity_df["Equity"].iloc[-1])
        net_ntd = final_eq - self.initial_capital
        net_pts = net_ntd / (self.config.point_value * max(self.contracts, 1))
        total_ret_pct = (net_ntd / self.initial_capital) * 100.0

        prev_eq = equity_df["Equity"].shift(1).fillna(self.initial_capital)
        bar_rets = equity_df["Net_PnL"] / prev_eq.replace(0.0, np.nan)
        bar_rets = bar_rets.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        years = max(len(equity_df) / ann_factor, 1.0 / ann_factor)
        if final_eq > 0 and self.initial_capital > 0:
            cagr_pct = ((final_eq / self.initial_capital) ** (1.0 / years) - 1.0) * 100.0
        else:
            cagr_pct = -100.0

        ret_std = float(bar_rets.std(ddof=1)) if len(bar_rets) > 1 else 0.0
        sharpe = float((bar_rets.mean() / ret_std) * np.sqrt(ann_factor)) if ret_std > 1e-12 else 0.0

        downside = bar_rets[bar_rets < 0]
        down_std = float(np.sqrt((downside**2).mean())) if len(downside) > 0 else 0.0
        sortino = float((bar_rets.mean() / down_std) * np.sqrt(ann_factor)) if down_std > 1e-12 else 0.0

        mdd_ntd = float(equity_df["Drawdown_NTD"].min())
        mdd_pct = float(equity_df["Drawdown_Pct"].min())
        calmar = float(cagr_pct / abs(mdd_pct)) if abs(mdd_pct) > 1e-9 else 0.0

        total_trades = len(trades_df)
        if total_trades > 0:
            wins = trades_df[trades_df["net_pnl_ntd"] > 0]
            losses = trades_df[trades_df["net_pnl_ntd"] <= 0]
            win_rate = (len(wins) / total_trades) * 100.0
            gross_win = float(wins["net_pnl_ntd"].sum())
            gross_loss = abs(float(losses["net_pnl_ntd"].sum()))
            pf = (gross_win / gross_loss) if gross_loss > 0 else (99.9 if gross_win > 0 else 0.0)
            avg_trade = float(trades_df["net_pnl_ntd"].mean())

            long_df = trades_df[trades_df["direction"] == "LONG"]
            short_df = trades_df[trades_df["direction"] == "SHORT"]
            long_wr = (len(long_df[long_df["net_pnl_ntd"] > 0]) / len(long_df) * 100.0) if len(long_df) else 0.0
            short_wr = (len(short_df[short_df["net_pnl_ntd"] > 0]) / len(short_df) * 100.0) if len(short_df) else 0.0
            long_cnt = len(long_df)
            short_cnt = len(short_df)
        else:
            win_rate = pf = avg_trade = long_wr = short_wr = 0.0
            long_cnt = short_cnt = 0

        return {
            "start_date": str(equity_df.index[0])[:10],
            "end_date": str(equity_df.index[-1])[:10],
            "total_bars": len(equity_df),
            "final_equity": round(final_eq, 0),
            "net_profit_ntd": round(net_ntd, 0),
            "net_profit_points": round(net_pts, 1),
            "total_return_pct": round(total_ret_pct, 2),
            "cagr_pct": round(cagr_pct, 2),
            "max_drawdown_ntd": round(mdd_ntd, 0),
            "max_drawdown_pct": round(mdd_pct, 2),
            "sharpe_ratio": round(sharpe, 3),
            "sortino_ratio": round(sortino, 3),
            "calmar_ratio": round(calmar, 3),
            "total_trades": total_trades,
            "long_trades": long_cnt,
            "short_trades": short_cnt,
            "win_rate_pct": round(win_rate, 2),
            "long_win_rate_pct": round(long_wr, 2),
            "short_win_rate_pct": round(short_wr, 2),
            "profit_factor": round(pf, 3),
            "avg_trade_ntd": round(avg_trade, 0),
            "total_cost_ntd": round(float(equity_df["Cost"].sum()), 0),
            "margin_call_bars": int(equity_df["Margin_Call"].sum()),
        }


def grid_search_optimize(
    df: pd.DataFrame,
    strategy_fn: Callable[..., pd.DataFrame],
    param_grid: Dict[str, List[Any]],
    backtester: Optional[MTXBacktester] = None,
    fixed_kwargs: Optional[Dict[str, Any]] = None,
    constraint_fn: Optional[Callable[[Dict[str, Any]], bool]] = None,
    sort_by: str = "sharpe_ratio",
) -> pd.DataFrame:
    """網格參數最佳化：適合在 Google Colab 快速掃描數百組參數並繪製熱力圖."""
    bt = backtester or MTXBacktester()
    base_kwargs = fixed_kwargs or {}
    keys = list(param_grid.keys())
    records: List[Dict[str, Any]] = []

    for values in product(*(param_grid[k] for k in keys)):
        params = dict(zip(keys, values))
        if constraint_fn is not None and not constraint_fn(params):
            continue
        strat_df = strategy_fn(df, **params, **base_kwargs)
        res = bt.run(strat_df)
        row = {**params}
        row.update(
            {
                "net_profit_ntd": res.metrics["net_profit_ntd"],
                "net_profit_points": res.metrics["net_profit_points"],
                "total_return_pct": res.metrics["total_return_pct"],
                "max_drawdown_pct": res.metrics["max_drawdown_pct"],
                "sharpe_ratio": res.metrics["sharpe_ratio"],
                "calmar_ratio": res.metrics["calmar_ratio"],
                "win_rate_pct": res.metrics["win_rate_pct"],
                "profit_factor": res.metrics["profit_factor"],
                "total_trades": res.metrics["total_trades"],
            }
        )
        records.append(row)

    out_df = pd.DataFrame(records)
    if not out_df.empty and sort_by in out_df.columns:
        out_df = out_df.sort_values(sort_by, ascending=False).reset_index(drop=True)
    return out_df


def walk_forward_validate(
    df: pd.DataFrame,
    strategy_fn: Callable[..., pd.DataFrame],
    param_grid: Dict[str, List[Any]],
    train_bars: int = 250,
    test_bars: int = 80,
    backtester: Optional[MTXBacktester] = None,
    fixed_kwargs: Optional[Dict[str, Any]] = None,
    constraint_fn: Optional[Callable[[Dict[str, Any]], bool]] = None,
    optimize_metric: str = "sharpe_ratio",
) -> Dict[str, Any]:
    """滾動視窗樣本外驗證 (Walk-Forward Analysis)，檢驗策略是否過度擬合.

    將歷史資料切分為連續的 [In-Sample 訓練期 -> Out-of-Sample 測試期]，
    每次僅用訓練期挑出最佳參數，套用在未知的測試期上，最後串接所有測試期真實損益。
    """
    bt = backtester or MTXBacktester()
    base_kwargs = fixed_kwargs or {}
    n = len(df)
    if n < train_bars + test_bars:
        raise ValueError(f"資料總筆數 ({n}) 小於 train_bars ({train_bars}) + test_bars ({test_bars})。")

    folds: List[Dict[str, Any]] = []
    oos_signals = pd.Series(0, index=df.index, dtype=int)
    first_oos_idx = train_bars

    start = 0
    while start + train_bars < n:
        train_end = start + train_bars
        test_end = min(train_end + test_bars, n)
        train_slice = df.iloc[start:train_end]

        grid_df = grid_search_optimize(
            train_slice,
            strategy_fn=strategy_fn,
            param_grid=param_grid,
            backtester=bt,
            fixed_kwargs=base_kwargs,
            constraint_fn=constraint_fn,
            sort_by=optimize_metric,
        )
        best_row = grid_df.iloc[0]
        best_params = {k: best_row[k] for k in param_grid.keys()}
        # 還原整數型別參數
        for k, vals in param_grid.items():
            if all(isinstance(v, int) for v in vals):
                best_params[k] = int(best_params[k])

        # 帶入前置暖機視窗計算指標，但僅擷取 [train_end : test_end] 樣本外區間訊號
        eval_slice = df.iloc[start:test_end]
        eval_strat = strategy_fn(eval_slice, **best_params, **base_kwargs)
        oos_part = eval_strat["signal"].iloc[train_bars:]
        oos_signals.loc[oos_part.index] = oos_part.astype(int)

        oos_bt = bt.run(eval_strat.iloc[train_bars:]) if len(oos_part) >= 5 else None
        folds.append(
            {
                "train_period": f"{str(train_slice.index[0])[:10]} ~ {str(train_slice.index[-1])[:10]}",
                "test_period": f"{str(df.index[train_end])[:10]} ~ {str(df.index[test_end - 1])[:10]}",
                "best_params": best_params,
                "in_sample_metric": float(best_row[optimize_metric]),
                "oos_net_pnl_ntd": oos_bt.metrics["net_profit_ntd"] if oos_bt else 0.0,
                "oos_sharpe": oos_bt.metrics["sharpe_ratio"] if oos_bt else 0.0,
            }
        )
        start += test_bars

    stitched_df = df.iloc[first_oos_idx:].copy()
    stitched_df["signal"] = oos_signals.iloc[first_oos_idx:]
    stitched_result = bt.run(stitched_df)

    return {
        "folds_df": pd.DataFrame(folds),
        "oos_result": stitched_result,
    }
