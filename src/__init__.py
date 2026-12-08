"""小台指期 (MTX) Google Colab 量化回測與訊號推播套件."""

from .config import CONTRACT_SPECS, FuturesConfig, get_contract_config
from .data_loader import load_mtx_continuous, resample_kbars
from .strategies import (
    STRATEGY_REGISTRY,
    bollinger_squeeze_strategy,
    donchian_breakout_strategy,
    ema_atr_trend_strategy,
    rsi_pullback_strategy,
)
from .backtester import BacktestResult, MTXBacktester, grid_search_optimize, walk_forward_validate

__all__ = [
    "CONTRACT_SPECS",
    "FuturesConfig",
    "get_contract_config",
    "load_mtx_continuous",
    "resample_kbars",
    "STRATEGY_REGISTRY",
    "ema_atr_trend_strategy",
    "donchian_breakout_strategy",
    "bollinger_squeeze_strategy",
    "rsi_pullback_strategy",
    "MTXBacktester",
    "BacktestResult",
    "grid_search_optimize",
    "walk_forward_validate",
]
