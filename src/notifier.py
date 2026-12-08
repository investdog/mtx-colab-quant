"""LINE Messaging API 小台指期 (MTX) 每日量化訊號推播模組.

支援從環境變數或 Google Colab Secrets (`google.colab.userdata`) 自動讀取：
- `LINE_CHANNEL_ACCESS_TOKEN`（亦向下相容 `LINE_TOKEN_FINAL`、`LINE_ACCESS_TOKEN_V2`）
- `LINE_USER_ID`（選填：若有設定則發送單人 Push，未設定則使用 Broadcast 推播給官方帳號好友）
"""

from __future__ import annotations

from typing import Optional

import requests

from .backtester import BacktestResult
from .data_loader import get_secret_or_env

LINE_PUSH_URL = "https://api.line.me/v2/bot/message/push"
LINE_BROADCAST_URL = "https://api.line.me/v2/bot/message/broadcast"


def resolve_line_token(explicit_token: Optional[str] = None) -> str:
    """依優先順序取得 LINE Channel Access Token."""
    if explicit_token:
        return explicit_token.strip()
    for key in ("LINE_CHANNEL_ACCESS_TOKEN", "LINE_TOKEN_FINAL", "LINE_ACCESS_TOKEN_V2"):
        val = get_secret_or_env(key)
        if val:
            return val
    return ""


def format_mtx_signal_message(result: BacktestResult, strategy_name: str) -> str:
    """將最新一根 K 棒之策略部位訊號與近期回測績效整理為精簡 LINE 訊號卡片文字."""
    df = result.strategy_df
    m = result.metrics
    last_bar = df.iloc[-1]
    prev_bar = df.iloc[-2] if len(df) >= 2 else last_bar

    last_dt = str(df.index[-1])[:16]
    contract = str(last_bar.get("contract_date", "近月"))
    raw_close = float(last_bar.get("Raw_Close", last_bar["Close"]))
    prev_raw_close = float(prev_bar.get("Raw_Close", prev_bar["Close"]))
    diff_pts = raw_close - prev_raw_close

    cur_sig = int(last_bar["signal"])
    prev_sig = int(prev_bar["signal"])

    sig_map = {1: "🔴 做多持倉 (+1 口)", -1: "🟢 做空持倉 (-1 口)", 0: "⚪ 空手觀望 (0 口)"}
    if cur_sig != prev_sig:
        action_line = f"⚠️ 訊號切換：{sig_map.get(prev_sig)} ➔ {sig_map.get(cur_sig)}（次盤開盤執行）"
    else:
        action_line = f"✅ 部位維持：{sig_map.get(cur_sig)}"

    lines = [
        f"📊 【{result.config.symbol} 小台指期量化訊號】",
        f"時間：{last_dt} ({contract} 合約)",
        f"收盤：{raw_close:,.0f} 點 ({diff_pts:+,.0f} 點)",
        f"策略：{strategy_name}",
        "━━━━━━━━━━━━━━",
        action_line,
        "━━━━━━━━━━━━━━",
        f"📈 近段回測參考 ({m['start_date']}~{m['end_date']})",
        f"• 累積淨利：NT${m['net_profit_ntd']:+,.0f} ({m['net_profit_points']:+,.0f} 點)",
        f"• 夏普比率：{m['sharpe_ratio']:.2f} | 勝率：{m['win_rate_pct']:.1f}%",
        f"• 最大回撤：{m['max_drawdown_ntd']:,.0f} 元 ({m['max_drawdown_pct']:.1f}%)",
    ]
    return "\n".join(lines)


def send_line_message(
    text: str,
    token: Optional[str] = None,
    user_id: Optional[str] = None,
    dry_run: bool = False,
) -> dict:
    """發送文字訊息至 LINE Messaging API."""
    if dry_run:
        return {"status": "dry_run", "message": text}

    access_token = resolve_line_token(token)
    if not access_token:
        raise ValueError(
            "找不到 LINE_CHANNEL_ACCESS_TOKEN！請於環境變數、GitHub Secrets 或 Colab Secrets 設定。"
        )

    target_user = user_id if user_id is not None else get_secret_or_env("LINE_USER_ID")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {access_token}",
    }

    if target_user:
        url = LINE_PUSH_URL
        payload = {"to": target_user, "messages": [{"type": "text", "text": text}]}
    else:
        url = LINE_BROADCAST_URL
        payload = {"messages": [{"type": "text", "text": text}]}

    resp = requests.post(url, headers=headers, json=payload, timeout=15)
    resp.raise_for_status()
    return {"status": "sent", "http_code": resp.status_code, "mode": "push" if target_user else "broadcast"}
