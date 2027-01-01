import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib import request, error

import pandas as pd
import yfinance as yf

SCHEDULER_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCHEDULER_DIR.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from strategy import SupertrendStrategy  # noqa: E402
from universe_screener import (  # noqa: E402
    check_chart_quality,
    get_screened_universe,
    get_static_list_universe,
)


CONFIG_PATH = Path(os.getenv("STRATEGY_ALERT_CONFIG", SCHEDULER_DIR / "strategy_alert_config.json"))
STATE_PATH = Path(os.getenv("ALERT_STATE_PATH", SCHEDULER_DIR / "alert_state.json"))
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL", "").strip()
YFINANCE_CACHE_DIR = Path(os.getenv("YFINANCE_CACHE_DIR", SCHEDULER_DIR / ".yfinance_cache"))

MODE_CONFIG = {
    "tp": {
        "entry_mode": "flip",
        "exit_mode": "tp",
        "label": "Supertrend Exit with TP",
        "description": "Daily Supertrend flip strategy with take-profit exits. Longs require Supertrend above EMA200; shorts require it below EMA200.",
    },
    "trend": {
        "entry_mode": "flip",
        "exit_mode": "trend",
        "label": "Supertrend Exit on Trend Change",
        "description": "Daily Supertrend flip strategy with trend-change exits. Longs require Supertrend above EMA200; shorts require it below EMA200.",
    },
    "supertrend_no_ema_trend": {
        "entry_mode": "flip_no_ema",
        "exit_mode": "trend",
        "label": "Supertrend Exit on Trend Change",
        "description": "Daily Supertrend flip strategy with trend-change exits. Requires price to be on the correct side of EMA200, but does not require Supertrend to already be above or below EMA200.",
    },
    "supertrend_no_ema_tp": {
        "entry_mode": "flip_no_ema",
        "exit_mode": "tp",
        "label": "Supertrend Exit with TP",
        "description": "Daily Supertrend flip strategy with take-profit exits. Requires price to be on the correct side of EMA200, but does not require Supertrend to already be above or below EMA200.",
    },
    "cross_trend": {
        "entry_mode": "cross",
        "exit_mode": "trend",
        "label": "Supertrend/EMA Cross + Trend Change",
        "description": "Entries start on Supertrend/EMA200 cross signals, then continue with follow-on trend entries while the setup stays valid.",
    },
    "cross_tp": {
        "entry_mode": "cross",
        "exit_mode": "tp",
        "label": "Supertrend/EMA Cross + TP",
        "description": "Entries start on Supertrend/EMA200 cross signals, then continue with follow-on trend entries while the setup stays valid, using take-profit exits.",
    },
    "weekly_trend": {
        "entry_mode": "weekly_long",
        "exit_mode": "trend",
        "label": "Weekly Filter + Trend Change",
        "description": "Daily Supertrend flip entries that only fire when the weekly trend agrees and Supertrend is on the correct side of EMA200.",
    },
    "weekly_bull_ema": {
        "entry_mode": "weekly_bull_ema",
        "exit_mode": "trend",
        "label": "Daily + Weekly + EMA200",
        "description": "Daily Supertrend trend entries with weekly confirmation and an EMA200 Supertrend filter on both sides.",
    },
    "adx_trend": {
        "entry_mode": "adx_anytime",
        "exit_mode": "trend",
        "label": "Supertrend + EMA200 + ADX",
        "description": "Supertrend entries can occur anytime when daily direction, EMA200, Supertrend vs EMA200, and ADX conditions all align.",
    },
    "adx_tp": {
        "entry_mode": "adx_anytime",
        "exit_mode": "tp",
        "label": "Supertrend + EMA200 + ADX with TP",
        "description": "Same as the ADX anytime strategy, but exits use take-profit instead of trend-change exits.",
    },
    "adx_uptrend": {
        "entry_mode": "adx_uptrend",
        "exit_mode": "trend",
        "label": "Supertrend + EMA200 + ADX Rising",
        "description": "ADX anytime strategy with an extra rule that ADX must be rising over the configured lookback window.",
    },
    "adx_uptrend_tp": {
        "entry_mode": "adx_uptrend",
        "exit_mode": "tp",
        "label": "Supertrend + EMA200 + ADX Rising with TP",
        "description": "ADX rising strategy with take-profit exits instead of trend-change exits.",
    },
    "ema_cross_30pct_adx_tp": {
        "entry_mode": "adx_anytime",
        "exit_mode": "tp",
        "label": "EMA200 Cross + 30% Wave -> Supertrend + ADX (Swing TP/SL)",
        "description": "Requires +30% cumulative rise after crossing above EMA200 (skipping re-wait on short dips <= skip_wave_gain_days), then enters on Supertrend + ADX with Swing TP/SL exit.",
        "default_min_wave_gain_pct": 30.0,
        "default_breakeven_r": 0.0,
    },
    "ema_cross_30pct_adx_tp_be": {
        "entry_mode": "adx_anytime",
        "exit_mode": "tp",
        "label": "EMA200 Cross + 30% Wave -> Supertrend + ADX (Swing TP/SL + Breakeven)",
        "description": "Strategy #14: +30% post-EMA200 wave filter + Supertrend + ADX with Swing TP/SL exit and next-bar Breakeven Stop once profit reaches +breakeven_r.",
        "default_min_wave_gain_pct": 30.0,
        "default_breakeven_r": 1.25,
    },
}

ADX_MODES = {
    "adx_trend",
    "adx_tp",
    "adx_uptrend",
    "adx_uptrend_tp",
    "ema_cross_30pct_adx_tp",
    "ema_cross_30pct_adx_tp_be",
}
ADX_UPTREND_MODES = {"adx_uptrend", "adx_uptrend_tp"}
TP_MODES = {
    "tp",
    "adx_tp",
    "adx_uptrend_tp",
    "supertrend_no_ema_tp",
    "ema_cross_30pct_adx_tp",
    "ema_cross_30pct_adx_tp_be",
}


def load_json(path, default):
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    tmp_path.replace(path)


def normalize_yfinance_frame(data):
    if data is None or data.empty:
        return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])

    frame = data.copy()
    if frame.index.name is None:
        frame.index.name = "Date"
    frame.reset_index(inplace=True)

    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = [col[0] for col in frame.columns]

    if "Date" not in frame.columns:
        for candidate in ("Datetime", "index"):
            if candidate in frame.columns:
                frame = frame.rename(columns={candidate: "Date"})
                break

    required = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Downloaded data missing columns: {', '.join(missing)}")

    out = frame[required].copy()
    dates = pd.to_datetime(out["Date"])
    if getattr(dates.dt, "tz", None) is not None:
        dates = dates.dt.tz_localize(None)
    out["Date"] = dates
    return out.dropna(subset=["Open", "High", "Low", "Close"]).reset_index(drop=True)


def download_history(symbol, interval, history_days):
    YFINANCE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        yf.cache.set_cache_location(str(YFINANCE_CACHE_DIR))
    except Exception as exc:
        print(f"[WARN] Could not configure yfinance cache: {exc}")

    end_date = datetime.now(timezone.utc)
    start_date = end_date - timedelta(days=int(history_days))
    data = yf.download(
        symbol,
        start=start_date,
        end=end_date,
        interval=interval,
        progress=False,
        auto_adjust=False,
        threads=False,
    )
    return normalize_yfinance_frame(data)


def merged_params(defaults, symbol_params):
    merged = dict(defaults or {})
    merged.update(symbol_params or {})
    return merged


def build_strategy(params):
    mode = str(params.get("mode", "weekly_trend")).strip().lower()
    if mode not in MODE_CONFIG:
        raise ValueError(f"Unsupported mode {mode!r}. Use one of: {', '.join(MODE_CONFIG)}")

    mode_config = MODE_CONFIG[mode]
    min_wave_gain_pct = float(
        params.get("min_wave_gain_pct", mode_config.get("default_min_wave_gain_pct", 0.0))
    )
    skip_wave_gain_days = int(params.get("skip_wave_gain_days", 0))
    breakeven_r = float(
        params.get("breakeven_r", mode_config.get("default_breakeven_r", 0.0))
    )
    return SupertrendStrategy(
        atr_length=int(params.get("atr_length", 14)),
        factor=float(params.get("factor", 3.0)),
        ema_length=int(params.get("ema_length", 200)),
        swing_lookback=int(params.get("swing_lookback", 12)),
        tp_multiplier=float(params.get("tp_multiplier", 1.0)),
        max_trades=int(params.get("max_trades", 1)),
        leverage=float(params.get("leverage", 1)),
        initial_balance=float(params.get("initial_balance", 10000)),
        long_only=bool(params.get("long_only", False)),
        exit_mode=mode_config["exit_mode"],
        entry_mode=mode_config["entry_mode"],
        adx_threshold=float(params.get("adx_threshold", 25)),
        adx_trend_lookback=int(params.get("adx_trend_lookback", 3)),
        trade_count_logic=params.get("trade_count_logic", "legacy"),
        min_wave_gain_pct=min_wave_gain_pct,
        skip_wave_gain_days=skip_wave_gain_days,
        breakeven_r=breakeven_r,
    )


def format_price(value):
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value):.2f}"


def event_key(symbol, mode, event_type, event_date):
    return f"{symbol}:{mode}:{event_type}:{pd.to_datetime(event_date).strftime('%Y-%m-%d')}"


def format_strategy_params(params):
    mode = str(params.get("mode", "weekly_trend")).strip().lower()
    mode_label = MODE_CONFIG.get(mode, {}).get("label", mode)

    parts = [
        f"mode={mode_label}",
        f"atr_length={int(params.get('atr_length', 14))}",
        f"factor={float(params.get('factor', 3.0)):g}",
        f"ema_length={int(params.get('ema_length', 200))}",
        f"swing_lookback={int(params.get('swing_lookback', 12))}",
        f"max_trades={int(params.get('max_trades', 1))}",
        f"trade_count_logic={params.get('trade_count_logic', 'legacy')}",
    ]

    if "tp_multiplier" in params or mode in TP_MODES:
        parts.append(f"tp_multiplier={float(params.get('tp_multiplier', 1.0)):g}")

    if mode in ADX_MODES:
        parts.append(f"adx_threshold={float(params.get('adx_threshold', 25)):g}")

    if mode in ADX_UPTREND_MODES:
        parts.append(f"adx_trend_lookback={int(params.get('adx_trend_lookback', 3))}")

    mode_cfg = MODE_CONFIG.get(mode, {})
    mwg = float(params.get("min_wave_gain_pct", mode_cfg.get("default_min_wave_gain_pct", 0.0)))
    if mwg > 0:
        parts.append(f"min_wave_gain_pct={mwg:g}%")
    swd = int(params.get("skip_wave_gain_days", 0))
    if swd > 0:
        parts.append(f"skip_wave_gain_days={swd}d")
    ber = float(params.get("breakeven_r", mode_cfg.get("default_breakeven_r", 0.0)))
    if ber > 0:
        parts.append(f"breakeven_r=+{ber:g}R")

    if params.get("source"):
        parts.append(f"source={params['source']}")

    return ", ".join(parts)


def format_strategy_description(params):
    mode = str(params.get("mode", "weekly_trend")).strip().lower()
    return MODE_CONFIG.get(mode, {}).get("description", "Select a strategy to see its rules.")


def collect_latest_events(symbol, params, results, trades, universe_meta=None):
    if results.empty:
        return []

    mode = str(params.get("mode", "weekly_trend")).strip().lower()
    mode_cfg = MODE_CONFIG[mode]
    mode_label = mode_cfg["label"]
    strategy_params = format_strategy_params(params)
    strategy_description = format_strategy_description(params)
    alert_on = set(params.get("alert_on") or ["entry_signal", "exit_signal"])
    latest = results.iloc[-1]
    latest_date = latest["Date"]
    latest_date_only = pd.to_datetime(latest_date).date()
    adx_line = f"ADX: {format_price(latest.get('adx'))}\n" if mode in ADX_MODES else ""
    universe_line = ""
    if universe_meta:
        scanner_lbl = universe_meta.get("scanner_name") or "Universe Scanner"
        name_lbl = universe_meta.get("name")
        sec_lbl = universe_meta.get("sector") or "-"
        mc_b = universe_meta.get("market_cap_b")
        mc_pct = universe_meta.get("mcap_percentile")
        name_part = f" ({name_lbl})" if name_lbl and str(name_lbl).upper() != str(symbol).upper() else ""
        if mc_b is not None and mc_pct is not None:
            mc_str = f" | ${float(mc_b):,.1f}B ({float(mc_pct):.1f}%ile)"
        else:
            mc_str = ""
        universe_line = f"Scanner: {scanner_lbl}\nStock / Sector: {symbol}{name_part} | {sec_lbl}{mc_str}\n"

    events = []

    if "entry_signal" in alert_on and int(latest.get("signal", 0) or 0) in {1, -1}:
        side = "LONG" if int(latest["signal"]) == 1 else "SHORT"
        matched_trade = None
        for tr in reversed(trades or []):
            ed = tr.get("entry_date")
            if ed is not None and pd.to_datetime(ed).date() == latest_date_only:
                matched_trade = tr
                break

        risk_lines = ""
        if matched_trade is not None:
            ep = matched_trade.get("entry_price")
            sl = matched_trade.get("sl")
            tp = matched_trade.get("tp")
            be_px = matched_trade.get("be_trigger_price")
            w_num = matched_trade.get("wave_trade_num")
            if ep and sl:
                sl_pct = ((float(sl) - float(ep)) / float(ep)) * 100.0
                risk_lines += f"Stop-Loss: ${format_price(sl)} ({sl_pct:+.2f}%)\n"
            if ep and tp:
                tp_pct = ((float(tp) - float(ep)) / float(ep)) * 100.0
                risk_lines += f"Take-Profit: ${format_price(tp)} ({tp_pct:+.2f}%)\n"
            if be_px is not None:
                ber = float(params.get("breakeven_r", mode_cfg.get("default_breakeven_r", 0.0)))
                risk_lines += f"Breakeven Trigger (+{ber:g}R): ${format_price(be_px)}\n"
            if w_num is not None:
                risk_lines += f"Wave Trade #: {int(w_num)} / {int(params.get('max_trades', 1))}\n"

        events.append({
            "key": event_key(symbol, mode, f"{side.lower()}_entry_signal", latest_date),
            "title": f"{symbol} {side} entry signal",
            "body": (
                f"Signal bar: {pd.to_datetime(latest_date).strftime('%Y-%m-%d')}\n"
                f"{universe_line}"
                f"Mode: {mode_label}\n"
                f"Strategy: {strategy_description}\n"
                f"Strategy params: {strategy_params}\n"
                f"Close: {format_price(latest.get('Close'))}\n"
                f"EMA {params.get('ema_length', 200)}: {format_price(latest.get('ema200'))}\n"
                f"Supertrend: {'Bullish' if int(latest.get('direction', 0)) == 1 else 'Bearish'}\n"
                f"{adx_line}"
                f"{risk_lines}"
                "Action: review for next market open."
            ),
        })

    if "breakeven_trigger" in alert_on:
        for trade in trades or []:
            be_dt = trade.get("be_triggered_date")
            if be_dt is None:
                continue
            if pd.to_datetime(be_dt).date() != latest_date_only:
                continue
            # Do not fire breakeven alert if the trade already closed on the exact same day
            ex_dt = trade.get("exit_date")
            ex_reason = str(trade.get("exit_reason") or "").strip().lower()
            if ex_dt is not None and ex_reason != "end of data" and pd.to_datetime(ex_dt).date() == latest_date_only:
                continue
            ber = float(params.get("breakeven_r", mode_cfg.get("default_breakeven_r", 0.0)))
            events.append({
                "key": event_key(symbol, mode, "breakeven_trigger", be_dt),
                "title": f"{symbol} BREAKEVEN trigger (+{ber:g}R reached)",
                "body": (
                    f"Trigger date: {pd.to_datetime(be_dt).strftime('%Y-%m-%d')}\n"
                    f"{universe_line}"
                    f"Mode: {mode_label}\n"
                    f"Entry price (New SL): ${format_price(trade.get('entry_price'))}\n"
                    f"Trigger price (+{ber:g}R): ${format_price(trade.get('be_trigger_price'))}\n"
                    f"Take-Profit target: ${format_price(trade.get('tp'))}\n"
                    f"Action: move Stop-Loss to Breakeven (${format_price(trade.get('entry_price'))})."
                ),
            })

    if "exit_signal" in alert_on:
        for trade in trades or []:
            exit_date = trade.get("exit_date")
            if exit_date is None:
                continue
            if str(trade.get("exit_reason") or "").strip().lower() == "end of data":
                continue
            if pd.to_datetime(exit_date).date() != latest_date_only:
                continue
            entry_date = trade.get("entry_date")
            entry_date_str = (
                pd.to_datetime(entry_date).strftime("%Y-%m-%d")
                if entry_date is not None and not pd.isna(entry_date)
                else "-"
            )
            w_num = trade.get("wave_trade_num")
            wave_trade_line = (
                f"Wave Trade #: {int(w_num)} / {int(params.get('max_trades', 1))}\n"
                if w_num is not None
                else ""
            )
            events.append({
                "key": event_key(symbol, mode, f"{trade.get('type', 'position')}_exit", exit_date),
                "title": f"{symbol} exit signal",
                "body": (
                    f"Exit date: {pd.to_datetime(exit_date).strftime('%Y-%m-%d')}\n"
                    f"Entry date: {entry_date_str}\n"
                    f"{universe_line}"
                    f"Mode: {mode_label}\n"
                    f"Strategy: {strategy_description}\n"
                    f"Strategy params: {strategy_params}\n"
                    f"Side: {str(trade.get('type') or '-').upper()}\n"
                    f"{wave_trade_line}"
                    f"Exit reason: {trade.get('exit_reason') or '-'}\n"
                    f"Entry: {format_price(trade.get('entry_price'))}\n"
                    f"Exit: {format_price(trade.get('exit_price'))}\n"
                    f"PnL: {format_price(trade.get('pnl'))}\n"
                    f"Return: {format_price(trade.get('return'))}%"
                ),
            })

    return events


def format_weekly_direction(row):
    direction = row.get("weekly_direction")
    if direction is None or pd.isna(direction):
        return "-"
    direction = int(direction)
    if direction == 1:
        return "Bullish"
    if direction == -1:
        return "Bearish"
    return "-"


def send_slack_message(text):
    if not SLACK_WEBHOOK_URL:
        print("[WARN] SLACK_WEBHOOK_URL is not set. Message not sent:")
        print(text)
        return

    payload = json.dumps({"text": text}).encode("utf-8")
    req = request.Request(
        SLACK_WEBHOOK_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=20) as response:
            if response.status >= 400:
                raise RuntimeError(f"Slack returned HTTP {response.status}")
    except error.URLError as exc:
        raise RuntimeError(f"Failed to send Slack message: {exc}") from exc


_BENCHMARK_REGIME_CACHE = {}


def check_benchmark_below_ema200(benchmark_symbol="QQQ", ema_length=200):
    """Return (is_below, latest_close, latest_ema) for benchmark_symbol (cached per run)."""
    cache_key = (str(benchmark_symbol).upper(), int(ema_length))
    if cache_key in _BENCHMARK_REGIME_CACHE:
        return _BENCHMARK_REGIME_CACHE[cache_key]

    bdf = download_history(cache_key[0], "1d", max(600, int(ema_length) * 4))
    if bdf is None or bdf.empty or "Close" not in bdf.columns:
        raise ValueError(f"Could not download benchmark {cache_key[0]} for EMA{ema_length} check")

    closes = pd.to_numeric(bdf["Close"], errors="coerce").dropna()
    if closes.empty:
        raise ValueError(f"Benchmark {cache_key[0]} has no valid Close prices")
    ema = closes.ewm(span=int(ema_length), adjust=False).mean()
    last_close = float(closes.iloc[-1])
    last_ema = float(ema.iloc[-1])
    res = (last_close <= last_ema, last_close, last_ema)
    _BENCHMARK_REGIME_CACHE[cache_key] = res
    return res


def run_symbol(symbol, params, universe_meta=None):
    interval = str(params.get("interval", "1d"))
    history_days = int(params.get("history_days", 900))
    data = download_history(symbol, interval, history_days)
    if data.empty:
        raise ValueError(f"No data downloaded for {symbol}")

    strategy = build_strategy(params)
    results, trades = strategy.backtest(data.copy())
    events = collect_latest_events(symbol, params, results, trades, universe_meta=universe_meta)

    # Optional QQQ <= EMA200 Bear-Hedge Gate (applies to NEW entry signals only; never blocks exits)
    if events and bool(params.get("require_qqq_below_ema200", False)):
        has_entry = any("entry_signal" in str(ev.get("key", "")) for ev in events)
        if has_entry:
            is_below, q_close, q_ema = check_benchmark_below_ema200("QQQ", 200)
            if not is_below:
                filtered = []
                for ev in events:
                    if "entry_signal" in str(ev.get("key", "")):
                        print(
                            f"[FILTER] Blocked entry for {symbol}: QQQ ({q_close:.2f}) > EMA200 ({q_ema:.2f})"
                        )
                        continue
                    filtered.append(ev)
                events = filtered
            else:
                for ev in events:
                    if "entry_signal" in str(ev.get("key", "")):
                        ev["body"] += (
                            f"\nRegime Gate: QQQ ({q_close:.2f}) <= EMA200 ({q_ema:.2f}) [Bear Hedge Active]"
                        )

    # Apply zero-lookahead chart quality & liquidity filter to NEW entry signals only
    # (never suppress breakeven_trigger or exit_signal for already-open positions)
    block_barcode = bool(params.get("block_barcode", False))
    min_turnover = float(params.get("min_avg_turnover_local", 0.0) or 0.0)
    if events and (block_barcode or min_turnover > 0.0):
        q_chk = check_chart_quality(
            data,
            block_barcode=block_barcode,
            min_avg_turnover_local=min_turnover,
        )
        if not q_chk["ok"]:
            filtered = []
            for ev in events:
                if "entry_signal" in str(ev.get("key", "")):
                    print(f"[FILTER] Blocked entry for {symbol}: {q_chk['reason']}")
                    continue
                filtered.append(ev)
            events = filtered

    return events, results


def main():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Config file not found: {CONFIG_PATH}. Copy strategy_alert_config.example.json "
            "to strategy_alert_config.json and edit your symbols."
        )

    config = load_json(CONFIG_PATH, {})
    defaults = config.get("defaults", {})
    symbols = config.get("symbols", {})
    state = load_json(STATE_PATH, {"sent": {}})
    sent = state.setdefault("sent", {})

    pending_events = []
    for symbol, symbol_params in symbols.items():
        params = merged_params(defaults, symbol_params)
        if not params.get("enabled", True):
            print(f"[SKIP] {symbol} disabled")
            continue

        symbol = symbol.strip().upper()
        try:
            events, results = run_symbol(symbol, params)
            latest_date = results.iloc[-1]["Date"].strftime("%Y-%m-%d") if not results.empty else "-"
            print(f"[OK] {symbol}: checked through {latest_date}, events={len(events)}")
            for event in events:
                if event["key"] in sent:
                    print(f"[SKIP] Already alerted {event['key']}")
                    continue
                pending_events.append(event)
        except Exception as exc:
            pending_events.append({
                "key": event_key(symbol, str(params.get("mode", "unknown")), "error", datetime.utcnow()),
                "title": f"{symbol} alert check failed",
                "body": str(exc),
                "persist": False,
            })

    # Dynamic & Curated Universe Scanners (runs alongside manual symbols above)
    universe_scanners = config.get("universe_scanners", []) or []
    for scanner in universe_scanners:
        if not scanner.get("enabled", True):
            print(f"[SKIP] Universe scanner '{scanner.get('name', 'unnamed')}' disabled")
            continue
        scanner_name = str(scanner.get("name") or "Universe Scanner")
        scanner_params = merged_params(defaults, scanner)
        universe_type = str(scanner.get("universe_type", "sp500")).strip().lower()
        try:
            if universe_type == "static_json":
                u_file = Path(scanner.get("universe_file", "malaysia_universe.json"))
                if not u_file.is_absolute():
                    u_file = SCHEDULER_DIR / u_file
                shortlist = get_static_list_universe(
                    list_path=u_file,
                    sectors=scanner.get("sectors"),
                )
            else:
                shortlist = get_screened_universe(
                    cache_dir=YFINANCE_CACHE_DIR,
                    sectors=scanner.get("sectors"),
                    min_mcap_percentile=float(scanner.get("min_mcap_percentile", 85.0)),
                    min_market_cap_b=float(scanner.get("min_market_cap_b", 0.0)),
                )
            print(f"[SCANNER] '{scanner_name}': {len(shortlist)} stocks passed filter")
        except Exception as exc:
            pending_events.append({
                "key": event_key("UNIVERSE", str(scanner_params.get("mode", "unknown")), "error", datetime.utcnow()),
                "title": f"Universe scanner '{scanner_name}' failed",
                "body": str(exc),
                "persist": False,
            })
            continue

        for item in shortlist:
            sym = item["symbol"]
            meta = dict(item)
            meta["scanner_name"] = scanner_name
            try:
                events, results = run_symbol(sym, scanner_params, universe_meta=meta)
                latest_date = results.iloc[-1]["Date"].strftime("%Y-%m-%d") if not results.empty else "-"
                mc_info = (
                    f", ${item['market_cap_b']}B, {item['mcap_percentile']}%ile"
                    if item.get("market_cap_b") is not None and item.get("mcap_percentile") is not None
                    else ""
                )
                print(
                    f"[OK][{scanner_name}] {sym} ({item['sector']}{mc_info}): "
                    f"checked through {latest_date}, events={len(events)}"
                )
                for event in events:
                    if event["key"] in sent:
                        print(f"[SKIP] Already alerted {event['key']}")
                        continue
                    pending_events.append(event)
            except Exception as exc:
                pending_events.append({
                    "key": event_key(sym, str(scanner_params.get("mode", "unknown")), "error", datetime.utcnow()),
                    "title": f"[{scanner_name}] {sym} alert check failed",
                    "body": str(exc),
                    "persist": False,
                })

    for event in pending_events:
        text = f"*{event['title']}*\n{event['body']}"
        send_slack_message(text)
        if event.get("persist", True):
            sent[event["key"]] = datetime.utcnow().isoformat(timespec="seconds") + "Z"
        print(f"[SENT] {event['key']}")

    state["last_run_at"] = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    save_json(STATE_PATH, state)
    print(f"[DONE] sent={len(pending_events)}")


if __name__ == "__main__":
    main()
