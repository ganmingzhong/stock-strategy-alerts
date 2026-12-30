"""Dynamic S&P 500 Universe Screener for Scheduled Strategy Alerts.

Fetches S&P 500 constituents + GICS sectors (normalized to Yahoo Finance sector
names), caches daily live market caps, computes cross-sectional S&P 500 market-cap
percentiles, and returns stocks passing the configured sector and market-cap rules.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib import request

import numpy as np
import pandas as pd
import yfinance as yf


WIKIPEDIA_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

# Map Wikipedia GICS sector names to Yahoo Finance sector names used in backtests
GICS_TO_YF_SECTOR = {
    "Information Technology": "Technology",
    "Communication Services": "Communication Services",
    "Consumer Discretionary": "Consumer Cyclical",
    "Consumer Staples": "Consumer Defensive",
    "Financials": "Financial Services",
    "Health Care": "Healthcare",
    "Materials": "Basic Materials",
    "Industrials": "Industrials",
    "Energy": "Energy",
    "Utilities": "Utilities",
    "Real Estate": "Real Estate",
}


def normalize_sector_name(sector: str) -> str:
    clean = str(sector or "").strip()
    return GICS_TO_YF_SECTOR.get(clean, clean)


def normalize_ticker(symbol: str) -> str:
    return str(symbol or "").strip().upper().replace(".", "-")


def _load_cache_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return None


def _save_cache_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    tmp_path.replace(path)


def _is_fresh(timestamp_iso: Optional[str], max_age_hours: float) -> bool:
    if not timestamp_iso:
        return False
    try:
        saved_dt = datetime.fromisoformat(timestamp_iso.replace("Z", "+00:00"))
        if saved_dt.tzinfo is None:
            saved_dt = saved_dt.replace(tzinfo=timezone.utc)
        age = datetime.now(timezone.utc) - saved_dt
        return age <= timedelta(hours=max_age_hours)
    except Exception:
        return False


class _WikiConstituentsParser(HTMLParser):
    """Zero-dependency HTML parser for Wikipedia's S&P 500 constituents table."""

    def __init__(self) -> None:
        super().__init__()
        self.in_target_table = False
        self.table_depth = 0
        self.in_row = False
        self.in_cell = False
        self.current_row: List[str] = []
        self.current_cell: List[str] = []
        self.rows: List[List[str]] = []

    def handle_starttag(self, tag: str, attrs: List[Any]) -> None:
        tag_l = tag.lower()
        attr_dict = dict(attrs)
        if tag_l == "table":
            if not self.in_target_table and (
                attr_dict.get("id") == "constituents"
                or "wikitable" in str(attr_dict.get("class", ""))
            ):
                self.in_target_table = True
                self.table_depth = 1
            elif self.in_target_table:
                self.table_depth += 1
        elif self.in_target_table and self.table_depth == 1:
            if tag_l == "tr":
                self.in_row = True
                self.current_row = []
            elif self.in_row and tag_l in ("td", "th"):
                self.in_cell = True
                self.current_cell = []

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l == "table" and self.in_target_table:
            self.table_depth -= 1
            if self.table_depth == 0:
                self.in_target_table = False
        elif self.in_target_table and self.table_depth == 1:
            if tag_l in ("td", "th") and self.in_cell:
                self.in_cell = False
                self.current_row.append(" ".join("".join(self.current_cell).split()))
            elif tag_l == "tr" and self.in_row:
                self.in_row = False
                if self.current_row:
                    self.rows.append(self.current_row)

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self.current_cell.append(data)


def _parse_wikipedia_constituents_table(html_text: str) -> List[Dict[str, str]]:
    parser = _WikiConstituentsParser()
    parser.feed(html_text)
    if len(parser.rows) < 2:
        raise ValueError("No S&P 500 constituents table rows parsed from Wikipedia HTML.")

    header = [h.lower() for h in parser.rows[0]]
    sym_idx = next((idx for idx, h in enumerate(header) if "symbol" in h), 0)
    sec_idx = next((idx for idx, h in enumerate(header) if "sector" in h), None)
    if sec_idx is None:
        raise ValueError(f"Could not locate GICS Sector column in header: {parser.rows[0]}")

    records: List[Dict[str, str]] = []
    seen = set()
    for row in parser.rows[1:]:
        if len(row) <= max(sym_idx, sec_idx):
            continue
        sym = normalize_ticker(row[sym_idx])
        if not sym or not re.match(r"^[A-Z0-9\-]+$", sym) or sym in seen:
            continue
        seen.add(sym)
        records.append({
            "symbol": sym,
            "sector": normalize_sector_name(row[sec_idx]),
        })
    return records


def fetch_sp500_constituents(
    cache_dir: Path,
    max_age_hours: float = 168.0,
    force_refresh: bool = False,
) -> List[Dict[str, str]]:
    """Fetch current S&P 500 tickers and normalized sectors, with local JSON cache."""
    cache_path = cache_dir / "sp500_constituents.json"
    cached = _load_cache_json(cache_path)
    if (
        not force_refresh
        and cached
        and cached.get("constituents")
        and _is_fresh(cached.get("updated_at"), max_age_hours)
    ):
        return cached["constituents"]

    try:
        req = request.Request(
            WIKIPEDIA_SP500_URL,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
                )
            },
        )
        with request.urlopen(req, timeout=20) as resp:
            html_text = resp.read().decode("utf-8", errors="ignore")

        records = _parse_wikipedia_constituents_table(html_text)
        if len(records) < 400:
            raise ValueError(f"Unexpectedly small S&P 500 list: {len(records)} symbols.")

        _save_cache_json(
            cache_path,
            {
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
                "constituents": records,
            },
        )
        return records
    except Exception as exc:
        if cached and cached.get("constituents"):
            print(f"[WARN] Using cached S&P 500 constituents due to fetch error: {exc}")
            return cached["constituents"]
        raise RuntimeError(f"Failed to fetch S&P 500 constituents and no cache available: {exc}") from exc


def _fetch_single_mcap(symbol: str) -> Optional[float]:
    try:
        tk = yf.Ticker(symbol)
        fi = getattr(tk, "fast_info", None)
        if fi is not None:
            mc = fi.get("marketCap") if isinstance(fi, dict) else getattr(fi, "market_cap", None)
            if mc is None:
                try:
                    mc = fi["marketCap"]
                except Exception:
                    mc = None
            if mc is not None and np.isfinite(float(mc)) and float(mc) > 0:
                return float(mc)
        info = tk.info or {}
        mc2 = info.get("marketCap")
        if mc2 is not None and np.isfinite(float(mc2)) and float(mc2) > 0:
            return float(mc2)
    except Exception:
        return None
    return None


def fetch_sp500_market_caps(
    symbols: List[str],
    cache_dir: Path,
    max_age_hours: float = 20.0,
    max_workers: int = 12,
    force_refresh: bool = False,
) -> Dict[str, float]:
    """Fetch live USD market caps for S&P 500 tickers with daily JSON caching."""
    cache_path = cache_dir / "sp500_mcap_snapshot.json"
    cached = _load_cache_json(cache_path)
    if (
        not force_refresh
        and cached
        and cached.get("market_caps")
        and _is_fresh(cached.get("updated_at"), max_age_hours)
    ):
        return {k: float(v) for k, v in cached["market_caps"].items() if v is not None and float(v) > 0}

    mcap_map: Dict[str, float] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        futures = {pool.submit(_fetch_single_mcap, sym): sym for sym in symbols}
        for fut in as_completed(futures):
            sym = futures[fut]
            try:
                val = fut.result()
                if val is not None and val > 0:
                    mcap_map[sym] = val
            except Exception:
                continue

    if len(mcap_map) >= 300:
        _save_cache_json(
            cache_path,
            {
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
                "count": len(mcap_map),
                "market_caps": mcap_map,
            },
        )
        return mcap_map

    if cached and cached.get("market_caps"):
        print(f"[WARN] Partial market-cap fetch ({len(mcap_map)}/{len(symbols)}); merging with cached snapshot.")
        merged = {k: float(v) for k, v in cached["market_caps"].items() if v is not None and float(v) > 0}
        merged.update(mcap_map)
        return merged

    return mcap_map


def screen_universe_records(
    constituents: List[Dict[str, str]],
    market_caps: Dict[str, float],
    sectors: Optional[List[str]] = None,
    min_mcap_percentile: float = 0.0,
    min_market_cap_b: float = 0.0,
) -> List[Dict[str, Any]]:
    """Pure, deterministic cross-sectional percentile & sector filter."""
    valid_rows = []
    for item in constituents:
        sym = normalize_ticker(item.get("symbol", ""))
        sec = normalize_sector_name(item.get("sector", ""))
        mc = market_caps.get(sym)
        if not sym or mc is None or mc <= 0:
            continue
        valid_rows.append({
            "symbol": sym,
            "sector": sec,
            "market_cap_usd": float(mc),
            "market_cap_b": round(float(mc) / 1e9, 2),
        })

    if not valid_rows:
        return []

    df = pd.DataFrame(valid_rows)
    # Cross-sectional percentile across the entire S&P 500 universe (0..100)
    df["mcap_percentile"] = (df["market_cap_usd"].rank(pct=True, method="average") * 100.0).round(2)

    if sectors:
        allowed_sectors = {normalize_sector_name(s).lower() for s in sectors}
        df = df[df["sector"].str.lower().isin(allowed_sectors)]

    if float(min_mcap_percentile or 0.0) > 0.0:
        df = df[df["mcap_percentile"] >= float(min_mcap_percentile)]

    if float(min_market_cap_b or 0.0) > 0.0:
        df = df[df["market_cap_b"] >= float(min_market_cap_b)]

    df = df.sort_values("market_cap_usd", ascending=False).reset_index(drop=True)
    return df.to_dict(orient="records")


def get_screened_universe(
    cache_dir: Path,
    sectors: Optional[List[str]] = None,
    min_mcap_percentile: float = 85.0,
    min_market_cap_b: float = 0.0,
    force_refresh: bool = False,
) -> List[Dict[str, Any]]:
    """High-level entry point for run_strategy_alerts.py."""
    constituents = fetch_sp500_constituents(cache_dir=cache_dir, force_refresh=force_refresh)
    all_symbols = [c["symbol"] for c in constituents]
    market_caps = fetch_sp500_market_caps(
        symbols=all_symbols,
        cache_dir=cache_dir,
        force_refresh=force_refresh,
    )
    return screen_universe_records(
        constituents=constituents,
        market_caps=market_caps,
        sectors=sectors,
        min_mcap_percentile=min_mcap_percentile,
        min_market_cap_b=min_market_cap_b,
    )


def get_static_list_universe(
    list_path: Path,
    sectors: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Load a curated JSON universe file (e.g. malaysia_universe.json) and filter by sectors."""
    if not list_path.exists():
        raise FileNotFoundError(f"Universe file not found: {list_path}")

    with list_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    raw_items = payload.get("tickers", []) if isinstance(payload, dict) else payload
    allowed_sectors = {normalize_sector_name(s).lower() for s in sectors} if sectors else None

    out: List[Dict[str, Any]] = []
    seen = set()
    for item in raw_items:
        if isinstance(item, str):
            sym = item.strip().upper()
            name = sym
            sec = "Unknown"
        else:
            sym = str(item.get("symbol", "")).strip().upper()
            name = str(item.get("name") or sym)
            sec = normalize_sector_name(item.get("sector", "Unknown"))
        if not sym or sym in seen:
            continue
        if allowed_sectors is not None and sec.lower() not in allowed_sectors:
            continue
        seen.add(sym)
        out.append({
            "symbol": sym,
            "name": name,
            "sector": sec,
            "market_cap_b": None,
            "mcap_percentile": None,
        })
    return out


def check_chart_quality(
    data: pd.DataFrame,
    block_barcode: bool = False,
    min_avg_turnover_local: float = 0.0,
    lookback_bars: int = 20,
    min_unique_closes: int = 8,
    max_flat_bar_pct: float = 40.0,
) -> Dict[str, Any]:
    """Zero-lookahead trailing 20-bar chart quality & liquidity check on the latest bar.

    Returns {'ok': bool, 'reason': str, 'unique_closes': int, 'flat_bar_pct': float, 'avg_turnover': float}.
    """
    if data is None or data.empty:
        return {"ok": False, "reason": "empty_data", "unique_closes": 0, "flat_bar_pct": 100.0, "avg_turnover": 0.0}

    lb = max(5, int(lookback_bars))
    tail = data.tail(lb)
    c_vals = np.round(pd.to_numeric(tail["Close"], errors="coerce").to_numpy(dtype=float), 4)
    o_vals = np.round(pd.to_numeric(tail["Open"], errors="coerce").to_numpy(dtype=float), 4)
    h_vals = np.round(pd.to_numeric(tail["High"], errors="coerce").to_numpy(dtype=float), 4)
    l_vals = np.round(pd.to_numeric(tail["Low"], errors="coerce").to_numpy(dtype=float), 4)
    v_vals = pd.to_numeric(tail["Volume"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    valid = np.isfinite(c_vals) & np.isfinite(o_vals) & np.isfinite(h_vals) & np.isfinite(l_vals)
    if not valid.any():
        return {"ok": False, "reason": "invalid_ohlc", "unique_closes": 0, "flat_bar_pct": 100.0, "avg_turnover": 0.0}

    c_v = c_vals[valid]
    o_v = o_vals[valid]
    h_v = h_vals[valid]
    l_v = l_vals[valid]
    v_v = v_vals[valid]

    uniq_cnt = int(len(np.unique(c_v)))
    flat_pct = round(float(np.mean(np.isclose(o_v, c_v, atol=1e-6) | np.isclose(h_v, l_v, atol=1e-6)) * 100.0), 1)
    avg_turnover = float(np.mean(c_v * v_v)) if len(c_v) > 0 else 0.0

    reasons = []
    if block_barcode and (uniq_cnt < int(min_unique_closes) or flat_pct >= float(max_flat_bar_pct)):
        reasons.append(f"barcode_chart(uniq={uniq_cnt}, flat={flat_pct:.1f}%)")
    if float(min_avg_turnover_local or 0.0) > 0.0 and avg_turnover < float(min_avg_turnover_local):
        reasons.append(f"low_turnover({avg_turnover:,.0f} < {float(min_avg_turnover_local):,.0f})")

    return {
        "ok": len(reasons) == 0,
        "reason": "; ".join(reasons),
        "unique_closes": uniq_cnt,
        "flat_bar_pct": flat_pct,
        "avg_turnover": avg_turnover,
    }

