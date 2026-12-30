import sys
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
SCHEDULER_DIR = PROJECT_ROOT / "scheduler_alerts"

for path in (BACKEND_DIR, SCHEDULER_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from strategy import SupertrendStrategy  # noqa: E402
from run_strategy_alerts import build_strategy, collect_latest_events  # noqa: E402
from universe_screener import (  # noqa: E402
    check_chart_quality,
    get_static_list_universe,
    screen_universe_records,
)


class LastBarEntryStrategy(SupertrendStrategy):
    def calculate_indicators(self, df):
        df = super().calculate_indicators(df)
        df["ema200"] = 10.0
        df["supertrend"] = 9.0
        df["direction"] = -1
        df["adx"] = 30.0
        df.loc[df.index[-1], "supertrend"] = 11.0
        df.loc[df.index[-1], "direction"] = 1
        return df


class StrategyAlertTests(unittest.TestCase):
    def test_latest_entry_signal_is_not_overwritten_by_end_of_data_close(self):
        dates = pd.date_range("2026-01-01", periods=8, freq="D")
        data = pd.DataFrame({
            "Date": dates,
            "Open": [11.0] * len(dates),
            "High": [12.0] * len(dates),
            "Low": [9.0] * len(dates),
            "Close": [11.0] * len(dates),
            "Volume": [1000] * len(dates),
        })

        strategy = LastBarEntryStrategy(
            atr_length=2,
            factor=3,
            ema_length=2,
            swing_lookback=2,
            exit_mode="trend",
            entry_mode="adx_anytime",
            adx_threshold=25,
            long_only=True,
        )

        results, trades = strategy.backtest(data)

        self.assertEqual(results.iloc[-1]["signal"], 1)
        self.assertEqual(trades[-1]["exit_reason"], "End of Data")

        events = collect_latest_events(
            "TEST",
            {
                "mode": "adx_trend",
                "atr_length": 2,
                "factor": 3,
                "ema_length": 2,
                "swing_lookback": 2,
                "max_trades": 1,
                "alert_on": ["entry_signal", "exit_signal"],
            },
            results,
            trades,
        )

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["title"], "TEST LONG entry signal")

    def test_strategy14_wave_filter_breakeven_trigger_and_exit(self):
        # Build synthetic price path:
        # 1) Cross above EMA at 100 -> rises +35% to 135 (unlocks +30% wave)
        # 2) Enters long on bar with SL=125 (risk=10, TP=155, BE trigger @ +1.25R = 147.5)
        # 3) Next bar hits High=148.0 -> arms Breakeven on that bar (emits breakeven_trigger)
        # 4) Following bar drops to Low=134.0 -> stops out at BE (135.0) with 0% loss
        dates = pd.date_range("2026-01-01", periods=10, freq="D")

        class ControlledStrat14(SupertrendStrategy):
            def calculate_indicators(self, df):
                df = super().calculate_indicators(df)
                df["ema200"] = 99.0
                df["supertrend"] = 105.0
                df["direction"] = 1
                df["adx"] = 28.0
                return df

        data = pd.DataFrame({
            "Date": dates,
            "Open":  [95.0, 100.0, 110.0, 125.0, 135.0, 136.0, 137.0, 140.0, 146.0, 142.0],
            "High":  [96.0, 101.0, 112.0, 128.0, 136.0, 138.0, 139.0, 142.0, 148.0, 143.0],
            "Low":   [94.0,  99.0, 125.0, 125.0, 130.0, 133.0, 134.0, 138.0, 143.0, 134.0],
            "Close": [95.0, 100.0, 110.0, 126.0, 135.0, 136.0, 137.0, 140.0, 147.0, 136.0],
            "Volume": [1000] * len(dates),
        })

        strat = ControlledStrat14(
            atr_length=2,
            factor=3.0,
            ema_length=2,
            swing_lookback=2,
            tp_multiplier=2.0,
            max_trades=2,
            exit_mode="tp",
            entry_mode="adx_anytime",
            adx_threshold=20.0,
            long_only=True,
            min_wave_gain_pct=30.0,
            skip_wave_gain_days=20,
            breakeven_r=1.25,
        )

        # Check through bar 8 (index 8, where High=148 arms BE @ +1.25R)
        res_be, trades_be = strat.backtest(data.iloc[:9].copy())
        self.assertEqual(len(trades_be), 1)
        self.assertTrue(trades_be[0].get("be_armed"))
        self.assertEqual(pd.to_datetime(trades_be[0]["be_triggered_date"]), dates[8])

        events_be = collect_latest_events(
            "NVDA",
            {
                "mode": "ema_cross_30pct_adx_tp_be",
                "atr_length": 10,
                "factor": 3.0,
                "ema_length": 200,
                "swing_lookback": 20,
                "tp_multiplier": 2.0,
                "max_trades": 2,
                "adx_threshold": 20.0,
                "min_wave_gain_pct": 30.0,
                "skip_wave_gain_days": 20,
                "breakeven_r": 1.25,
                "alert_on": ["entry_signal", "breakeven_trigger", "exit_signal"],
            },
            res_be,
            trades_be,
            universe_meta={
                "scanner_name": "S&P 500 Tech & Comm Top 15% MCap (Strat #14)",
                "sector": "Technology",
                "market_cap_b": 3200.0,
                "mcap_percentile": 99.8,
            },
        )
        self.assertEqual(len(events_be), 1)
        self.assertIn("BREAKEVEN trigger (+1.25R reached)", events_be[0]["title"])

        # Check through bar 9 (Low=134 triggers BE stop at entry_price=135.0)
        res_ex, trades_ex = strat.backtest(data.copy())
        self.assertEqual(trades_ex[0]["exit_reason"], "BE")
        self.assertAlmostEqual(trades_ex[0]["exit_price"], trades_ex[0]["entry_price"], places=2)

    def test_universe_screener_top15_sector_filter(self):
        constituents = [
            {"symbol": f"T{i}", "sector": "Information Technology" if i % 2 == 0 else "Energy"}
            for i in range(1, 21)
        ]
        constituents[-1]["sector"] = "Communication Services"
        market_caps = {f"T{i}": float(i * 10e9) for i in range(1, 21)}

        screened = screen_universe_records(
            constituents=constituents,
            market_caps=market_caps,
            sectors=["Technology", "Communication Services"],
            min_mcap_percentile=85.0,
        )
        syms = [row["symbol"] for row in screened]
        # Top 15% of 20 stocks = T20 (100%ile, Comm), T19 (95%ile, Energy-excluded), T18 (90%ile, Tech), T17 (85%ile, Energy-excluded)
        self.assertEqual(syms, ["T20", "T18"])
        self.assertEqual(screened[0]["sector"], "Communication Services")
        self.assertEqual(screened[1]["sector"], "Technology")

    def test_build_strategy_supports_strat14_mode(self):
        s = build_strategy({
            "mode": "ema_cross_30pct_adx_tp_be",
            "atr_length": 10,
            "factor": 3.0,
            "swing_lookback": 20,
            "tp_multiplier": 2.0,
            "adx_threshold": 20.0,
            "max_trades": 2,
            "min_wave_gain_pct": 30.0,
            "skip_wave_gain_days": 20,
            "breakeven_r": 1.25,
            "long_only": True,
        })
        self.assertEqual(s.entry_mode, "adx_anytime")
        self.assertEqual(s.exit_mode, "tp")
        self.assertEqual(s.min_wave_gain_pct, 30.0)
        self.assertEqual(s.skip_wave_gain_days, 20)
        self.assertEqual(s.breakeven_r, 1.25)

    def test_exit_bar_waits_until_next_bar_for_reentry_and_exit_alert_includes_entry_date_and_wave_num(self):
        dates = pd.date_range("2026-01-01", periods=7, freq="D")

        class AlwaysBullishAdxStrategy(SupertrendStrategy):
            def calculate_indicators(self, df):
                df = super().calculate_indicators(df)
                df["ema200"] = 90.0
                df["supertrend"] = 95.0
                df["direction"] = 1
                df["adx"] = 30.0
                return df

        # Bar 2: enters Trade #1 at Close=100, SL=swing_low=96 (risk=4), TP=108
        # Bar 3: holds (High=105 < 108, Low=98 > 96)
        # Bar 4: High=110 hits TP=108 -> must NOT re-enter on Bar 4
        # Bar 5: enters Trade #2 at Close=109
        data = pd.DataFrame({
            "Date": dates,
            "Open":  [98.0, 99.0, 100.0, 101.0, 102.0, 108.0, 109.0],
            "High":  [99.0, 100.0, 101.0, 105.0, 110.0, 110.0, 111.0],
            "Low":   [96.0, 96.0, 97.0,  98.0, 101.0, 105.0, 106.0],
            "Close": [98.0, 99.0, 100.0, 103.0, 107.0, 109.0, 110.0],
            "Volume": [1000] * len(dates),
        })

        strat = AlwaysBullishAdxStrategy(
            atr_length=2,
            factor=3.0,
            ema_length=2,
            swing_lookback=2,
            tp_multiplier=2.0,
            max_trades=3,
            exit_mode="tp",
            entry_mode="adx_anytime",
            adx_threshold=25.0,
            long_only=True,
        )

        # Slice through bar 4 (the TP exit bar): should emit ONLY exit signal, no same-bar re-entry
        res_exit, trades_exit = strat.backtest(data.iloc[:5].copy())
        self.assertEqual(len(trades_exit), 1)
        self.assertEqual(trades_exit[0]["exit_reason"], "TP")
        self.assertEqual(trades_exit[0]["wave_trade_num"], 1)
        self.assertEqual(res_exit.iloc[-1]["signal"], 2)

        events_exit = collect_latest_events(
            "PANW",
            {
                "mode": "adx_tp",
                "atr_length": 14,
                "factor": 3.0,
                "ema_length": 200,
                "swing_lookback": 12,
                "tp_multiplier": 2.0,
                "max_trades": 3,
                "adx_threshold": 25.0,
                "alert_on": ["entry_signal", "exit_signal"],
            },
            res_exit,
            trades_exit,
        )
        self.assertEqual(len(events_exit), 1)
        self.assertEqual(events_exit[0]["title"], "PANW exit signal")
        self.assertIn("Entry date: 2026-01-03", events_exit[0]["body"])
        self.assertIn("Wave Trade #: 1 / 3", events_exit[0]["body"])

        # Slice through bar 5 (next bar after exit): Trade #2 enters on bar 5
        res_next, trades_next = strat.backtest(data.iloc[:6].copy())
        self.assertEqual(len(trades_next), 2)
        self.assertEqual(pd.to_datetime(trades_next[1]["entry_date"]), dates[5])
        self.assertEqual(trades_next[1]["wave_trade_num"], 2)
        self.assertEqual(res_next.iloc[-1]["signal"], 1)

    def test_malaysia_static_universe_and_chart_quality_filter(self):
        my_path = SCHEDULER_DIR / "malaysia_universe.json"
        growth = get_static_list_universe(
            list_path=my_path,
            sectors=["Basic Materials", "Industrials", "Real Estate", "Technology", "Utilities"],
        )
        syms = {row["symbol"] for row in growth}
        self.assertGreaterEqual(len(growth), 50)
        self.assertIn("5398.KL", syms)  # Gamuda
        self.assertIn("0215.KL", syms)  # Solarvest
        self.assertNotIn("1155.KL", syms)  # Maybank (Financial Services excluded)

        dts = pd.date_range("2026-01-01", periods=20, freq="B")
        barcode_df = pd.DataFrame({
            "Date": dts,
            "Open": [0.20, 0.205] * 10,
            "High": [0.205] * 20,
            "Low": [0.20] * 20,
            "Close": [0.20, 0.205] * 10,
            "Volume": [50_000_000] * 20,
        })
        q_bc = check_chart_quality(barcode_df, block_barcode=True, min_avg_turnover_local=2_000_000)
        self.assertFalse(q_bc["ok"])
        self.assertIn("barcode_chart", q_bc["reason"])

        clean_df = pd.DataFrame({
            "Date": dts,
            "Open": [2.0 + i * 0.05 for i in range(20)],
            "High": [2.1 + i * 0.05 for i in range(20)],
            "Low": [1.95 + i * 0.05 for i in range(20)],
            "Close": [2.05 + i * 0.05 for i in range(20)],
            "Volume": [2_000_000] * 20,
        })
        q_ok = check_chart_quality(clean_df, block_barcode=True, min_avg_turnover_local=2_000_000)
        self.assertTrue(q_ok["ok"])
        q_low_vol = check_chart_quality(clean_df.assign(Volume=100_000), block_barcode=True, min_avg_turnover_local=2_000_000)
        self.assertFalse(q_low_vol["ok"])
        self.assertIn("low_turnover", q_low_vol["reason"])


if __name__ == "__main__":
    unittest.main()
