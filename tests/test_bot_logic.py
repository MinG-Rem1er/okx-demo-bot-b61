#!/usr/bin/env python3
"""
Unit tests cho logic tín hiệu & rủi ro của bot.
Chạy: python3 -m unittest discover -s tests -v
"""
import os
import sys
import unittest
from datetime import datetime, timezone
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bot_b61_okx_demo import (  # noqa: E402
    MAX_WEIGHT_CAP,
    build_features,
    build_scoreboard,
    ceil_to_step,
    floor_to_step,
    get_signal,
    kelly_weight,
    sync_orphan_algos,
)


def make_candles(n: int = 200, trend: float = 0.0, seed: int = 42) -> pd.DataFrame:
    """Sinh nến tổng hợp: trend>0 tăng dần, trend<0 giảm dần, có nhiễu."""
    rng = np.random.default_rng(seed)
    close = 100.0 * np.cumprod(1.0 + trend + rng.normal(0, 0.01, n))
    open_ = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, n))
    return pd.DataFrame({
        "Open": open_, "High": high, "Low": low, "Close": close,
        "Volume": rng.uniform(100, 1000, n),
    })


class TestStepRounding(unittest.TestCase):
    def test_floor_to_step(self):
        self.assertEqual(floor_to_step(0.000219999, "0.00000001"), "0.00021999")
        self.assertEqual(floor_to_step(1.239, "0.01"), "1.23")

    def test_ceil_to_step(self):
        self.assertEqual(ceil_to_step(0.000020001, "0.00000001"), "0.00002001")
        self.assertEqual(ceil_to_step(1.231, "0.01"), "1.24")

    def test_never_negative(self):
        self.assertEqual(floor_to_step(-5.0, "0.1"), "0.0")
        self.assertEqual(ceil_to_step(-5.0, "0.1"), "0.0")


class TestFeaturesRegime(unittest.TestCase):
    def test_columns_and_no_nan_in_last_row(self):
        df = build_features(make_candles())
        for col in ("EMA20", "EMA50", "RSI14", "ATR14", "MACD_Hist", "Vol_10", "Mom_5", "Mom_20"):
            self.assertIn(col, df.columns)
        last = df.iloc[-1]
        self.assertFalse(last[["EMA20", "EMA50", "RSI14", "ATR14"]].isna().any())

    def test_regime_uptrend_strong_bull(self):
        df = build_features(make_candles(trend=0.01))
        strong_bull = (
            (df["Close"] > df["EMA50"] * 1.003)
            & (df["EMA20"] > df["EMA50"] * 0.999)
            & (df["Macro_EMA50_Slope"] > 0.001)
        )
        self.assertTrue(bool(strong_bull.iloc[-1]), "Xu hướng tăng mạnh phải là STRONG_BULL")

    def test_regime_downtrend_not_bull(self):
        df = build_features(make_candles(trend=-0.01))
        last_bull = bool(df["Close"].iloc[-1] > df["EMA50"].iloc[-1])
        self.assertFalse(last_bull, "Xu hướng giảm không được coi là bull")


class TestSignal(unittest.TestCase):
    def test_signal_returns_valid_tuple(self):
        df = build_features(make_candles(300, trend=0.002))
        df["Target"] = (df["Close"].shift(-1).fillna(df["Close"]) > df["Close"]).astype(int)
        strong_bull = (
            (df["Close"] > df["EMA50"] * 1.003)
            & (df["EMA20"] > df["EMA50"] * 0.999)
            & (df["Macro_EMA50_Slope"] > 0.001)
        )
        tactical = (~strong_bull) & (df["Close"] > df["EMA50"] * 0.995) & (df["EMA20_Slope5"] > -0.008)
        df["Market_Regime"] = np.where(strong_bull, "STRONG_BULL", np.where(tactical, "TACTICAL_SWING", "BEAR"))

        signal, mode, p_now, close_now, atr_now = get_signal(df)
        self.assertIn(signal, {"BUY", "SELL", "SHORT", "HOLD"})
        self.assertGreaterEqual(p_now, 0.0)
        self.assertLessEqual(p_now, 1.0)
        self.assertGreater(close_now, 0)
        self.assertGreater(atr_now, 0)


class TestKellyAndScoreboard(unittest.TestCase):
    def test_kelly_none_with_few_trades(self):
        self.assertIsNone(kelly_weight({"orders_history": [{"pnl_pct": 1.0}] * 5}))

    def test_kelly_bounded_with_edge(self):
        hist = [{"pnl_pct": 3.0}] * 6 + [{"pnl_pct": -1.0}] * 4
        w = kelly_weight({"orders_history": hist})
        self.assertIsNotNone(w)
        self.assertGreaterEqual(w, 0.15)
        self.assertLessEqual(w, MAX_WEIGHT_CAP)

    def test_kelly_negative_edge_floor(self):
        hist = [{"pnl_pct": 0.5}] * 3 + [{"pnl_pct": -2.0}] * 7
        self.assertEqual(kelly_weight({"orders_history": hist}), 0.15)

    def test_scoreboard_empty(self):
        self.assertIn("Chưa có", build_scoreboard({}))

    def test_scoreboard_stats(self):
        hist = [{"pnl_pct": 2.0}, {"pnl_pct": -1.0}, {"pnl_pct": 4.0}]
        s = build_scoreboard({"orders_history": hist})
        self.assertIn("66.7%", s)   # 2/3 thắng
        self.assertIn("6.00", s)     # profit factor 6/1


class TestOrphanAlgoSync(unittest.TestCase):
    def _state(self):
        return {
            "bot_btc_held": 0.001, "bot_usdt_free": 10.0, "last_entry_px": 100.0,
            "entry_ts": None, "sl_order_id": "SL1", "tp_order_id": None,
            "stop_loss_px": 95.0, "take_profit_px": None, "stop_dist_px": 5.0,
            "orders_history": [],
        }

    def test_sl_triggered_updates_book(self):
        state = self._state()
        with mock.patch("bot_b61_okx_demo.get_algo",
                        return_value={"state": "effective", "actualSz": "0.001", "actualPx": "95"}):
            note = sync_orphan_algos(state, "BTC-USDT", datetime.now(timezone.utc))
        self.assertIn("STOP_LOSS_TRIGGERED", note)
        self.assertAlmostEqual(state["bot_btc_held"], 0.0)
        self.assertGreater(state["bot_usdt_free"], 10.0)
        self.assertEqual(len(state["orders_history"]), 1)
        self.assertIsNone(state["sl_order_id"])

    def test_sl_still_live_no_change(self):
        state = self._state()
        with mock.patch("bot_b61_okx_demo.get_algo", return_value={"state": "live"}):
            note = sync_orphan_algos(state, "BTC-USDT", datetime.now(timezone.utc))
        self.assertIsNone(note)
        self.assertEqual(state["sl_order_id"], "SL1")
        self.assertAlmostEqual(state["bot_btc_held"], 0.001)

    def test_sl_canceled_clears_id(self):
        state = self._state()
        with mock.patch("bot_b61_okx_demo.get_algo", return_value={"state": "canceled"}):
            note = sync_orphan_algos(state, "BTC-USDT", datetime.now(timezone.utc))
        self.assertIn("CLEARED", note)
        self.assertIsNone(state["sl_order_id"])
        self.assertAlmostEqual(state["bot_btc_held"], 0.001)  # giữ hàng, chỉ xóa id


if __name__ == "__main__":
    unittest.main()
