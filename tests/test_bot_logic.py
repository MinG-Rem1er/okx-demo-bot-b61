#!/usr/bin/env python3
"""
Unit tests cho logic tín hiệu & rủi ro của bot.
Chạy: python3 -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bot_b61_okx_demo import (  # noqa: E402
    build_features,
    ceil_to_step,
    floor_to_step,
    get_signal,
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


if __name__ == "__main__":
    unittest.main()
