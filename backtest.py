#!/usr/bin/env python3
"""
Backtest chiến lược Bài 61 trên dữ liệu lịch sử OKX BTC-USDT (nến 1D).

Nguyên tắc:
- KHÔNG lookahead: mỗi bar t chỉ dùng dữ liệu tính đến close của t.
- RandomForest được train walk-forward (chỉ trên dữ liệu quá khứ), retrain mỗi 20 bar.
- Tín hiệu tại close bar t -> vào/ra lệnh tại open bar t+1.
- Phí 0.1%/chiều (market taker), stop-loss khớp trong nến theo giá Low.
- So sánh với Buy & Hold.

Cách dùng:
    python backtest.py                # tải ~2000 nến 1D và chạy
    python backtest.py --bars 3000    # tải nhiều hơn
"""
import argparse
import json
import os
import urllib.request

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from bot_b61_okx_demo import build_features

INST_ID = "BTC-USDT"
FEE = 0.001              # 0.1% mỗi chiều
MAX_WEIGHT_CAP = 0.50
RETRAIN_EVERY = 20       # retrain RF mỗi 20 bar
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deployment_artifacts")


# ---------------- Tải dữ liệu ----------------
def fetch_candles(inst_id: str, total_bars: int) -> pd.DataFrame:
    """Tải nến 1D từ OKX (public, không cần key), phân trang history-candles."""
    rows = []
    after = ""
    while len(rows) < total_bars:
        url = f"https://www.okx.com/api/v5/market/history-candles?instId={inst_id}&bar=1D&limit=100"
        if after:
            url += f"&after={after}"
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/json",
        })
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode())["data"]
        if not data:
            break
        rows.extend(data)
        after = data[-1][0]  # timestamp cũ nhất của batch -> lấy tiếp dữ liệu cũ hơn
    if not rows:
        raise RuntimeError("Không tải được nến từ OKX.")
    df = pd.DataFrame(
        [{
            "Open_Time": int(k[0]),
            "Open": float(k[1]),
            "High": float(k[2]),
            "Low": float(k[3]),
            "Close": float(k[4]),
            "Volume": float(k[5]),
        } for k in rows]
    ).drop_duplicates("Open_Time").sort_values("Open_Time").reset_index(drop=True)
    return df


# ---------------- Tín hiệu (tái hiện đúng logic bot, causal) ----------------
def compute_regime(df: pd.DataFrame) -> pd.Series:
    strong_bull = (
        (df["Close"] > df["EMA50"] * 1.003)
        & (df["EMA20"] > df["EMA50"] * 0.999)
        & (df["Macro_EMA50_Slope"] > 0.001)
    )
    tactical_swing = (
        (~strong_bull)
        & (df["Close"] > df["EMA50"] * 0.995)
        & (df["EMA20_Slope5"] > -0.008)
    )
    return pd.Series(
        np.where(strong_bull, "STRONG_BULL", np.where(tactical_swing, "TACTICAL_SWING", "BEAR")),
        index=df.index,
    )


FEAT_COLS = ["Return", "RSI14", "MACD_Hist", "Vol_10", "Mom_5", "Mom_20"]


def walk_forward_proba(df: pd.DataFrame) -> np.ndarray:
    """Xác suất tăng cho từng bar, model chỉ train trên dữ liệu trước bar đó."""
    target = (df["Close"].shift(-1) > df["Close"]).astype(int)
    proba = np.full(len(df), np.nan)
    model = None
    for t in range(60, len(df)):           # cần đủ dữ liệu khởi động
        if t % RETRAIN_EVERY == 0:
            # Train chỉ trên dữ liệu quá khứ; cắt cùng dải index để boolean mask align được
            train_X = df[FEAT_COLS].iloc[:t - 1]
            train_y = target.iloc[:t - 1]   # target của bar t-1 cần close[t] -> loại
            valid = train_y.notna()
            if train_y[valid].nunique() < 2:
                continue
            model = RandomForestClassifier(
                n_estimators=150, max_depth=4, min_samples_leaf=8,
                class_weight="balanced", random_state=42, n_jobs=-1,
            )
            model.fit(train_X[valid], train_y[valid])
        if model is not None:
            proba[t] = model.predict_proba(df[FEAT_COLS].iloc[[t]])[0, 1]
    return proba


def generate_signals(df: pd.DataFrame, proba: np.ndarray) -> list:
    signals = []
    for t in range(len(df)):
        row = df.iloc[t]
        p_now = proba[t]
        if np.isnan(p_now) or row["Market_Regime"] != row["Market_Regime"]:
            signals.append("HOLD")
            continue
        window = proba[max(0, t - 14): t + 1]
        window = window[~np.isnan(window)]
        dyn_th = float(np.clip(pd.Series(window).quantile(0.35), 0.30, 0.42)) if len(window) else 0.42
        reg = row["Market_Regime"]
        rsi, dist20, mom5 = row["RSI14"], row["Dist_EMA20"], row["Mom_5"]
        if (
            (reg == "STRONG_BULL" and -0.030 <= dist20 <= 0.140 and 30 <= rsi <= 85 and p_now >= dyn_th)
            or (reg == "STRONG_BULL" and mom5 > -0.01 and p_now >= 0.30)
        ):
            signals.append("BUY")
        elif reg == "TACTICAL_SWING" and -0.035 <= dist20 <= 0.080 and 32 <= rsi <= 80 and p_now >= dyn_th:
            signals.append("BUY")
        elif reg == "BEAR" and dist20 < -0.010 and rsi < 50.0 and p_now <= 0.45:
            signals.append("SHORT")
        elif row["Close"] < row["EMA50"] * 0.970 or p_now < 0.22:
            signals.append("SELL")
        else:
            signals.append("HOLD")
    return signals


# ---------------- Mô phỏng giao dịch ----------------
def simulate(df: pd.DataFrame, signals: list, tp_mult: float | None = None,
             trailing: bool = False) -> dict:
    cash = 10_000.0
    qty = 0.0
    entry_px = 0.0
    sl_px = 0.0
    tp_px = 0.0
    stop_dist = 0.0
    trades = []
    equity = []
    bars_in_position = 0

    for t in range(len(df)):
        row = df.iloc[t]

        # 1) Tín hiệu của bar t-1 -> thực thi ở open bar t
        if t > 0:
            sig = signals[t - 1]
            open_px = row["Open"]
            if sig == "BUY" and qty == 0:
                close_prev = df.iloc[t - 1]["Close"]
                atr_prev = df.iloc[t - 1]["ATR14"]
                stop_dist = min(2.4 * max(atr_prev, close_prev * 0.015), 0.065 * close_prev)
                stop_pct = max(stop_dist / max(close_prev, 1e-6), 0.020)
                weight = float(np.clip(0.025 / stop_pct, 0.30, MAX_WEIGHT_CAP))
                alloc = cash * weight
                buy_qty = alloc * (1 - FEE) / open_px
                cash -= alloc
                qty = buy_qty
                entry_px = open_px
                sl_px = open_px - stop_dist
                tp_px = open_px + tp_mult * stop_dist if tp_mult else 0.0
            elif sig in ("SELL", "SHORT") and qty > 0:
                got = qty * open_px * (1 - FEE)
                trades.append({
                    "exit_t": t, "exit_px": open_px, "reason": "signal",
                    "pnl_pct": (open_px / entry_px - 1) * 100,
                })
                cash += got
                qty = 0.0

        # 2) Stop-loss / Take-profit trong nến hiện tại (sau khi có thể vừa vào lệnh ở open)
        # Ưu tiên SL trước TP khi cùng nến (giả định thận trọng)
        if qty > 0 and row["Low"] <= sl_px:
            got = qty * sl_px * (1 - FEE)
            trades.append({
                "exit_t": t, "exit_px": sl_px, "reason": "stop_loss",
                "pnl_pct": (sl_px / entry_px - 1) * 100,
            })
            cash += got
            qty = 0.0
        elif qty > 0 and tp_px and row["High"] >= tp_px:
            got = qty * tp_px * (1 - FEE)
            trades.append({
                "exit_t": t, "exit_px": tp_px, "reason": "take_profit",
                "pnl_pct": (tp_px / entry_px - 1) * 100,
            })
            cash += got
            qty = 0.0

        # 3) Trailing stop: ratchet SL theo giá đóng cửa (chỉ dời lên)
        if trailing and qty > 0 and stop_dist > 0:
            sl_px = max(sl_px, row["Close"] - stop_dist)

        if qty > 0:
            bars_in_position += 1
        equity.append(cash + qty * row["Close"])

    eq = pd.Series(equity, index=df.index)
    wins = [tr for tr in trades if tr["pnl_pct"] > 0]
    losses = [tr for tr in trades if tr["pnl_pct"] <= 0]
    gross_win = sum(tr["pnl_pct"] for tr in wins)
    gross_loss = abs(sum(tr["pnl_pct"] for tr in losses))
    peak = eq.cummax()
    max_dd = ((eq / peak) - 1).min() * 100
    return {
        "final_equity": float(eq.iloc[-1]),
        "total_return_pct": float((eq.iloc[-1] / 10_000.0 - 1) * 100),
        "max_drawdown_pct": float(max_dd),
        "n_trades": len(trades),
        "win_rate_pct": float(len(wins) / len(trades) * 100) if trades else 0.0,
        "profit_factor": float(gross_win / gross_loss) if gross_loss > 0 else None,
        "avg_trade_pct": float(np.mean([tr["pnl_pct"] for tr in trades])) if trades else 0.0,
        "exposure_pct": float(bars_in_position / len(df) * 100),
        "trades": trades,
        "equity": eq,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bars", type=int, default=2000)
    args = parser.parse_args()

    print(f"Tải {args.bars} nến 1D {INST_ID} từ OKX ...")
    df = fetch_candles(INST_ID, args.bars)
    print(f"Đã có {len(df)} nến: {pd.to_datetime(df['Open_Time'].iloc[0], unit='ms')} -> "
          f"{pd.to_datetime(df['Open_Time'].iloc[-1], unit='ms')}")

    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"bt_{INST_ID.replace('-', '_')}_1d.csv")
    df.to_csv(cache_path, index=False)
    print(f"Đã cache dữ liệu: {cache_path}")

    df = build_features(df)
    df["Market_Regime"] = compute_regime(df)

    print("Train walk-forward RandomForest ...")
    proba = walk_forward_proba(df)
    signals = generate_signals(df, proba)

    print("Mô phỏng giao dịch ...")
    variants = {
        "SL cố định": simulate(df, signals),
        "SL + TP (3x)": simulate(df, signals, tp_mult=3.0),
        "SL + TP + trailing": simulate(df, signals, tp_mult=3.0, trailing=True),
    }

    # Buy & Hold
    start_px = df["Close"].iloc[0]
    end_px = df["Close"].iloc[-1]
    bh_ret = (end_px / start_px - 1) * 100

    days = (df["Open_Time"].iloc[-1] - df["Open_Time"].iloc[0]) / 86_400_000
    print("\n" + "=" * 78)
    print(f"BACKTEST {INST_ID} 1D | {len(df)} nến (~{days/365:.1f} năm)")
    print("=" * 78)
    header = f"{'Biến thể':<22} {'Return %':>10} {'MaxDD %':>9} {'Lệnh':>6} {'Win %':>7} {'PF':>6} {'Avg %':>7}"
    print(header)
    print("-" * 78)
    for name, res in variants.items():
        pf = res["profit_factor"]
        print(
            f"{name:<22} {res['total_return_pct']:>10.2f} {res['max_drawdown_pct']:>9.2f} "
            f"{res['n_trades']:>6} {res['win_rate_pct']:>7.1f} "
            f"{(f'{pf:.2f}' if pf is not None else 'n/a'):>6} {res['avg_trade_pct']:>7.2f}"
        )
    print(f"{'Buy & Hold':<22} {bh_ret:>10.2f}")
    print("=" * 78)

    best_name = max(variants, key=lambda k: variants[k]["total_return_pct"])
    best = variants[best_name]
    print(f"=> Biến thể tốt nhất: {best_name} ({best['total_return_pct']:+.2f}%)")
    if best["total_return_pct"] > bh_ret and (best["profit_factor"] or 0) > 1.2:
        print("=> Có dấu hiệu lợi thế: tốt hơn Buy&Hold và profit factor > 1.2")
    else:
        print("=> CHƯA đủ bằng chứng lợi thế so với Buy & Hold.")
    for name, res in variants.items():
        reasons = {}
        for tr in res["trades"]:
            reasons[tr["reason"]] = reasons.get(tr["reason"], 0) + 1
        print(f"   {name}: thoát lệnh {reasons}")

    summary_path = os.path.join(CACHE_DIR, "backtest_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "inst_id": INST_ID, "bars": len(df), "buy_hold_return_pct": bh_ret,
            "best_variant": best_name,
            "variants": {
                name: {k: v for k, v in res.items() if k not in ("trades", "equity")}
                for name, res in variants.items()
            },
        }, f, indent=2, ensure_ascii=False)
    print(f"Đã lưu tóm tắt: {summary_path}")


if __name__ == "__main__":
    main()
