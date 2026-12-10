#!/usr/bin/env python3
"""
OKX BTC-USDT trading bot - Hardened version for GitHub Actions DEMO test.
Chu kỳ: load nến -> tinh tế -> khống chế rủi ro -> thực thi + stop-loss -> reconcile -> lưu log.
"""
import base64
import hashlib
import hmac
import json
import logging
import os
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING, ROUND_DOWN

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_dotenv(env_path: str):
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw or raw.startswith("#") or "=" not in raw:
                continue
            k, v = raw.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


load_dotenv(os.path.join(BASE_DIR, ".env"))

# ---------------- Cấu hình từ biến môi trường ----------------
LIVE_TRADING_ENABLED = (os.getenv("LIVE_TRADING_ENABLED") or "false").lower() == "true"
DEMO_MODE = (os.getenv("DEMO_MODE") or "true").lower() == "true"
DEMO_ORDER_EXECUTION = (os.getenv("DEMO_ORDER_EXECUTION") or "false").lower() == "true"
# Đặt lệnh chỉ khi: bật tiền thật, HOẶC đang demo và bật đặt lệnh demo.
EXECUTION_ALLOWED = LIVE_TRADING_ENABLED or (DEMO_MODE and DEMO_ORDER_EXECUTION)

OKX_API_KEY = os.getenv("OKX_API_KEY", "").strip()
OKX_API_SECRET = os.getenv("OKX_API_SECRET", "").strip()
OKX_PASSPHRASE = os.getenv("OKX_PASSPHRASE", "").strip()

if LIVE_TRADING_ENABLED and not (OKX_API_KEY and OKX_API_SECRET and OKX_PASSPHRASE):
    raise RuntimeError("LIVE_TRADING_ENABLED=true nhưng thiếu OKX_API_KEY/SECRET/PASSPHRASE")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

OKX_BASE_URL = os.getenv("OKX_BASE_URL", "https://www.okx.com")
INST_ID = os.getenv("INST_ID", "BTC-USDT")
# Đa cặp: khai báo INST_IDS="BTC-USDT,ETH-USDT" để bot quản lý nhiều cặp,
# mỗi cặp có sổ riêng và chia đều vốn. Mặc định chỉ chạy cặp BTC-USDT.
INST_IDS = [
    s.strip() for s in (os.getenv("INST_IDS") or INST_ID).split(",") if s.strip()
] or [INST_ID]

CAPITAL_VND = float(os.getenv("CAPITAL_VND", "1500000"))
VND_PER_USDT = float(os.getenv("VND_PER_USDT", "25400"))
BOT_BUDGET_CAP_USDT = round(CAPITAL_VND / VND_PER_USDT, 2)

MAX_WEIGHT_CAP = float(os.getenv("MAX_WEIGHT_CAP", "0.30"))
DAILY_KILL_SWITCH_PCT = float(os.getenv("DAILY_KILL_SWITCH_PCT", "-3.0"))
MAX_DRAWDOWN_PCT = float(os.getenv("MAX_DRAWDOWN_PCT", "-5.0"))
FEE_BUFFER_MULTIPLIER = float(os.getenv("FEE_BUFFER_MULTIPLIER", "1.005"))
COOLDOWN_MINUTES = int(os.getenv("COOLDOWN_MINUTES", "180"))
RECONCILE_MODE = (os.getenv("RECONCILE_MODE") or "strict").lower()
NOTIFY_DAILY_REPORT = (os.getenv("NOTIFY_DAILY_REPORT") or "true").lower() == "true"
TAKE_PROFIT_ATR_MULT = float(os.getenv("TAKE_PROFIT_ATR_MULT", "0"))  # 0 = tắt TP
TRAILING_STOP_ENABLED = (os.getenv("TRAILING_STOP_ENABLED") or "false").lower() == "true"
# Lưu ý: backtest 5.5 năm cho thấy TP (3x) và trailing làm hiệu suất KÉM đi
# (+62.6% SL cố định -> +26.4% có TP -> +10.3% có trailing). Mặc định chỉ giữ SL.
FEE_RATE = 0.001  # 0.1% mỗi chiều (market taker) - dùng để ước tính pnl khi SL/TP tự khớp

STATE_DIR = os.path.join(BASE_DIR, "deployment_artifacts")
os.makedirs(STATE_DIR, exist_ok=True)
STATE_PATH = os.path.join(STATE_DIR, "bot_state.json")  # legacy, được migrate khi khởi động
LOG_PATH = os.path.join(STATE_DIR, "execution.log")


def state_path_for(inst_id: str) -> str:
    return os.path.join(STATE_DIR, f"bot_state_{inst_id.replace('-', '_')}.json")


def migrate_legacy_state():
    """Chuyển bot_state.json cũ sang file state riêng của cặp đầu tiên."""
    first_path = state_path_for(INST_IDS[0])
    if os.path.exists(STATE_PATH) and not os.path.exists(first_path):
        os.replace(STATE_PATH, first_path)
        log.info(f"Đã migrate state cũ -> {first_path}")

# Xoay vòng log đơn giản: giữ 1 bản cũ khi log vượt 2MB để repo không phình mãi
if os.path.exists(LOG_PATH) and os.path.getsize(LOG_PATH) > 2 * 1024 * 1024:
    os.replace(LOG_PATH, LOG_PATH + ".1")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("okx-bot")


# ---------------- API OKX ----------------
def okx_iso_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def okx_request(method: str, path: str, body: dict | None = None,
                private: bool = True, retries: int = 3) -> dict:
    method_u = method.upper()
    body_str = json.dumps(body, separators=(",", ":")) if body else ""
    last_err = None

    for attempt in range(1, retries + 1):
        try:
            headers = {
                "Content-Type": "application/json",
                "User-Agent": "Mozilla/5.0",
            }
            if DEMO_MODE:
                headers["x-simulated-trading"] = "1"

            if private:
                if not (OKX_API_KEY and OKX_API_SECRET and OKX_PASSPHRASE):
                    raise RuntimeError("Thiếu OKX_API_KEY / OKX_API_SECRET / OKX_PASSPHRASE.")
                ts = okx_iso_ts()
                prehash = f"{ts}{method_u}{path}{body_str}"
                sign = base64.b64encode(
                    hmac.new(
                        OKX_API_SECRET.encode("utf-8"),
                        prehash.encode("utf-8"),
                        hashlib.sha256,
                    ).digest()
                ).decode("utf-8")
                headers.update({
                    "OK-ACCESS-KEY": OKX_API_KEY,
                    "OK-ACCESS-SIGN": sign,
                    "OK-ACCESS-TIMESTAMP": ts,
                    "OK-ACCESS-PASSPHRASE": OKX_PASSPHRASE,
                })

            data_bytes = body_str.encode("utf-8") if method_u != "GET" and body_str else None
            req = urllib.request.Request(
                f"{OKX_BASE_URL}{path}", data=data_bytes, headers=headers, method=method_u
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as http_err:
                # OKX trả body JSON kèm sCode/sMsg kể cả khi HTTP 4xx: đọc để chẩn đoán
                err_body = http_err.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"HTTP {http_err.code}: {err_body}") from http_err
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"OKX API thất bại sau {retries} lần ({path}): {last_err}")


def floor_to_step(value: float, step_str: str) -> str:
    d_val = Decimal(str(max(0.0, value)))
    d_step = Decimal(str(step_str))
    floored = (d_val // d_step) * d_step
    return format(floored.quantize(d_step, rounding=ROUND_DOWN), "f")


def ceil_to_step(value: float, step_str: str) -> str:
    d_val = Decimal(str(max(0.0, value)))
    d_step = Decimal(str(step_str))
    ceiled = (d_val / d_step).to_integral_value(rounding=ROUND_CEILING) * d_step
    return format(ceiled.quantize(d_step, rounding=ROUND_DOWN), "f")


def wait_order(inst_id: str, ord_id: str, retries: int = 8) -> dict:
    for _ in range(retries):
        time.sleep(0.7)
        res = okx_request("GET", f"/api/v5/trade/order?instId={inst_id}&ordId={ord_id}", private=True)
        if res.get("code") == "0" and res.get("data"):
            od = res["data"][0]
            if od.get("state") in ("filled", "canceled", "live"):
                return od
    return {}


# ---------------- State management ----------------
def new_state(today: str, ref_price: float) -> dict:
    pair_budget = round(BOT_BUDGET_CAP_USDT / max(len(INST_IDS), 1), 2)
    return {
        "budget_cap_usdt": pair_budget,
        "bot_usdt_free": pair_budget,
        "bot_btc_held": 0.0,
        "day_date_utc": today,
        "day_start_equity_usdt": pair_budget,
        "peak_equity_usdt": pair_budget,
        "last_regime": None,
        "halted": False,
        "halt_reason": None,
        "last_trade_ts": None,
        "last_entry_px": None,
        "entry_ts": None,
        "stop_dist_px": None,
        "stop_loss_px": None,
        "sl_order_id": None,
        "take_profit_px": None,
        "tp_order_id": None,
        "orders_history": [],
    }


def load_state(today: str, ref_price: float, state_path: str) -> dict:
    if os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                st = json.load(f)
        except Exception:
            st = new_state(today, ref_price)
    else:
        st = new_state(today, ref_price)

    for k, v in new_state(today, ref_price).items():
        st.setdefault(k, v)

    if st.get("day_date_utc") != today:
        st.update({
            "day_date_utc": today,
            "day_start_equity_usdt": round(st["bot_usdt_free"] + st["bot_btc_held"] * ref_price, 4),
            "halted": False,
            "halt_reason": None,
            "peak_equity_usdt": round(st["bot_usdt_free"] + st["bot_btc_held"] * ref_price, 4),
        })
    return st


def save_state(st: dict, state_path: str):
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2, ensure_ascii=False)


def reconcile(state: dict, close_price: float) -> dict:
    """Đối chiếu sổ bot với số dư thực trên OKX.

    RECONCILE_MODE=strict (mặc định, dùng cho tiền thật với sub-account riêng):
      lệch >1% -> dừng bot.
    RECONCILE_MODE=off (dùng cho tài khoản demo dùng chung):
      chỉ ghi log số dư thật, không dừng và không ghi đè sổ bot.
    """
    try:
        bal = okx_request("GET", "/api/v5/account/balance?ccy=USDT,BTC", private=True)
        details = {d["ccy"]: d for d in bal["data"][0]["details"]}
        real_usdt = float(details.get("USDT", {}).get("cashBal", 0) or 0)
        real_btc = float(details.get("BTC", {}).get("cashBal", 0) or 0)

        if RECONCILE_MODE != "strict":
            log.info(
                f"Reconcile OFF: sổ bot(usdt={state['bot_usdt_free']}, btc={state['bot_btc_held']}) | "
                f"tài khoản OKX(usdt={real_usdt}, btc={real_btc})"
            )
            return state

        bot_usdt = state["bot_usdt_free"]
        bot_btc = state["bot_btc_held"]

        usdt_diff = abs(real_usdt - bot_usdt) / max(real_usdt, 1e-9)
        btc_diff = abs(real_btc - bot_btc) / max(real_btc, 1e-9)

        if usdt_diff > 0.01 or btc_diff > 0.01:
            log.warning(
                f"Reconcile mismatch bot(usdt={bot_usdt}, btc={bot_btc}) vs real(usdt={real_usdt}, btc={real_btc})"
            )
            state["halted"] = True
            state["halt_reason"] = "Số dư bot lệch sàn OKX >1%, cần kiểm tra thủ công"
            # Không ghi đè sổ bot khi lệch: giữ nguyên số liệu của bot để điều tra.
        else:
            state["bot_usdt_free"] = round(real_usdt, 6)
            state["bot_btc_held"] = round(real_btc, 8)
    except Exception as exc:
        log.error(f"Reconcile lỗi: {exc}")
    return state


# ---------------- Algo orders (SL/TP) & đồng bộ sổ ----------------
def place_trigger_algo(inst_id: str, sz_str: str, trig_px: str) -> str | None:
    """Đặt lệnh algo trigger bán (dùng cho cả SL và TP). Trả algoId hoặc None."""
    try:
        resp = okx_request("POST", "/api/v5/trade/order-algo", body={
            "instId": inst_id,
            "tdMode": "cash",
            "side": "sell",
            "ordType": "trigger",
            "sz": sz_str,
            "triggerPx": trig_px,
            "orderPx": "-1",
            "triggerPxType": "last",
        }, private=True)
        if resp.get("code") == "0" and resp.get("data"):
            return resp["data"][0].get("algoId")
        log.error(f"Đặt algo trigger thất bại: {resp.get('data')}")
    except Exception as exc:
        log.error(f"Đặt algo trigger lỗi: {exc}")
    return None


def cancel_algo(inst_id: str, algo_id: str) -> bool:
    try:
        resp = okx_request("POST", "/api/v5/trade/cancel-algos", body=[
            {"instId": inst_id, "algoId": algo_id}
        ], private=True)
        return resp.get("code") == "0"
    except Exception as exc:
        log.error(f"Hủy algo lỗi: {exc}")
        return False


def get_algo(inst_id: str, algo_id: str) -> dict:
    try:
        resp = okx_request("GET", f"/api/v5/trade/order-algo?instId={inst_id}&algoId={algo_id}", private=True)
        if resp.get("code") == "0" and resp.get("data"):
            return resp["data"][0]
    except Exception as exc:
        log.error(f"Tra algo lỗi: {exc}")
    return {}


def close_trade_record(state: dict, exit_px: float, btc_sz: float, reason: str, now) -> dict:
    """Ghi lệnh đã đóng vào lịch sử (dùng cho Kelly sizing & scoreboard)."""
    entry_px = float(state.get("last_entry_px") or 0)
    pnl_pct = ((exit_px / entry_px) - 1) * 100 if entry_px else 0.0
    tr = {
        "entry_ts": state.get("entry_ts"),
        "exit_ts": now.isoformat(),
        "entry_px": entry_px,
        "exit_px": exit_px,
        "btc": round(btc_sz, 8),
        "pnl_pct": round(pnl_pct, 4),
        "reason": reason,
    }
    state.setdefault("orders_history", []).append(tr)
    state["entry_ts"] = None
    state["stop_dist_px"] = None
    state["stop_loss_px"] = None
    state["take_profit_px"] = None
    state["sl_order_id"] = None
    state["tp_order_id"] = None
    return tr


def sync_orphan_algos(state: dict, inst_id: str, now) -> str | None:
    """Đồng bộ sổ bot khi SL/TP tự khớp trên sàn ngoài vòng kiểm soát của code."""
    notes = []
    triggered = None
    for id_key, reason in (("sl_order_id", "stop_loss"), ("tp_order_id", "take_profit")):
        algo_id = state.get(id_key)
        if not algo_id:
            continue
        od = get_algo(inst_id, algo_id)
        st = od.get("state") or "not_found"
        if st in ("live", "pause"):
            continue
        if st == "effective":  # đã kích hoạt và khớp
            triggered = (reason, float(od.get("actualSz") or 0), float(od.get("actualPx") or 0))
            break
        log.warning(f"Algo {algo_id} ({reason}) không còn hiệu lực: state={st}")
        state[id_key] = None
        notes.append(f"{reason.upper()}_CLEARED (state={st})")

    if triggered:
        reason, actual_sz, actual_px = triggered
        if actual_sz <= 0:
            actual_sz = float(state.get("bot_btc_held") or 0)
        if actual_px <= 0:
            actual_px = float(state.get("stop_loss_px") or state.get("take_profit_px") or 0)
        # hủy lệnh còn lại (TP nếu SL khớp và ngược lại)
        for id_key in ("sl_order_id", "tp_order_id"):
            if state.get(id_key):
                cancel_algo(inst_id, state[id_key])
        if actual_sz > 0 and actual_px > 0:
            proceeds = actual_sz * actual_px * (1 - FEE_RATE)
            state["bot_btc_held"] = round(max(0.0, state["bot_btc_held"] - actual_sz), 8)
            state["bot_usdt_free"] = round(state["bot_usdt_free"] + proceeds, 6)
            tr = close_trade_record(state, actual_px, actual_sz, reason, now)
            notes.append(
                f"{reason.upper()}_TRIGGERED {actual_sz:.8f} BTC @ {actual_px:,.2f} (pnl {tr['pnl_pct']:+.2f}%)"
            )
    return "; ".join(notes) if notes else None


def kelly_weight(state: dict) -> float | None:
    """Tỷ lệ vốn theo fractional Kelly từ lịch sử lệnh đã đóng. None nếu chưa đủ mẫu."""
    closed = [t for t in (state.get("orders_history") or []) if t.get("pnl_pct") is not None]
    if len(closed) < 10:
        return None
    wins = [t["pnl_pct"] for t in closed if t["pnl_pct"] > 0]
    losses = [abs(t["pnl_pct"]) for t in closed if t["pnl_pct"] <= 0]
    if not wins or not losses:
        return None
    win_rate = len(wins) / len(closed)
    reward_ratio = (sum(wins) / len(wins)) / (sum(losses) / len(losses))
    kelly = win_rate - (1 - win_rate) / reward_ratio
    if kelly <= 0:
        return 0.15  # Kelly âm: giữ mức tối thiểu thận trọng thay vì bỏ lỡ cơ hội
    return float(np.clip(kelly / 4, 0.15, MAX_WEIGHT_CAP))


def build_scoreboard(state: dict) -> str:
    """Tóm tắt hiệu suất từ lịch sử lệnh để chèn vào báo cáo Telegram."""
    closed = [t for t in (state.get("orders_history") or []) if t.get("pnl_pct") is not None]
    if not closed:
        return "• Chưa có lệnh nào đóng."
    wins = [t["pnl_pct"] for t in closed if t["pnl_pct"] > 0]
    losses = [abs(t["pnl_pct"]) for t in closed if t["pnl_pct"] <= 0]
    gross_win = sum(wins)
    gross_loss = sum(losses)
    pf = f"{gross_win / gross_loss:.2f}" if gross_loss > 0 else "∞"
    return (
        f"• Lệnh đã đóng: <b>{len(closed)}</b> | win rate <b>{len(wins) / len(closed) * 100:.1f}%</b>\n"
        f"• Profit factor: <b>{pf}</b> | tổng PnL: <b>{sum(t['pnl_pct'] for t in closed):+.2f}%</b>"
    )


# ---------------- Chiến lược Bài 61 (giữ nguyên sinh tín hiệu) ----------------
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df["Return"] = df["Close"].pct_change().fillna(0.0)
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    df["MACD_Hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    delta = df["Close"].diff().fillna(0.0)
    gain = delta.clip(lower=0.0).rolling(14, min_periods=1).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14, min_periods=1).mean().replace(0.0, 1e-9)
    df["RSI14"] = 100.0 - (100.0 / (1.0 + gain / loss))
    df["Vol_10"] = df["Return"].rolling(10, min_periods=1).std().fillna(0.01)
    df["Mom_5"] = df["Close"].pct_change(5).fillna(0.0)
    df["Mom_20"] = df["Close"].pct_change(20).fillna(0.0)
    prev_close = df["Close"].shift(1).fillna(df["Open"])
    tr = pd.concat(
        [df["High"] - df["Low"],
         (df["High"] - prev_close).abs(),
         (df["Low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    df["ATR14"] = tr.rolling(14, min_periods=1).mean().fillna(df["Close"] * 0.02)
    ema50_prev = df["EMA50"].shift(20).bfill()
    df["Macro_EMA50_Slope"] = (
        (df["EMA50"] - ema50_prev) / ema50_prev.replace(0.0, np.nan)
    ).fillna(0.0)
    ema20_prev5 = df["EMA20"].shift(5).bfill()
    df["EMA20_Slope5"] = (
        (df["EMA20"] - ema20_prev5) / ema20_prev5.replace(0.0, np.nan)
    ).fillna(0.0)
    df["Dist_EMA20"] = ((df["Close"] - df["EMA20"]) / df["EMA20"].replace(0.0, np.nan)).fillna(0.0)
    return df


def get_signal(df: pd.DataFrame):
    feat_cols = ["Return", "RSI14", "MACD_Hist", "Vol_10", "Mom_5", "Mom_20"]
    rf_model_path = os.path.join(STATE_DIR, "rf_v2_model.joblib")
    if os.path.exists(rf_model_path):
        feat_cols = joblib.load(rf_model_path)["feature_cols"]

    train_df = df.iloc[:-1].copy()
    rf = RandomForestClassifier(
        n_estimators=150, max_depth=4, min_samples_leaf=8,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    rf.fit(train_df[feat_cols], train_df["Target"])
    proba = rf.predict_proba(df[feat_cols])[:, 1]
    p_now = float(proba[-1])
    dyn_th = float(np.clip(pd.Series(proba[-15:]).quantile(0.35), 0.30, 0.42))

    last = df.iloc[-1]
    close_now = float(last["Close"])
    atr_now = float(last["ATR14"])
    reg = str(last["Market_Regime"])
    rsi = float(last["RSI14"])
    dist20 = float(last["Dist_EMA20"])
    mom5 = float(last["Mom_5"])
    ema50 = float(last["EMA50"])

    if (
        (reg == "STRONG_BULL")
        and (-0.030 <= dist20 <= 0.140)
        and (30.0 <= rsi <= 85.0)
        and p_now >= dyn_th
    ) or (
        (reg == "STRONG_BULL") and (mom5 > -0.01) and (p_now >= 0.30)
    ):
        return "BUY", "STRONG_BULL", p_now, close_now, atr_now
    if (
        reg == "TACTICAL_SWING"
        and (-0.035 <= dist20 <= 0.080)
        and (32.0 <= rsi <= 80.0)
        and p_now >= dyn_th
    ):
        return "BUY", "TACTICAL_SWING", p_now, close_now, atr_now
    if (
        reg == "BEAR"
        and dist20 < -0.010
        and rsi < 50.0
        and p_now <= 0.45
    ):
        return "SHORT", "BEAR_SPOT_FLAT", p_now, close_now, atr_now
    if close_now < ema50 * 0.970 or p_now < 0.22:
        return "SELL", "EXIT_LONG", p_now, close_now, atr_now
    return "HOLD", reg, p_now, close_now, atr_now


# ---------------- Telegram ----------------
def send_telegram(message: str) -> bool:
    if not (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID):
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = urllib.parse.urlencode({
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "HTML",
        "disable_web_page_preview": "true",
    }).encode("utf-8")
    try:
        req = urllib.request.Request(url, data=payload, method="POST")
        with urllib.request.urlopen(req, timeout=12) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            return bool(res.get("ok"))
    except Exception as exc:
        log.error(f"Telegram lỗi: {exc}")
        return False


# ---------------- Chu kỳ chính ----------------
def run_pair_cycle(inst_id: str):
    now = datetime.now(timezone.utc)
    today = now.strftime("%Y-%m-%d")

    # 1. Thị trường & nến 1D
    inst_info = okx_request(
        "GET", f"/api/v5/public/instruments?instType=SPOT&instId={inst_id}", private=False
    )["data"][0]
    min_sz_str = inst_info["minSz"]
    lot_sz_str = inst_info["lotSz"]
    tick_sz_str = inst_info["tickSz"]

    candles_res = okx_request(
        "GET", f"/api/v5/market/candles?instId={inst_id}&bar=1D&limit=240", private=False
    )
    raw_candles = list(reversed(candles_res["data"]))
    df = pd.DataFrame([
        {
            "Open": float(k[1]),
            "High": float(k[2]),
            "Low": float(k[3]),
            "Close": float(k[4]),
            "Volume": float(k[5]),
        }
        for k in raw_candles
    ])
    df = build_features(df)
    df["Target"] = (df["Close"].shift(-1).fillna(df["Close"]) > df["Close"]).astype(int)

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
    df["Market_Regime"] = np.where(
        strong_bull, "STRONG_BULL",
        np.where(tactical_swing, "TACTICAL_SWING", "BEAR")
    )

    signal, mode, p_now, close_now, atr_now = get_signal(df)

    # 2. Trạng thái & rủi ro
    state_path = state_path_for(inst_id)
    state = load_state(today, close_now, state_path)
    orphan_note = sync_orphan_algos(state, inst_id, now)
    if orphan_note:
        log.info(f"Đồng bộ algo: {orphan_note}")
    if len(INST_IDS) == 1:
        state = reconcile(state, close_now)
    else:
        log.info("Reconcile bỏ qua ở chế độ đa cặp (tài khoản dùng chung).")

    equity = state["bot_usdt_free"] + state["bot_btc_held"] * close_now
    if equity > state.get("peak_equity_usdt", equity):
        state["peak_equity_usdt"] = equity
    peak = state["peak_equity_usdt"]

    day_ret = (equity / max(state["day_start_equity_usdt"], 1e-9) - 1) * 100
    dd = (equity / peak - 1) * 100

    if not state["halted"] and day_ret <= DAILY_KILL_SWITCH_PCT:
        state["halted"] = True
        state["halt_reason"] = f"Daily kill switch {day_ret:.2f}%"
    if not state["halted"] and dd <= MAX_DRAWDOWN_PCT:
        state["halted"] = True
        state["halt_reason"] = f"Max drawdown {dd:.2f}% (≥5% vốn)"

    # Cooldown giữa các lệnh
    last_trade = state.get("last_trade_ts")
    in_cooldown = (
        bool(last_trade)
        and (now - datetime.fromisoformat(last_trade)).total_seconds() < COOLDOWN_MINUTES * 60
    )

    # Trailing stop: chỉ dời SL lên (ratchet), không bao giờ hạ xuống
    trailing_note = None
    if (
        TRAILING_STOP_ENABLED
        and state["bot_btc_held"] > 0
        and state.get("sl_order_id")
        and state.get("stop_dist_px")
        and EXECUTION_ALLOWED
    ):
        new_sl_px = floor_to_step(close_now - state["stop_dist_px"], tick_sz_str)
        old_sl_px = float(state.get("stop_loss_px") or 0)
        if float(new_sl_px) > old_sl_px * 1.001:
            if cancel_algo(inst_id, state["sl_order_id"]):
                new_id = place_trigger_algo(
                    inst_id, floor_to_step(state["bot_btc_held"], lot_sz_str), new_sl_px
                )
                state["sl_order_id"] = new_id
                state["stop_loss_px"] = float(new_sl_px)
                trailing_note = f"TRAIL_SL→{new_sl_px}"

    # 3. Thực thi
    action = "NO_ACTION"
    trade_happened = False

    if state["halted"]:
        action = f"HALTED: {state['halt_reason']}"
    elif not EXECUTION_ALLOWED:
        action = (
            f"DRY_RUN (LIVE_TRADING_ENABLED={LIVE_TRADING_ENABLED}, "
            f"DEMO_MODE={DEMO_MODE}, DEMO_ORDER_EXECUTION={DEMO_ORDER_EXECUTION})"
        )
    elif in_cooldown:
        remaining = int(COOLDOWN_MINUTES - (now - datetime.fromisoformat(last_trade)).total_seconds() / 60)
        action = f"COOLDOWN (còn {remaining}p)"
    elif signal == "BUY" and Decimal(str(state["bot_btc_held"])) < Decimal(min_sz_str):
        stop_dist = min(2.4 * max(atr_now, close_now * 0.015), 0.065 * close_now)
        stop_pct = max(stop_dist / max(close_now, 1e-6), 0.020)
        base_w = float(np.clip(0.025 / stop_pct, 0.30, MAX_WEIGHT_CAP))
        kelly_w = kelly_weight(state)
        target_w = kelly_w if kelly_w is not None else base_w
        alloc_usdt = min(state["bot_usdt_free"] * target_w, state["bot_usdt_free"] * 0.99)
        raw_btc_sz = alloc_usdt / close_now
        sz_str = floor_to_step(raw_btc_sz, lot_sz_str)
        min_buy_str = ceil_to_step(float(min_sz_str) * FEE_BUFFER_MULTIPLIER, lot_sz_str)

        if Decimal(sz_str) >= Decimal(min_buy_str) and (float(sz_str) * close_now) <= state["bot_usdt_free"]:
            ord_body = {
                "instId": inst_id,
                "tdMode": "cash",
                "side": "buy",
                "ordType": "market",
                "sz": sz_str,
                "tgtCcy": "base_ccy",
            }
            order_receipt = okx_request("POST", "/api/v5/trade/order", body=ord_body, private=True)
            if order_receipt.get("code") == "0" and order_receipt.get("data"):
                ord_id = order_receipt["data"][0]["ordId"]
                od = wait_order(inst_id, ord_id)
                fill_sz = float(od.get("accFillSz") or sz_str)
                avg_px = float(od.get("avgPx") or close_now)
                fee_val = abs(float(od.get("fee") or 0.0))
                fee_ccy = od.get("feeCcy", "BTC")
                net_btc = max(0.0, fill_sz - (fee_val if fee_ccy == "BTC" else 0.0))
                spent_usdt = fill_sz * avg_px + (fee_val if fee_ccy == "USDT" else 0.0)
                state["bot_usdt_free"] = round(max(0.0, state["bot_usdt_free"] - spent_usdt), 6)
                state["bot_btc_held"] = round(state["bot_btc_held"] + net_btc, 8)
                state["last_trade_ts"] = now.isoformat()
                state["last_entry_px"] = avg_px
                state["entry_ts"] = now.isoformat()
                state["stop_dist_px"] = round(stop_dist, 2)

                # Đặt SL và TP server-side qua algo orders (TP tắt nếu mult=0)
                sl_px = floor_to_step(avg_px - stop_dist, tick_sz_str)
                sl_id = place_trigger_algo(inst_id, str(net_btc), sl_px)
                tp_px = None
                tp_id = None
                if TAKE_PROFIT_ATR_MULT > 0:
                    tp_px = floor_to_step(avg_px + TAKE_PROFIT_ATR_MULT * stop_dist, tick_sz_str)
                    tp_id = place_trigger_algo(inst_id, str(net_btc), tp_px)

                state["stop_loss_px"] = float(sl_px)
                state["sl_order_id"] = sl_id
                state["take_profit_px"] = float(tp_px) if tp_px else None
                state["tp_order_id"] = tp_id
                trade_happened = True
                sizing = f"w={target_w:.2f}{' (kelly)' if kelly_w is not None else ''}"
                action = (
                    f"BUY {fill_sz} BTC @ {avg_px:,.2f}, {sizing}, "
                    f"SL={sl_px:,.2f}" + (f" TP={tp_px:,.2f}" if tp_px else "")
                )
            else:
                action = f"BUY_REJECTED: {order_receipt.get('data', order_receipt)}"
        else:
            action = f"SKIP_MIN_SZ (sz={sz_str} < min_buffered={min_buy_str})"

    elif signal in ("SELL", "SHORT") and Decimal(str(state["bot_btc_held"])) >= Decimal(min_sz_str):
        # Hủy SL và TP nếu còn
        for id_key in ("sl_order_id", "tp_order_id"):
            if state.get(id_key):
                cancel_algo(inst_id, state[id_key])
                state[id_key] = None

        sz_str = floor_to_step(state["bot_btc_held"], lot_sz_str)
        ord_body = {
            "instId": inst_id,
            "tdMode": "cash",
            "side": "sell",
            "ordType": "market",
            "sz": sz_str,
            "tgtCcy": "base_ccy",
        }
        order_receipt = okx_request("POST", "/api/v5/trade/order", body=ord_body, private=True)
        if order_receipt.get("code") == "0" and order_receipt.get("data"):
            ord_id = order_receipt["data"][0]["ordId"]
            od = wait_order(inst_id, ord_id)
            fill_sz = float(od.get("accFillSz") or sz_str)
            avg_px = float(od.get("avgPx") or close_now)
            fee_val = abs(float(od.get("fee") or 0.0))
            fee_ccy = od.get("feeCcy", "USDT")
            got_usdt = max(0.0, fill_sz * avg_px - (fee_val if fee_ccy == "USDT" else 0.0))
            state["bot_btc_held"] = round(max(0.0, state["bot_btc_held"] - fill_sz), 8)
            state["bot_usdt_free"] = round(state["bot_usdt_free"] + got_usdt, 6)
            state["last_trade_ts"] = now.isoformat()
            tr = close_trade_record(state, avg_px, fill_sz, "signal", now)
            trade_happened = True
            action = f"SELL {fill_sz} BTC @ {avg_px:,.2f}, nhận {got_usdt:,.2f} USDT (pnl {tr['pnl_pct']:+.2f}%)"
        else:
            action = f"SELL_REJECTED: {order_receipt.get('data', order_receipt)}"
    else:
        action = f"NO_ACTION (signal={signal}, regime={mode}, held={state['bot_btc_held']:.8f})"

    if orphan_note:
        action = f"{orphan_note} | {action}"
    if trailing_note:
        action = f"{trailing_note} | {action}"

    # 4. Lưu state & log
    save_state(state, state_path)
    equity_after = state["bot_usdt_free"] + state["bot_btc_held"] * close_now
    day_ret_after = (equity_after / max(state["day_start_equity_usdt"], 1e-9) - 1) * 100

    # Xây dựng min_buy_str an toàn cho log nếu chưa định nghĩa
    try:
        min_buy_log = ceil_to_step(float(min_sz_str) * FEE_BUFFER_MULTIPLIER, lot_sz_str)
    except Exception:
        min_buy_log = None

    log_record = {
        "logged_at_utc": now.isoformat(),
        "environment": "OKX_DEMO_GITHUB_ACTIONS",
        "live_trading_enabled": bool(LIVE_TRADING_ENABLED),
        "inst_id": inst_id,
        "rules": {
            "minSz": min_sz_str,
            "minBuyWithFeeBuffer": min_buy_log,
            "lotSz": lot_sz_str,
            "tickSz": tick_sz_str,
        },
        "market": {
            "close": close_now,
            "regime": mode,
            "signal": signal,
            "proba_up": round(p_now, 4),
        },
        "bot_account": {
            "budget_cap_usdt": BOT_BUDGET_CAP_USDT,
            "bot_usdt_free": state["bot_usdt_free"],
            "bot_btc_held": state["bot_btc_held"],
            "bot_equity_usdt": round(equity_after, 4),
            "day_return_pct": round(day_ret_after, 2),
            "halted": state["halted"],
            "halt_reason": state["halt_reason"],
        },
        "action_taken": action,
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_record, ensure_ascii=False) + "\n")

    log.info(
        f"{inst_id}={close_now:,.2f} | {mode}/{signal} (p={p_now:.4f}) | "
        f"Eq={equity_after:.2f} ({day_ret_after:+.2f}%) | {action}"
    )

    # Thông báo Telegram (khi có sự kiện quan trọng hoặc báo cáo ngày đầu tiên)
    is_daily_heartbeat = NOTIFY_DAILY_REPORT and (state.get("last_daily_report_date_utc") != today)
    should_notify = trade_happened or state["halted"] or is_daily_heartbeat
    if should_notify:
        if state["halted"]:
            tag = "🚨 DỪNG BOT"
        elif trade_happened:
            tag = "✅ KHỚP LỆNH"
        else:
            tag = "📊 BÁO CÁO NGÀY"
        tg_msg = (
            f"<b>{tag} | OKX {'DEMO' if DEMO_MODE else 'THẬT'} BTC-USDT</b>\n"
            f"• Live: <code>{LIVE_TRADING_ENABLED}</code> | Demo: <code>{DEMO_MODE}</code> | Đặt lệnh: <code>{EXECUTION_ALLOWED}</code>\n"
            f"• Giá: <code>{close_now:,.2f}</code> | {mode}/{signal} (p={p_now:.4f})\n"
            f"• USDT: <code>{state['bot_usdt_free']:.4f}</code> | BTC: <code>{state['bot_btc_held']:.8f}</code>\n"
            f"• Equity: <code>{equity_after:.2f}</code> ({day_ret_after:+.2f}%)\n"
            f"• {action}\n"
            f"{build_scoreboard(state)}"
        )
        if send_telegram(tg_msg) and is_daily_heartbeat:
            state["last_daily_report_date_utc"] = today
            save_state(state, state_path)


if __name__ == "__main__":
    migrate_legacy_state()
    failed = []
    for pair in INST_IDS:
        log.info(f"=== Chu kỳ {pair} ===")
        try:
            run_pair_cycle(pair)
        except Exception as err:
            log.error(traceback.format_exc())
            failed.append(pair)
            send_telegram(f"⚠️ <b>LỖI BOT {pair}</b>\n<code>{type(err).__name__}: {err}</code>")
    if failed:
        raise RuntimeError(f"Chu kỳ lỗi ở các cặp: {', '.join(failed)}")
