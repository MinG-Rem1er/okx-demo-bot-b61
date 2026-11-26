#!/usr/bin/env python3
import base64
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING, ROUND_DOWN
import hashlib
import hmac
import json
import os
import time
import traceback
import urllib.parse
import urllib.request
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "deployment_artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)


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

# --- CÔNG TẮC AN TOÀN & CẤU HÌNH VPS / GITHUB ACTIONS ---
LIVE_TRADING_ENABLED = False          # Khóa cứng tài khoản thật
DEMO_ORDER_EXECUTION_ENABLED = True   # Cho phép khớp lệnh thử trên OKX Demo
NOTIFY_ON_REGIME_CHANGE = True        # Báo Telegram khi thị trường đổi pha
NOTIFY_DAILY_REPORT = True            # Tự động gửi 1 báo cáo tổng kết vào lượt chạy đầu tiên mỗi ngày UTC

OKX_DEMO_API_KEY = os.environ.get("OKX_DEMO_API_KEY", "").strip()
OKX_DEMO_API_SECRET = os.environ.get("OKX_DEMO_API_SECRET", "").strip()
OKX_DEMO_PASSPHRASE = os.environ.get("OKX_DEMO_PASSPHRASE", "").strip()
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
OKX_BASE_URL = "https://www.okx.com"

# --- THAM SỐ NGÂN SÁCH & RỦI RO BÀI 61 (1.000.000 VNĐ) ---
INST_ID = "BTC-USDT"
CAPITAL_VND = 1_000_000.0
VND_PER_USDT = 25_400.0
BOT_BUDGET_CAP_USDT = round(CAPITAL_VND / VND_PER_USDT, 2)  # 39.37 USDT
MAX_WEIGHT_CAP = 0.50
DAILY_KILL_SWITCH_PCT = -3.5
FEE_BUFFER_MULTIPLIER = 1.005  # Đệm 0.5% trên minSz để BTC ròng sau phí 0.1% luôn >= minSz
STATE_PATH = os.path.join(ARTIFACTS_DIR, "okx_demo_bot_state_b61.json")
LOG_PATH = os.path.join(ARTIFACTS_DIR, "okx_demo_execution_log_b61.jsonl")


def send_telegram_alert(message: str) -> bool:
  if not (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID):
    print("[Telegram] Bỏ qua gửi tin (thiếu TELEGRAM_BOT_TOKEN hoặc TELEGRAM_CHAT_ID).")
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
      ok = bool(res.get("ok"))
      print(f"[Telegram] Trạng thái gửi tin: {'OK' if ok else res}")
      return ok
  except Exception as exc:
    print(f"[Telegram] Lỗi gửi tin: {exc}")
    return False


def okx_iso_timestamp() -> str:
  return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def okx_request(
    method: str,
    request_path: str,
    body_dict: dict | None = None,
    private: bool = True,
    retries: int = 3,
) -> dict:
  method_u = method.upper()
  body_str = json.dumps(body_dict, separators=(",", ":")) if body_dict else ""
  last_err = None

  for attempt in range(1, retries + 1):
    try:
      headers = {
          "Content-Type": "application/json",
          "User-Agent": "Mozilla/5.0",
          "x-simulated-trading": "1",
      }
      if private:
        if not (OKX_DEMO_API_KEY and OKX_DEMO_API_SECRET and OKX_DEMO_PASSPHRASE):
          raise RuntimeError("Thiếu OKX_DEMO_API_KEY / OKX_DEMO_API_SECRET / OKX_DEMO_PASSPHRASE.")
        ts = okx_iso_timestamp()
        prehash = f"{ts}{method_u}{request_path}{body_str}"
        sign = base64.b64encode(
            hmac.new(OKX_DEMO_API_SECRET.encode("utf-8"), prehash.encode("utf-8"), hashlib.sha256).digest()
        ).decode("utf-8")
        headers.update({
            "OK-ACCESS-KEY": OKX_DEMO_API_KEY,
            "OK-ACCESS-SIGN": sign,
            "OK-ACCESS-TIMESTAMP": ts,
            "OK-ACCESS-PASSPHRASE": OKX_DEMO_PASSPHRASE,
        })

      data_bytes = body_str.encode("utf-8") if method_u != "GET" and body_str else None
      req = urllib.request.Request(f"{OKX_BASE_URL}{request_path}", data=data_bytes, headers=headers, method=method_u)
      with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
      last_err = exc
      if attempt < retries:
        time.sleep(1.5 * attempt)
  raise RuntimeError(f"OKX API thất bại sau {retries} lần thử ({request_path}): {last_err}")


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


def wait_and_reconcile_order(inst_id: str, ord_id: str, retries: int = 5) -> dict:
  last_od = {}
  for _ in range(retries):
    time.sleep(0.7)
    res = okx_request("GET", f"/api/v5/trade/order?instId={inst_id}&ordId={ord_id}", private=True)
    if res.get("code") == "0" and res.get("data"):
      last_od = res["data"][0]
      if last_od.get("state") in ("filled", "canceled"):
        return last_od
  return last_od


def load_or_init_bot_state(today_str: str, ref_price: float) -> dict:
  if os.path.exists(STATE_PATH):
    with open(STATE_PATH, "r", encoding="utf-8") as f:
      st = json.load(f)
  else:
    st = {
        "budget_cap_usdt": BOT_BUDGET_CAP_USDT,
        "bot_usdt_free": BOT_BUDGET_CAP_USDT,
        "bot_btc_held": 0.0,
        "day_date_utc": today_str,
        "day_start_equity_usdt": BOT_BUDGET_CAP_USDT,
        "last_regime": None,
        "last_daily_report_date_utc": None,
        "halted": False,
        "halt_reason": None,
        "orders_history": [],
    }
  if "last_daily_report_date_utc" not in st:
    st["last_daily_report_date_utc"] = None
  if st.get("day_date_utc") != today_str:
    st["day_date_utc"] = today_str
    st["day_start_equity_usdt"] = round(st["bot_usdt_free"] + st["bot_btc_held"] * ref_price, 4)
    st["halted"] = False
    st["halt_reason"] = None
  return st


def save_bot_state(st: dict):
  with open(STATE_PATH, "w", encoding="utf-8") as f:
    json.dump(st, f, indent=2, ensure_ascii=False)


def run_cycle():
  now_utc = datetime.now(timezone.utc)
  today_str = now_utc.strftime("%Y-%m-%d")

  # 1. Lấy quy tắc cặp BTC-USDT & dữ liệu nến 1D từ OKX
  inst_info = okx_request("GET", f"/api/v5/public/instruments?instType=SPOT&instId={INST_ID}", private=False)["data"][0]
  min_sz_str = inst_info["minSz"]
  lot_sz_str = inst_info["lotSz"]
  tick_sz_str = inst_info["tickSz"]
  min_buy_with_fee_buffer_str = ceil_to_step(float(min_sz_str) * FEE_BUFFER_MULTIPLIER, lot_sz_str)

  candles_res = okx_request("GET", f"/api/v5/market/candles?instId={INST_ID}&bar=1D&limit=240", private=False)
  raw_candles = list(reversed(candles_res["data"]))
  df = pd.DataFrame([
      {
          "Open_Time_UTC": datetime.fromtimestamp(float(k[0]) / 1000.0, tz=timezone.utc).isoformat(),
          "Open": float(k[1]),
          "High": float(k[2]),
          "Low": float(k[3]),
          "Close": float(k[4]),
          "Volume": float(k[5]),
      }
      for k in raw_candles
  ])

  # 2. Tính chỉ báo, nhận diện chế độ thị trường & sinh tín hiệu Bài 61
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
  df["Target"] = (df["Close"].shift(-1).fillna(df["Close"]) > df["Close"]).astype(int)

  prev_close = df["Close"].shift(1).fillna(df["Open"])
  tr = pd.concat(
      [df["High"] - df["Low"], (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()],
      axis=1,
  ).max(axis=1)
  df["ATR14"] = tr.rolling(14, min_periods=1).mean().fillna(df["Close"] * 0.02)
  ema50_prev = df["EMA50"].shift(20).bfill()
  df["Macro_EMA50_Slope"] = ((df["EMA50"] - ema50_prev) / ema50_prev.replace(0.0, np.nan)).fillna(0.0)
  ema20_prev5 = df["EMA20"].shift(5).bfill()
  df["EMA20_Slope5"] = ((df["EMA20"] - ema20_prev5) / ema20_prev5.replace(0.0, np.nan)).fillna(0.0)
  df["Dist_EMA20"] = ((df["Close"] - df["EMA20"]) / df["EMA20"].replace(0.0, np.nan)).fillna(0.0)

  strong_bull = (df["Close"] > df["EMA50"] * 1.003) & (df["EMA20"] > df["EMA50"] * 0.999) & (df["Macro_EMA50_Slope"] > 0.001)
  tactical_swing = (~strong_bull) & (df["Close"] > df["EMA50"] * 0.995) & (df["EMA20_Slope5"] > -0.008)
  df["Market_Regime"] = np.where(strong_bull, "STRONG_BULL", np.where(tactical_swing, "TACTICAL_SWING", "BEAR"))

  feat_cols = ["Return", "RSI14", "MACD_Hist", "Vol_10", "Mom_5", "Mom_20"]
  rf_model_path = os.path.join(ARTIFACTS_DIR, "rf_v2_model.joblib")
  if os.path.exists(rf_model_path):
    feat_cols = joblib.load(rf_model_path)["feature_cols"]

  train_df = df.iloc[:-1].copy()
  rf = RandomForestClassifier(
      n_estimators=150, max_depth=4, min_samples_leaf=8, class_weight="balanced", random_state=42, n_jobs=-1
  )
  rf.fit(train_df[feat_cols], train_df["Target"])
  proba_arr = rf.predict_proba(df[feat_cols])[:, 1]
  p_now = float(proba_arr[-1])
  dyn_th = float(np.clip(pd.Series(proba_arr[-15:]).quantile(0.35), 0.30, 0.42))

  last = df.iloc[-1]
  close_now = float(last["Close"])
  atr_now = float(last["ATR14"])
  reg_now = str(last["Market_Regime"])
  rsi_now = float(last["RSI14"])
  dist20_now = float(last["Dist_EMA20"])
  mom5_now = float(last["Mom_5"])
  ema50_now = float(last["EMA50"])

  if ((reg_now == "STRONG_BULL") and (-0.030 <= dist20_now <= 0.140) and (30.0 <= rsi_now <= 85.0) and p_now >= dyn_th) or (
      (reg_now == "STRONG_BULL") and (mom5_now > -0.01) and (p_now >= 0.30)
  ):
    sig_now, mode_now = "BUY", "STRONG_BULL"
  elif (reg_now == "TACTICAL_SWING") and (-0.035 <= dist20_now <= 0.080) and (32.0 <= rsi_now <= 80.0) and p_now >= dyn_th:
    sig_now, mode_now = "BUY", "TACTICAL_SWING"
  elif (reg_now == "BEAR") and (dist20_now < -0.010) and (rsi_now < 50.0) and (p_now <= 0.45):
    sig_now, mode_now = "SHORT", "BEAR_SPOT_FLAT"
  elif close_now < ema50_now * 0.970 or p_now < 0.22:
    sig_now, mode_now = "SELL", "EXIT_LONG"
  else:
    sig_now, mode_now = "HOLD", reg_now

  # 3. Kiểm tra số dư thật trên OKX Demo & cập nhật sổ riêng của bot (trần 39.37 USDT)
  bal_res = okx_request("GET", "/api/v5/account/balance?ccy=USDT,BTC", private=True)
  details = {d["ccy"]: d for d in bal_res["data"][0]["details"]}
  demo_usdt_cash = float(details.get("USDT", {}).get("cashBal") or 0.0)

  state = load_or_init_bot_state(today_str, close_now)
  prev_regime = state.get("last_regime")
  regime_changed = (prev_regime is not None) and (prev_regime != reg_now)
  state["last_regime"] = reg_now

  bot_equity_now = state["bot_usdt_free"] + state["bot_btc_held"] * close_now
  day_ret_pct = ((bot_equity_now / max(state["day_start_equity_usdt"], 1e-6)) - 1.0) * 100.0
  just_halted = False
  if not state["halted"] and day_ret_pct <= DAILY_KILL_SWITCH_PCT:
    state["halted"] = True
    state["halt_reason"] = f"HardKillSwitch triggered: day_ret={day_ret_pct:.2f}% <= {DAILY_KILL_SWITCH_PCT}%"
    just_halted = True

  # 4. Thực thi lệnh trên OKX Demo kèm đệm phí minSz
  action_taken = "NO_ACTION"
  trade_happened = False

  if state["halted"]:
    action_taken = f"HALTED_BY_KILL_SWITCH ({state['halt_reason']})"
  elif not DEMO_ORDER_EXECUTION_ENABLED:
    action_taken = "DRY_RUN_ONLY (DEMO_ORDER_EXECUTION_ENABLED=False)"
  else:
    if sig_now == "BUY" and Decimal(str(state["bot_btc_held"])) < Decimal(min_sz_str):
      stop_dist = min(2.4 * max(atr_now, close_now * 0.015), 0.065 * close_now)
      stop_pct = max(stop_dist / max(close_now, 1e-6), 0.020)
      target_w = float(np.clip(0.025 / stop_pct, 0.30, MAX_WEIGHT_CAP))
      alloc_usdt = min(state["bot_usdt_free"] * target_w, demo_usdt_cash * 0.99)
      raw_btc_sz = alloc_usdt / close_now
      sz_str = floor_to_step(raw_btc_sz, lot_sz_str)

      if Decimal(sz_str) >= Decimal(min_buy_with_fee_buffer_str) and (float(sz_str) * close_now) <= state["bot_usdt_free"]:
        ord_body = {
            "instId": INST_ID,
            "tdMode": "cash",
            "side": "buy",
            "ordType": "market",
            "sz": sz_str,
            "tgtCcy": "base_ccy",
        }
        order_receipt = okx_request("POST", "/api/v5/trade/order", body_dict=ord_body, private=True)
        if order_receipt.get("code") == "0" and order_receipt.get("data"):
          ord_id = order_receipt["data"][0]["ordId"]
          od = wait_and_reconcile_order(INST_ID, ord_id)
          fill_sz = float(od.get("accFillSz") or sz_str)
          avg_px = float(od.get("avgPx") or close_now)
          fee_val = abs(float(od.get("fee") or 0.0))
          fee_ccy = od.get("feeCcy", "BTC")
          net_btc = max(0.0, fill_sz - (fee_val if fee_ccy == "BTC" else 0.0))
          spent_usdt = fill_sz * avg_px + (fee_val if fee_ccy == "USDT" else 0.0)
          state["bot_usdt_free"] = round(max(0.0, state["bot_usdt_free"] - spent_usdt), 6)
          state["bot_btc_held"] = round(state["bot_btc_held"] + net_btc, 8)
          action_taken = f"DEMO_SPOT_BUY_EXECUTED (sz={sz_str} BTC @ {avg_px:,.2f}, net={net_btc:.8f} BTC)"
          trade_happened = True
        else:
          action_taken = f"DEMO_BUY_REJECTED: {order_receipt.get('data', order_receipt)}"
      else:
        action_taken = f"SKIP_MIN_SZ_BUFFER (sz={sz_str} < min_buffered={min_buy_with_fee_buffer_str} BTC)"

    elif sig_now in ("SELL", "SHORT") and Decimal(str(state["bot_btc_held"])) >= Decimal(min_sz_str):
      sz_str = floor_to_step(state["bot_btc_held"], lot_sz_str)
      ord_body = {
          "instId": INST_ID,
          "tdMode": "cash",
          "side": "sell",
          "ordType": "market",
          "sz": sz_str,
          "tgtCcy": "base_ccy",
      }
      order_receipt = okx_request("POST", "/api/v5/trade/order", body_dict=ord_body, private=True)
      if order_receipt.get("code") == "0" and order_receipt.get("data"):
        ord_id = order_receipt["data"][0]["ordId"]
        od = wait_and_reconcile_order(INST_ID, ord_id)
        fill_sz = float(od.get("accFillSz") or sz_str)
        avg_px = float(od.get("avgPx") or close_now)
        fee_val = abs(float(od.get("fee") or 0.0))
        fee_ccy = od.get("feeCcy", "USDT")
        got_usdt = max(0.0, fill_sz * avg_px - (fee_val if fee_ccy == "USDT" else 0.0))
        state["bot_btc_held"] = round(max(0.0, state["bot_btc_held"] - fill_sz), 8)
        state["bot_usdt_free"] = round(state["bot_usdt_free"] + got_usdt, 6)
        action_taken = f"DEMO_SPOT_SELL_EXECUTED (sz={sz_str} BTC @ {avg_px:,.2f}, got={got_usdt:.4f} USDT)"
        trade_happened = True
      else:
        action_taken = f"DEMO_SELL_REJECTED: {order_receipt.get('data', order_receipt)}"
    else:
      action_taken = f"NO_TRADE_NEEDED (sig={sig_now}, regime={reg_now}, bot_btc_held={state['bot_btc_held']:.8f})"

  bot_equity_after = round(state["bot_usdt_free"] + state["bot_btc_held"] * close_now, 4)
  day_ret_after = round(((bot_equity_after / max(state["day_start_equity_usdt"], 1e-6)) - 1.0) * 100.0, 2)
  save_bot_state(state)

  log_record = {
      "logged_at_utc": now_utc.isoformat(),
      "environment": "OKX_DEMO_GITHUB_ACTIONS",
      "live_trading_enabled": bool(LIVE_TRADING_ENABLED),
      "inst_id": INST_ID,
      "rules": {
          "minSz": min_sz_str,
          "minBuyWithFeeBuffer": min_buy_with_fee_buffer_str,
          "lotSz": lot_sz_str,
          "tickSz": tick_sz_str,
      },
      "market": {
          "close": close_now,
          "regime": reg_now,
          "signal": sig_now,
          "mode": mode_now,
          "proba_up": round(p_now, 4),
      },
      "bot_isolated_account": {
          "budget_cap_usdt": BOT_BUDGET_CAP_USDT,
          "bot_usdt_free": state["bot_usdt_free"],
          "bot_btc_held": state["bot_btc_held"],
          "bot_equity_usdt": bot_equity_after,
          "day_return_pct": day_ret_after,
          "halted": state["halted"],
      },
      "action_taken": action_taken,
  }
  with open(LOG_PATH, "a", encoding="utf-8") as f:
    f.write(json.dumps(log_record, ensure_ascii=False) + "\n")

  print(f"[{now_utc.isoformat()}] {INST_ID}={close_now:,.2f} | {reg_now}/{sig_now} | Eq={bot_equity_after:.4f} | {action_taken}")

  is_daily_heartbeat = NOTIFY_DAILY_REPORT and (state.get("last_daily_report_date_utc") != today_str)
  should_notify = trade_happened or just_halted or (NOTIFY_ON_REGIME_CHANGE and regime_changed) or is_daily_heartbeat
  if should_notify:
    header_tag = (
        "🚨 KILL-SWITCH"
        if just_halted
        else (
            "✅ KHỚP LỆNH"
            if trade_happened
            else ("🔄 ĐỔI PHA THỊ TRƯỜNG" if regime_changed else "📊 BÁO CÁO NGÀY")
        )
    )
    tg_msg = (
        f"<b>{header_tag} | BÀI 61 OKX DEMO</b>\n"
        f"• Live Locked: <code>{LIVE_TRADING_ENABLED}</code>\n"
        f"• Cặp: <b>{INST_ID}</b> | Giá: <code>{close_now:,.2f}</code>\n"
        f"• Chế độ / Tín hiệu: <b>{reg_now}</b> / <b>{sig_now}</b> (p={p_now:.4f})\n"
        f"• Sổ bot: <code>{state['bot_usdt_free']:.4f} USDT</code> | <code>{state['bot_btc_held']:.8f} BTC</code>\n"
        f"• Equity: <code>{bot_equity_after:.4f} USDT</code> ({day_ret_after:+.2f}%)\n"
        f"• Hành động: <code>{action_taken}</code>"
    )
    if send_telegram_alert(tg_msg) and is_daily_heartbeat:
      state["last_daily_report_date_utc"] = today_str
      save_bot_state(state)


if __name__ == "__main__":
  try:
    run_cycle()
  except Exception as err:
    err_txt = f"⚠️ <b>LỖI BOT BÀI 61 OKX DEMO</b>\n<code>{type(err).__name__}: {err}</code>"
    print(traceback.format_exc())
    send_telegram_alert(err_txt)
    raise
