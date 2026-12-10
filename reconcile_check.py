#!/usr/bin/env python3
"""
So sánh sổ bot (bot_state.json) với số dư thật trên OKX.
Chạy local với .env đã có OKX_API_KEY/SECRET/PASSPHRASE.
"""
import base64
import hashlib
import hmac
import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, timezone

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

OKX_API_KEY = os.getenv("OKX_API_KEY", "").strip()
OKX_API_SECRET = os.getenv("OKX_API_SECRET", "").strip()
OKX_PASSPHRASE = os.getenv("OKX_PASSPHRASE", "").strip()
DEMO_MODE = (os.getenv("DEMO_MODE") or "true").lower() == "true"
OKX_BASE_URL = os.getenv("OKX_BASE_URL", "https://www.okx.com")
INST_ID = os.getenv("INST_ID", "BTC-USDT")

STATE_PATH = os.path.join(BASE_DIR, "deployment_artifacts", "bot_state.json")


def okx_iso_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def okx_request(method: str, path: str, body: dict | None = None, private: bool = True) -> dict:
    method_u = method.upper()
    body_str = json.dumps(body, separators=(",", ":")) if body else ""
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0",
    }
    if DEMO_MODE:
        headers["x-simulated-trading"] = "1"

    if private:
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
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    if not os.path.exists(STATE_PATH):
        print(f"Không tìm thấy {STATE_PATH}. Chạy bot ít nhất 1 lần trước.")
        return

    with open(STATE_PATH, encoding="utf-8") as f:
        bot_state = json.load(f)

    # Lấy số dư thật từ OKX
    bal = okx_request("GET", "/api/v5/account/balance?ccy=USDT,BTC", private=True)
    details = {d["ccy"]: d for d in bal["data"][0]["details"]}
    real_usdt = float(details.get("USDT", {}).get("cashBal", 0) or 0)
    real_btc = float(details.get("BTC", {}).get("cashBal", 0) or 0)

    # Lấy giá BTC hiện tại
    ticker = okx_request(
        "GET", f"/api/v5/market/ticker?instId={INST_ID}", private=False
    )
    close_now = float(ticker["data"][0]["last"])

    bot_usdt = bot_state.get("bot_usdt_free", 0)
    bot_btc = bot_state.get("bot_btc_held", 0)
    bot_equity = bot_usdt + bot_btc * close_now
    real_equity = real_usdt + real_btc * close_now

    print("=" * 60)
    print("RECONCILE REPORT — OKX BTC-USDT Bot")
    print("=" * 60)
    print(f"Thời gian UTC: {datetime.now(timezone.utc).isoformat()}")
    print(f"Chế độ: {'DEMO' if DEMO_MODE else 'LIVE'}")
    print(f"Cặp: {INST_ID} | Giá hiện tại: {close_now:,.2f} USDT")
    print("-" * 60)
    print(f"{'Metric':<25} {'Bot sổ':>15} {'OKX thật':>15} {'Chênh lệch':>12}")
    print("-" * 60)
    print(f"{'USDT':<25} {bot_usdt:>15.4f} {real_usdt:>15.4f} {real_usdt - bot_usdt:>+12.4f}")
    print(f"{'BTC':<25} {bot_btc:>15.8f} {real_btc:>15.8f} {real_btc - bot_btc:>+12.8f}")
    print(f"{'Equity (USDT)':<25} {bot_equity:>15.4f} {real_equity:>15.4f} {real_equity - bot_equity:>+12.4f}")
    print("-" * 60)
    print(f"Ngày bắt đầu (bot): {bot_state.get('day_date_utc')}")
    print(f"Equity ngày đầu (bot): {bot_state.get('day_start_equity_usdt'):.4f}")
    print(f"Lợi nhuận ngày (bot): {((bot_equity / max(bot_state.get('day_start_equity_usdt', 1), 1) - 1) * 100):+.2f}%")
    print(f"Trạng thái dừng: {bot_state.get('halted')}")
    if bot_state.get('halt_reason'):
        print(f"Lý do dừng: {bot_state.get('halt_reason')}")
    print("=" * 60)

    usdt_diff_pct = abs(real_usdt - bot_usdt) / max(real_usdt, 1e-9) * 100
    btc_diff_pct = abs(real_btc - bot_btc) / max(real_btc, 1e-9) * 100

    if usdt_diff_pct > 1.0 or btc_diff_pct > 1.0:
        print("\n⚠️  CẢNH BÁO: Sổ bot lệch sàn OKX quá 1%. Cần kiểm tra thủ công!")
    else:
        print("\n✅ Sổ bot khớp với OKX (chênh lệch < 1%).")


if __name__ == "__main__":
    main()
