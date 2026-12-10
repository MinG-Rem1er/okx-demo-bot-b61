#!/usr/bin/env python3
"""
Test round-trip đặt lệnh trên OKX Demo và ghi dataset để phân tích.

Luồng: market BUY nhỏ -> đặt stop-loss conditional -> hủy stop-loss -> market SELL.
Mỗi bước được ghi lại (order id, giá khớp, phí, trạng thái, snapshot thị trường)
vào deployment_artifacts/demo_order_dataset.jsonl để dùng cho phân tích/ML sau này.
"""
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone

# Tái sử dụng các helper đã có trong bot chính (cùng thư mục)
from bot_b61_okx_demo import (
    BASE_DIR,
    DEMO_MODE,
    INST_ID,
    STATE_DIR,
    ceil_to_step,
    floor_to_step,
    okx_request,
    wait_order,
)

DATASET_PATH = os.path.join(STATE_DIR, "demo_order_dataset.jsonl")
TEST_NOTIONAL_USDT = float(os.getenv("TEST_NOTIONAL_USDT", "10"))


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def record(kind: str, payload: dict):
    """Ghi 1 dòng dataset JSONL."""
    rec = {"recorded_at_utc": now_iso(), "record_type": kind, **payload}
    with open(DATASET_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[dataset] {kind}: {json.dumps(payload, ensure_ascii=False)[:200]}")


def market_snapshot() -> dict:
    """Chụp nhanh thị trường tại thời điểm giao dịch để làm feature sau này."""
    try:
        tick = okx_request("GET", f"/api/v5/market/ticker?instId={INST_ID}", private=False)["data"][0]
        candles = okx_request(
            "GET", f"/api/v5/market/candles?instId={INST_ID}&bar=1D&limit=5", private=False
        )["data"]
        return {
            "last": float(tick["last"]),
            "bid": float(tick.get("bidPx") or 0),
            "ask": float(tick.get("askPx") or 0),
            "vol_24h": float(tick.get("vol24h") or 0),
            "daily_closes": [float(k[4]) for k in reversed(candles)],
        }
    except Exception as exc:
        print(f"[snapshot] lỗi: {exc}")
        return {}


def order_result_fields(od: dict) -> dict:
    """Trích các trường quan trọng từ order detail OKX."""
    return {
        "ordId": od.get("ordId"),
        "state": od.get("state"),
        "side": od.get("side"),
        "sz": od.get("sz"),
        "accFillSz": od.get("accFillSz"),
        "avgPx": od.get("avgPx"),
        "fee": od.get("fee"),
        "feeCcy": od.get("feeCcy"),
        "fillPx": od.get("fillPx"),
        "fillTime": od.get("fillTime"),
    }


def main():
    run_started = now_iso()
    print(f"=== DEMO ROUND-TRIP TEST | {INST_ID} | demo={DEMO_MODE} | {run_started} ===")

    if not DEMO_MODE:
        print("TỪ CHỐI: script này chỉ chạy khi DEMO_MODE=true (sàn thật không được đụng tới).")
        sys.exit(1)

    inst = okx_request(
        "GET", f"/api/v5/public/instruments?instType=SPOT&instId={INST_ID}", private=False
    )["data"][0]
    min_sz, lot_sz, tick_sz = inst["minSz"], inst["lotSz"], inst["tickSz"]

    snap_entry = market_snapshot()
    price_ref = snap_entry.get("last") or 0.0
    if price_ref <= 0:
        raise RuntimeError("Không lấy được giá tham chiếu.")

    # Kích thước test: ~TEST_NOTIONAL_USDT, tối thiểu gấp 5 lần minSz
    raw_sz = TEST_NOTIONAL_USDT / price_ref
    sz_str = floor_to_step(max(raw_sz, float(min_sz) * 5), lot_sz)
    min_buy_str = ceil_to_step(float(min_sz) * 1.005, lot_sz)
    if float(sz_str) < float(min_buy_str):
        raise RuntimeError(f"sz test quá nhỏ: {sz_str} < {min_buy_str}")

    record("test_start", {
        "instId": INST_ID,
        "test_notional_usdt": TEST_NOTIONAL_USDT,
        "sz": sz_str,
        "rules": {"minSz": min_sz, "lotSz": lot_sz, "tickSz": tick_sz},
        "market_snapshot": snap_entry,
    })

    # ---------- Bước 1: market BUY ----------
    t0 = time.time()
    buy_resp = okx_request("POST", "/api/v5/trade/order", body_dict={
        "instId": INST_ID, "tdMode": "cash", "side": "buy",
        "ordType": "market", "sz": sz_str, "tgtCcy": "base_ccy",
    }, private=True)
    if buy_resp.get("code") != "0":
        record("buy_rejected", {"response": buy_resp})
        raise RuntimeError(f"BUY bị từ chối: {buy_resp}")
    buy_od = wait_order(INST_ID, buy_resp["data"][0]["ordId"])
    buy_fields = order_result_fields(buy_od)
    fill_sz = float(buy_od.get("accFillSz") or sz_str)
    avg_px = float(buy_od.get("avgPx") or price_ref)
    fee_val = abs(float(buy_od.get("fee") or 0.0))
    fee_ccy = buy_od.get("feeCcy", "BTC")
    net_btc = max(0.0, fill_sz - (fee_val if fee_ccy == "BTC" else 0.0))
    record("buy_filled", {
        **buy_fields,
        "latency_sec": round(time.time() - t0, 3),
        "net_btc_after_fee": round(net_btc, 8),
    })

    # ---------- Bước 2: đặt stop-loss conditional ----------
    sl_px = floor_to_step(avg_px * 0.98, tick_sz)
    sl_resp = okx_request("POST", "/api/v5/trade/order", body_dict={
        "instId": INST_ID, "tdMode": "cash", "side": "sell",
        "ordType": "conditional", "sz": str(net_btc),
        "triggerPx": str(sl_px), "orderPx": str(sl_px),
        "triggerType": "fill_price",
    }, private=True)
    sl_id = (sl_resp.get("data") or [{}])[0].get("ordId") if sl_resp.get("code") == "0" else None
    record("stop_loss_placed", {
        "ok": sl_resp.get("code") == "0",
        "ordId": sl_id,
        "triggerPx": sl_px,
        "sz": str(net_btc),
        "response_code": sl_resp.get("code"),
        "response_data": sl_resp.get("data"),
    })

    # ---------- Bước 3: hủy stop-loss ----------
    if sl_id:
        cancel_resp = okx_request("POST", "/api/v5/trade/cancel-order", body_dict={
            "instId": INST_ID, "ordId": sl_id,
        }, private=True)
        record("stop_loss_canceled", {
            "ok": cancel_resp.get("code") == "0",
            "ordId": sl_id,
            "response_code": cancel_resp.get("code"),
            "response_data": cancel_resp.get("data"),
        })

    # ---------- Bước 4: market SELL toàn bộ vị thế ----------
    sell_sz = floor_to_step(net_btc, lot_sz)
    if float(sell_sz) < float(min_sz):
        record("sell_skipped", {"sell_sz": sell_sz, "minSz": min_sz})
    else:
        t1 = time.time()
        sell_resp = okx_request("POST", "/api/v5/trade/order", body_dict={
            "instId": INST_ID, "tdMode": "cash", "side": "sell",
            "ordType": "market", "sz": sell_sz, "tgtCcy": "base_ccy",
        }, private=True)
        if sell_resp.get("code") != "0":
            record("sell_rejected", {"response": sell_resp})
        else:
            sell_od = wait_order(INST_ID, sell_resp["data"][0]["ordId"])
            sell_fields = order_result_fields(sell_od)
            sell_px = float(sell_od.get("avgPx") or 0)
            pnl_pct = (sell_px / avg_px - 1) * 100 if avg_px else 0.0
            record("sell_filled", {
                **sell_fields,
                "latency_sec": round(time.time() - t1, 3),
                "roundtrip_pnl_pct": round(pnl_pct, 4),
                "market_snapshot": market_snapshot(),
            })

    record("test_end", {"duration_sec": round(time.time() - t0, 2)})
    print("=== HOÀN TẤT ROUND-TRIP TEST ===")


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(traceback.format_exc())
        try:
            record("test_error", {"error_type": type(err).__name__, "error": str(err)})
        except Exception:
            pass
        raise
