#!/usr/bin/env python3
"""
Bảng điểm hiệu suất bot: đọc state từng cặp (bot_state_*.json) và dataset lệnh demo,
in ra win rate, profit factor, PnL, phí... để phân tích/phát triển.

Chạy: python3 scoreboard.py
"""
import glob
import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS = os.path.join(BASE_DIR, "deployment_artifacts")


def stats_from_trades(trades: list) -> dict:
    closed = [t for t in trades if t.get("pnl_pct") is not None]
    wins = [t["pnl_pct"] for t in closed if t["pnl_pct"] > 0]
    losses = [abs(t["pnl_pct"]) for t in closed if t["pnl_pct"] <= 0]
    gross_win = sum(wins)
    gross_loss = sum(losses)
    return {
        "n": len(closed),
        "win_rate": (len(wins) / len(closed) * 100) if closed else 0.0,
        "profit_factor": (gross_win / gross_loss) if gross_loss > 0 else None,
        "total_pnl_pct": sum(t["pnl_pct"] for t in closed),
        "avg_win": (sum(wins) / len(wins)) if wins else 0.0,
        "avg_loss": (sum(losses) / len(losses)) if losses else 0.0,
    }


def main():
    print("=" * 72)
    print("SCOREBOARD BOT OKX")
    print("=" * 72)

    state_files = sorted(glob.glob(os.path.join(ARTIFACTS, "bot_state_*.json")))
    legacy = os.path.join(ARTIFACTS, "bot_state.json")
    if os.path.exists(legacy):
        state_files.append(legacy)
    if not state_files:
        print("Chưa có state file nào - bot chưa chạy.")
    for path in state_files:
        st = json.load(open(path, encoding="utf-8"))
        name = os.path.basename(path).replace("bot_state_", "").replace(".json", "")
        eq = st.get("bot_usdt_free", 0) + st.get("bot_btc_held", 0) * float(st.get("last_entry_px") or 0)
        s = stats_from_trades(st.get("orders_history") or [])
        pf = f"{s['profit_factor']:.2f}" if s["profit_factor"] is not None else "n/a"
        print(f"\n[{name}]")
        print(f"  Vốn sổ    : {st.get('budget_cap_usdt')} USDT | free {st.get('bot_usdt_free'):.4f} | BTC {st.get('bot_btc_held'):.8f}")
        print(f"  Trạng thái: {'HALTED: ' + str(st.get('halt_reason')) if st.get('halted') else 'hoạt động'}")
        print(f"  Lệnh đã đóng: {s['n']} | win rate {s['win_rate']:.1f}% | PF {pf} | tổng PnL {s['total_pnl_pct']:+.2f}%")
        if s["n"]:
            print(f"  Trung bình : thắng +{s['avg_win']:.2f}% | thua -{s['avg_loss']:.2f}%")

    ds_path = os.path.join(ARTIFACTS, "demo_order_dataset.jsonl")
    if os.path.exists(ds_path):
        recs = [json.loads(l) for l in open(ds_path, encoding="utf-8")]
        by_type = {}
        for r in recs:
            by_type[r["record_type"]] = by_type.get(r["record_type"], 0) + 1
        sells = [r for r in recs if r["record_type"] == "sell_filled"]
        total_fee = sum(abs(float(r.get("fee") or 0)) for r in recs if r["record_type"] in ("buy_filled", "sell_filled") and r.get("feeCcy") == "USDT")
        print(f"\n[Dataset demo] {len(recs)} records: {by_type}")
        if sells:
            pnls = [r.get("roundtrip_pnl_pct") or 0 for r in sells]
            lat = [r.get("latency_sec") or 0 for r in recs if r.get("latency_sec")]
            print(f"  Round-trip hoàn tất: {len(sells)} | PnL gross TB {sum(pnls)/len(pnls):+.4f}%")
            if lat:
                print(f"  Latency khớp TB   : {sum(lat)/len(lat):.2f}s")
        print(f"  Tổng phí (USDT)   : {total_fee:.4f}")
    print("=" * 72)


if __name__ == "__main__":
    main()
