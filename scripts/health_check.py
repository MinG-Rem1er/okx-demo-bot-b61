#!/usr/bin/env python3
"""
Health check: cảnh báo Telegram nếu workflow bot không có lần chạy thành công nào
trong STALE_HOURS giờ. Có cooldown để không spam, và báo "đã hồi phục" khi bot chạy lại.

Chạy trong GitHub Actions (có GH_TOKEN sẵn); có thể chạy local với GH_TOKEN là PAT.
"""
import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

REPO = os.getenv("REPO", "MinG-Rem1er/okx-demo-bot-b61")
GH_TOKEN = os.getenv("GH_TOKEN", "")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
WORKFLOW_FILE = "run_bot_b61_okx_demo.yml"
STALE_HOURS = float(os.getenv("STALE_HOURS", "3"))
ALERT_COOLDOWN_HOURS = float(os.getenv("ALERT_COOLDOWN_HOURS", "6"))
ALERT_STATE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "deployment_artifacts", "health_alert.json",
)


def gh_get(path: str) -> dict:
    req = urllib.request.Request(
        f"https://api.github.com{path}",
        headers={
            "Authorization": f"Bearer {GH_TOKEN}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "Mozilla/5.0",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode())


def send_telegram(text: str) -> bool:
    if not (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID):
        print("Thiếu Telegram secrets, bỏ qua gửi tin.")
        return False
    payload = urllib.parse.urlencode({
        "chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML",
    }).encode()
    req = urllib.request.Request(
        f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
        data=payload, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return bool(json.loads(resp.read().decode()).get("ok"))
    except Exception as exc:
        print(f"Telegram lỗi: {exc}")
        return False


def load_alert_state() -> dict:
    if os.path.exists(ALERT_STATE_PATH):
        try:
            return json.load(open(ALERT_STATE_PATH, encoding="utf-8"))
        except Exception:
            pass
    return {"last_alert_ts": None, "alert_open": False}


def save_alert_state(st: dict):
    os.makedirs(os.path.dirname(ALERT_STATE_PATH), exist_ok=True)
    with open(ALERT_STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2)


def main():
    now = datetime.now(timezone.utc)

    workflows = gh_get(f"/repos/{REPO}/actions/workflows")["workflows"]
    wf = next((w for w in workflows if w["path"].endswith(WORKFLOW_FILE)), None)
    if not wf:
        print(f"Không tìm thấy workflow {WORKFLOW_FILE} trong {REPO}.")
        return

    runs = gh_get(
        f"/repos/{REPO}/actions/workflows/{wf['id']}/runs?status=success&per_page=1"
    )["workflow_runs"]
    if not runs:
        print("Chưa có lần chạy thành công nào.")
        last_success = None
    else:
        last_success = datetime.fromisoformat(
            runs[0]["updated_at"].replace("Z", "+00:00")
        )

    stale = last_success is None or (now - last_success) > timedelta(hours=STALE_HOURS)
    alert_state = load_alert_state()

    if stale:
        age = "chưa từng chạy" if last_success is None else f"{(now - last_success).total_seconds()/3600:.1f} giờ"
        print(f"Bot có vẻ ĐÃ DỪNG (lần thành công cuối: {age}).")

        last_alert = alert_state.get("last_alert_ts")
        in_cooldown = False
        if last_alert:
            last_alert_dt = datetime.fromisoformat(last_alert)
            in_cooldown = (now - last_alert_dt) < timedelta(hours=ALERT_COOLDOWN_HOURS)

        if in_cooldown:
            print(f"Đang cooldown cảnh báo (lần cuối {last_alert}).")
            return

        sent = send_telegram(
            f"🚨 <b>BOT OKX CÓ VẺ ĐÃ DỪNG</b>\n"
            f"• Lần chạy thành công cuối: <b>{age}</b> trước\n"
            f"• Kiểm tra: https://github.com/{REPO}/actions\n"
            f"• Có thể GitHub Actions đang trễ hoặc workflow đang lỗi."
        )
        if sent:
            alert_state["last_alert_ts"] = now.isoformat()
            alert_state["alert_open"] = True
            save_alert_state(alert_state)
    else:
        print(f"Bot khỏe: lần thành công cuối {last_success.isoformat()}.")
        if alert_state.get("alert_open"):
            sent = send_telegram("✅ <b>BOT OKX ĐÃ CHẠY LẠI</b>\nBot hoạt động bình thường trở lại.")
            if sent:
                alert_state["alert_open"] = False
                save_alert_state(alert_state)


if __name__ == "__main__":
    main()
