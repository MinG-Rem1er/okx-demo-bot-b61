# okx-demo-bot-b61

Bot giao dịch BTC-USDT trên OKX (Demo → Real), phiên bản cứng cáp cho test trên GitHub Actions.

## Cấu trúc
- `bot_b61_okx_demo.py` — bot chính
- `.env.example` — mẫu biến môi trường (không chứa secret, **không commit .env thật**)
- `reconcile_check.py` — script so sánh sổ bot với số dư thật trên OKX
- `deployment_artifacts/` — state JSON + log (được commit lại sau mỗi run)
- `.github/workflows/run_bot_b61_okx_demo.yml` — cron mỗi giờ trên GitHub Actions

## Bảo mật
- `.env` **không được commit** lên GitHub.
- API key OKX để trong GitHub Secrets (Settings → Secrets and variables → Actions).
- Chỉ cấp quyền **Trade** cho API key OKX, **không cấp Withdraw**.

## Chạy test trên GitHub Actions
1. Copy `.env.example` thành `.env` (chạy local) hoặc điền GitHub Secrets.
2. Set `LIVE_TRADING_ENABLED=false`, `DEMO_MODE=true`.
3. Push lên GitHub → tab Actions sẽ tự chạy mỗi giờ.
4. Theo dõi `deployment_artifacts/execution.log` và `bot_state.json`.

## So sánh với dữ liệu thật OKX
```bash
python reconcile_check.py
```
Script này đọc `bot_state.json` và gọi OKX API để lấy số dư thực, sau đó báo cáo chênh lệch.

## Roadmap
1. [ ] Chạy DEMO trên GitHub Actions 2–4 tuần, theo dõi reconcile số dư.
2. [ ] Chuyển sang VPS, bật `LIVE_TRADING_ENABLED=true` với tiền thật.
3. [ ] Viết backtest để kiểm chứng chiến lược trước khi đổ vốn lớn.

## Rủi ro
- Giao dịch crypto có rủi ro mất vốn. Vốn test đề xuất: 1.5tr VND (~$60).
- Kill-switch đã được thiết lập: -3%/ngày và -5% drawdown tổng thể.
