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

## Test đặt lệnh trên OKX Demo & thu dataset
Workflow thủ công: **Demo Order Roundtrip Test (Manual)** (`.github/workflows/demo_order_roundtrip_test.yml`).

Mỗi lần chạy, `demo_order_test.py` thực hiện trên OKX Demo:
1. Market BUY ~10 USDT
2. Đặt stop-loss (algo order `trigger`)
3. Hủy stop-loss
4. Market SELL toàn bộ vị thế

Toàn bộ kết quả (order id, giá khớp, phí, latency, snapshot thị trường, PnL round-trip)
được ghi vào `deployment_artifacts/demo_order_dataset.jsonl` và tự commit lên repo
làm dữ liệu phân tích/phát triển model.

> Lưu ý: nếu script lỗi giữa chừng sau bước BUY, vị thế mua có thể còn lại trên tài khoản demo.

## Backtest chiến lược
```bash
python backtest.py --bars 2000
```
Tải nến 1D lịch sử BTC-USDT từ OKX (public), mô phỏng đúng logic tín hiệu của bot với:
- RandomForest train **walk-forward** (chỉ dùng dữ liệu quá khứ, retrain mỗi 20 bar)
- Vào lệnh ở giá mở cửa nến kế tiếp sau tín hiệu (không lookahead)
- Phí 0.1%/chiều, stop-loss khớp trong nến theo giá Low
- So sánh với Buy & Hold; lưu tóm tắt vào `deployment_artifacts/backtest_summary.json`

## Unit tests
```bash
python -m unittest discover -s tests -v
```

## → Tính năng & cấu hình mới nhất

| Biến môi trường | Mặc định | Ý nghĩa |
|---|---|---|
| `TAKE_PROFIT_ATR_MULT` | `0` (tắt) | khoảng cách take-profit = N × khoảng cách stop-loss; backtest cho thấy TP làm giảm hiệu suất |
| `TRAILING_STOP_ENABLED` | `false` | dời SL lên theo giá; backtest cho thấy trailing làm giảm hiệu suất |
| `INST_IDS` | `BTC-USDT` | danh sách cặp, cách nhau bởi dấu phẩy; vốn chia đều, mỗi cặp 1 sổ riêng |

- **SL/TP server-side**: sau khi mua, bot đặt 2 lệnh algo `trigger` (stop-loss + take-profit) ngay trên OKX,
  nên vẫn được bảo vệ dù bot không chạy.
- **Đồng bộ SL/TP mồ côi**: mỗi chu kỳ bot kiểm tra trạng thái 2 lệnh algo; nếu đã khớp trên sàn thì cập nhật sổ và ghi lịch sử.
- **Kelly sizing**: sau khi có ≥10 lệnh đã đóng, tỷ lệ vốn mỗi lệnh chuyển sang fractional Kelly (¼), giới hạn 15–50%.
- **Scoreboard**: `python3 scoreboard.py` in bảng điểm; báo cáo ngày trên Telegram cũng kèm số liệu này.
- **Health monitor**: workflow `Bot Health Monitor` chạy mỗi 30 phút, cảnh báo Telegram nếu bot im lặng >3h (cooldown 6h), báo lại khi hồi phục.

## Roadmap
1. [ ] Chạy DEMO trên GitHub Actions 2–4 tuần, theo dõi reconcile số dư.
2. [ ] Chuyển sang VPS, bật `LIVE_TRADING_ENABLED=true` với tiền thật.
3. [ ] Viết backtest để kiểm chứng chiến lược trước khi đổ vốn lớn.

## Rủi ro
- Giao dịch crypto có rủi ro mất vốn. Vốn test đề xuất: 1.5tr VND (~$60).
- Kill-switch đã được thiết lập: -3%/ngày và -5% drawdown tổng thể.
