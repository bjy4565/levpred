"""Alpaca 무료(Paper Only) 계정으로 과거 SIP 데이터가 조회되는지 확인한다.

실행: python scripts/check_alpaca.py
통과 조건: 1)~3) 모두 OK
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alpaca.data.enums import DataFeed  # noqa: E402
from alpaca.data.historical import StockHistoricalDataClient  # noqa: E402
from alpaca.data.requests import StockBarsRequest, StockQuotesRequest  # noqa: E402
from alpaca.data.timeframe import TimeFrame  # noqa: E402

from levpred.config import require_env  # noqa: E402


def check(label, fn):
    try:
        msg = fn()
        print(f"[OK]   {label}: {msg}")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] {label}: {type(e).__name__}: {e}")
        return False


def main() -> int:
    client = StockHistoricalDataClient(require_env("ALPACA_API_KEY"), require_env("ALPACA_SECRET_KEY"))
    start = datetime(2021, 3, 1, 14, 30, tzinfo=timezone.utc)  # 09:30 ET
    end = start + timedelta(minutes=30)

    def sip_bars():
        req = StockBarsRequest(symbol_or_symbols=["SPY", "SOXL"], timeframe=TimeFrame.Minute,
                               start=start, end=end, feed=DataFeed.SIP)
        df = client.get_stock_bars(req).df
        return f"{len(df)}행 (2021-03-01 개장 30분, SPY·SOXL 1분봉)"

    def sip_quotes():
        req = StockQuotesRequest(symbol_or_symbols="SOXL", start=start, end=start + timedelta(seconds=10),
                                 feed=DataFeed.SIP)
        df = client.get_stock_quotes(req).df
        return f"{len(df)}행 (SOXL 호가 10초)"

    def daily_2016():
        req = StockBarsRequest(symbol_or_symbols="SPY", timeframe=TimeFrame.Day,
                               start=datetime(2016, 1, 4, tzinfo=timezone.utc),
                               end=datetime(2016, 1, 15, tzinfo=timezone.utc), feed=DataFeed.SIP)
        df = client.get_stock_bars(req).df
        return f"{len(df)}행 (2016-01 SPY 일봉)"

    results = [
        check("1) SIP 과거 분봉", sip_bars),
        check("2) SIP 과거 호가", sip_quotes),
        check("3) 2016년 일봉", daily_2016),
    ]
    print("\n결과:", "통과" if all(results) else "실패 항목을 Claude에게 알려주세요")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
