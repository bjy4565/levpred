"""Alpaca 시세 수집과 Parquet 저장.

- 일봉: 분할·배당 조정(Adjustment.ALL) → data/raw/daily/{SYM}.parquet
- 5분봉: 분할 조정(Adjustment.SPLIT), 장전·장후 포함, bar 마다 vwap 포함 → data/raw/bars5m/{SYM}/{YEAR}.parquet
  (진입·청산 기준이 5분 VWAP 이므로 1분봉이 필요 없음. 1분봉 대비 요청 수 약 1/5)
- 모든 시각은 UTC 로 저장한다.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from concurrent.futures import ThreadPoolExecutor, as_completed

from levpred.config import ROOT, require_env

RAW = ROOT / "data" / "raw"
COLUMNS = ["symbol", "timestamp", "open", "high", "low", "close", "volume", "trade_count", "vwap"]


def make_client() -> StockHistoricalDataClient:
    return StockHistoricalDataClient(require_env("ALPACA_API_KEY"), require_env("ALPACA_SECRET_KEY"))


def safe_end() -> datetime:
    """무료 플랜은 최근 15분 SIP 조회 불가 → 20분 전까지만 요청."""
    return datetime.now(timezone.utc) - timedelta(minutes=20)


def to_tidy(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=COLUMNS)
    out = df.reset_index()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    for col in COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    return out[COLUMNS].sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def fetch_bars(client, symbols, timeframe, start, end, adjustment, retries: int = 5) -> pd.DataFrame:
    req = StockBarsRequest(symbol_or_symbols=symbols, timeframe=timeframe, start=start, end=end,
                           feed=DataFeed.SIP, adjustment=adjustment)
    for attempt in range(retries):
        try:
            return to_tidy(client.get_stock_bars(req).df)
        except Exception as e:  # noqa: BLE001  (429·일시 장애 재시도)
            wait = 5 * (attempt + 1)
            print(f"  재시도 {attempt + 1}/{retries} ({type(e).__name__}: {e}) {wait}초 대기")
            time.sleep(wait)
    raise RuntimeError(f"{symbols} {start:%Y-%m-%d}~{end:%Y-%m-%d} 수집 실패")


def daily_path(sym: str) -> Path:
    return RAW / "daily" / f"{sym}.parquet"


FIVE_MIN = TimeFrame(5, TimeFrameUnit.Minute)


def minute_path(sym: str, year: int) -> Path:
    return RAW / "bars5m" / sym / f"{year}.parquet"


def collect_daily(client, symbols, start: datetime) -> None:
    end = safe_end()
    for i, sym in enumerate(symbols, 1):
        df = fetch_bars(client, sym, TimeFrame.Day, start, end, Adjustment.ALL)
        daily_path(sym).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(daily_path(sym), index=False)
        first = df["timestamp"].min().date() if len(df) else "-"
        print(f"[{i}/{len(symbols)}] {sym}: {len(df)}일 (시작 {first})")


def collect_minute(client, start_years: dict[str, int], workers: int = 4, refresh_current: bool = True) -> None:
    """종목·연도별 5분봉을 병렬(workers 개)로 받아 연 단위 파일로 저장.

    start_years: {티커: 시작 연도}. 이미 받은 과거 연도는 건너뛰므로 끊겨도 이어받기 가능.
    분당 200회 한도에 걸리면 fetch_bars 의 재시도가 대기 후 다시 요청한다.
    """
    end_all = safe_end()
    this_year = end_all.year
    tasks = []
    for sym, y0 in start_years.items():
        for year in range(y0, this_year + 1):
            path = minute_path(sym, year)
            if path.exists() and not (refresh_current and year == this_year):
                continue
            tasks.append((sym, year))
    print(f"받을 작업 {len(tasks)}개(종목×연도), 동시 {workers}개")

    def job(sym: str, year: int) -> str:
        start = datetime(year, 1, 1, tzinfo=timezone.utc)
        end = min(datetime(year + 1, 1, 1, tzinfo=timezone.utc), end_all)
        path = minute_path(sym, year)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            # 이어받기: 저장된 마지막 봉 3일 전부터만 받아 합침(매일 갱신 시 데이터량 1/100 이하)
            old = pd.read_parquet(path)
            if len(old):
                since = old["timestamp"].max().to_pydatetime() - timedelta(days=3)
                new = fetch_bars(client, sym, FIVE_MIN, since, end, Adjustment.SPLIT)
                ov = old.merge(new, on="timestamp", suffixes=("_o", "_n"))
                ratio = (ov["close_n"] / ov["close_o"]).median() if len(ov) else 1.0
                if abs(ratio - 1) < 0.005:      # 겹치는 구간 가격이 같으면(분할 없음) 이어붙임
                    df = pd.concat([old[old["timestamp"] < new["timestamp"].min()] if len(new) else old, new])
                    df = df.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
                    df.to_parquet(path, index=False)
                    return f"{sym} {year}: +{len(new):,}행 이어받음 (총 {len(df):,})"
                # 주식 분할 등으로 과거 가격이 바뀌었으면 그해 전체를 다시 받음
        df = fetch_bars(client, sym, FIVE_MIN, start, end, Adjustment.SPLIT)
        df.to_parquet(path, index=False)
        return f"{sym} {year}: {len(df):,}행"

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(job, s, y): (s, y) for s, y in tasks}
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                msg = fut.result()
            except Exception as e:  # noqa: BLE001  (한 작업 실패가 전체를 멈추지 않게)
                s, y = futures[fut]
                msg = f"{s} {y}: 실패 {e} (다시 실행하면 이 작업만 재시도)"
            print(f"[{n}/{len(tasks)}] {msg} (경과 {time.time() - t0:.0f}초)", flush=True)
