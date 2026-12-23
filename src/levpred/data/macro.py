"""거시 지표 수집(계획서 5장).

- FRED: 관측일 + 발표 지연(일별 1영업일, 달러지수 5영업일)을 '사용 가능일'로 저장 → 그 날 이후에만 변수로 사용(시점 일치)
- ECOS: 원/달러 매매기준율(731Y001 / 0000001), 비용·원화 환산용
"""
from __future__ import annotations

import pandas as pd
import requests

from levpred.config import require_env
from levpred.data.alpaca_io import RAW

FRED_SERIES = {
    "DGS2": "미국 2년 국채금리",
    "DGS10": "미국 10년 국채금리",
    "DTWEXBGS": "달러 지수(광의)",
    "DCOILWTICO": "WTI 유가",
    "VIXCLS": "VIX",
    "SOFR": "SOFR(상품 차입비용)",
}
MACRO = RAW / "macro"


# 시장 시세형 지표는 소급 수정이 거의 없으므로, 관측일 + 보수적 발표 지연으로 '사용 가능일'을 정한다.
# (일별 시리즈는 ALFRED 최초발표 조회가 빈티지 수 제한에 걸려 400 오류가 남)
RELEASE_LAG_BDAYS = {"DGS2": 1, "DGS10": 1, "DCOILWTICO": 1, "VIXCLS": 1, "SOFR": 1, "DTWEXBGS": 5}


def fred_first_release(series_id: str, start: str = "2015-06-01") -> pd.DataFrame:
    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {"series_id": series_id, "api_key": require_env("FRED_API_KEY"), "file_type": "json",
              "observation_start": start}
    r = requests.get(url, params=params, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"FRED {series_id} 오류 {r.status_code}: {r.text[:300]}")
    obs = pd.DataFrame(r.json()["observations"])
    date = pd.to_datetime(obs["date"])
    lag = RELEASE_LAG_BDAYS.get(series_id, 1)
    df = pd.DataFrame({
        "date": date.dt.date,
        "available": (date + pd.offsets.BDay(lag)).dt.date,   # 이 날짜의 아침 슬롯부터 사용
        "value": pd.to_numeric(obs["value"], errors="coerce"),
    }).dropna(subset=["value"])
    return df.sort_values("date").reset_index(drop=True)


def ecos_usdkrw(start: str = "20160101", end: str | None = None) -> pd.DataFrame:
    end = end or pd.Timestamp.now().strftime("%Y%m%d")
    key = require_env("ECOS_API_KEY")
    url = f"https://ecos.bok.or.kr/api/StatisticSearch/{key}/json/kr/1/100000/731Y001/D/{start}/{end}/0000001"
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    j = r.json()
    if "StatisticSearch" not in j:
        raise RuntimeError(f"ECOS 응답 오류: {j}")
    rows = j["StatisticSearch"]["row"]
    df = pd.DataFrame({"date": pd.to_datetime([x["TIME"] for x in rows]).date,
                       "usdkrw": pd.to_numeric([x["DATA_VALUE"] for x in rows], errors="coerce")})
    return df.dropna().sort_values("date").reset_index(drop=True)


def collect_all() -> None:
    MACRO.mkdir(parents=True, exist_ok=True)
    for sid, name in FRED_SERIES.items():
        df = fred_first_release(sid)
        df.to_parquet(MACRO / f"fred_{sid}.parquet", index=False)
        lag = (pd.to_datetime(df["available"]) - pd.to_datetime(df["date"])).dt.days.median()
        print(f"FRED {sid:<10} {name}: {len(df):,}개, {df['date'].min()}~{df['date'].max()}, 사용 가능일까지 중앙값 {lag:.0f}일")
    fx = ecos_usdkrw()
    fx.to_parquet(MACRO / "ecos_usdkrw.parquet", index=False)
    print(f"ECOS 원/달러: {len(fx):,}개, {fx['date'].min()}~{fx['date'].max()}, 최근 {fx['usdkrw'].iloc[-1]:.1f}")
