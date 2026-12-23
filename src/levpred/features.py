"""슬롯별 입력 변수 (계획서 7장 v1, 가격 기반).

시점 일치 원칙: 각 슬롯의 변수는 '공개 시각 − 15분' 이전에 끝난 5분봉만 사용한다
(무료 플랜의 SIP 15분 지연을 그대로 가정한 보수적 기준). 일 단위 변수는 전 거래일까지의 값.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BAR = pd.Timedelta(minutes=5)
DELAY = pd.Timedelta(minutes=15)
REG_MIN = 390.0
NS = "datetime64[ns, UTC]"

RET_COLS = ["ret_1d", "ret_5d", "ret_20d", "ma20_gap", "gap_now", "ret_since_open", "first30"]
VOL_COLS = ["vol_5d", "vol_20d", "ewm_vol", "intra_vol"]


def tag_sessions(bars: pd.DataFrame, sch: pd.DataFrame) -> pd.DataFrame:
    """5분봉마다 소속 거래일·정규장 여부·봉 종료 시각을 붙인다."""
    b = bars.reset_index().rename(columns={"index": "timestamp"})
    b["timestamp"] = b["timestamp"].astype(NS)
    b = b.sort_values("timestamp")
    s = sch.reset_index()[["session", "open", "close"]].rename(columns={"close": "sess_close"})
    s["open"], s["sess_close"] = s["open"].astype(NS), s["sess_close"].astype(NS)
    s = s.sort_values("open")
    b = pd.merge_asof(b, s, left_on="timestamp", right_on="open", direction="backward")
    b["regular"] = (b["timestamp"] < b["sess_close"]).fillna(False).astype(bool)
    b["end"] = b["timestamp"] + BAR
    return b


def daily_table(tagged: pd.DataFrame, extend_to=None) -> pd.DataFrame:
    """extend_to: 아직 봉이 없는 다음 거래일들(실시간 morning/preopen 슬롯). 마지막 거래일 뒤에만 빈 행을 붙인다."""
    reg = tagged[tagged["regular"]]
    d = reg.groupby("session").agg(open_px=("vwap", "first"), close_px=("close", "last"), volume=("volume", "sum"))
    if extend_to is not None and len(d):
        extra = sorted(x for x in set(extend_to) if x > d.index.max())
        if extra:
            d = pd.concat([d, pd.DataFrame(index=pd.Index(extra, name="session"), columns=d.columns, dtype=float)])
    r = d["close_px"].pct_change(fill_method=None) * 100
    f = pd.DataFrame(index=d.index)
    f["ret_1d"] = r
    f["ret_5d"] = (d["close_px"] / d["close_px"].shift(5) - 1) * 100
    f["ret_20d"] = (d["close_px"] / d["close_px"].shift(20) - 1) * 100
    f["ma20_gap"] = (d["close_px"] / d["close_px"].rolling(20).mean() - 1) * 100
    f["vol_5d"] = r.rolling(5).std()
    f["vol_20d"] = r.rolling(20).std()
    f["ewm_vol"] = r.ewm(span=20, min_periods=10).std()
    f["volu_ratio"] = d["volume"] / d["volume"].rolling(20).mean()
    f["avg_volume20"] = d["volume"].rolling(20).mean()
    f["close_px"] = d["close_px"]
    lagged = f.shift(1)                       # 거래일 d 의 변수 = d-1 까지의 정보
    lagged["open_px"] = d["open_px"]          # 당일 시가(장중 슬롯에서만, 컷오프 검사 후 사용)
    return lagged


def intraday_cum(tagged: pd.DataFrame) -> pd.DataFrame:
    reg = tagged[tagged["regular"]].copy()
    g = reg.groupby("session")
    lr = np.log(reg["close"]).groupby(reg["session"]).diff()
    reg["r"] = lr.fillna(0.0)
    reg["n"] = g.cumcount() + 1
    reg["s1"] = reg.groupby("session")["r"].cumsum()
    reg["s2"] = (reg["r"] ** 2).groupby(reg["session"]).cumsum()
    reg["cumvol"] = g["volume"].cumsum()
    return reg[["end", "session", "close", "n", "s1", "s2", "cumvol", "open"]]


def slot_features(bars: pd.DataFrame, sched: pd.DataFrame, sch: pd.DataFrame) -> pd.DataFrame:
    """sched: session, slot, publish, entry_bar, exit_bar. 반환: sched 순서와 같은 행의 변수."""
    tagged = tag_sessions(bars, sch)
    daily = daily_table(tagged, extend_to=sched["session"].unique())
    cum = intraday_cum(tagged).sort_values("end")
    allb = tagged[["end", "close"]].sort_values("end")

    s = sched[["session", "slot", "publish", "entry_bar", "exit_bar"]].copy()
    for col in ["publish", "entry_bar", "exit_bar"]:
        s[col] = s[col].astype(NS)
    s["cutoff"] = s["publish"] - DELAY
    s["_i"] = np.arange(len(s))
    s = s.sort_values("cutoff")
    last = pd.merge_asof(s, allb.rename(columns={"end": "cutoff", "close": "last_px"}), on="cutoff", direction="backward")
    c = cum.rename(columns={"end": "cutoff", "session": "cum_session"})
    last = pd.merge_asof(last, c, on="cutoff", direction="backward")
    last = last.sort_values("_i").reset_index(drop=True)

    d = daily.reindex(last["session"]).reset_index(drop=True)
    out = pd.DataFrame(index=last.index)
    for col in ["ret_1d", "ret_5d", "ret_20d", "ma20_gap", "vol_5d", "vol_20d", "ewm_vol", "volu_ratio"]:
        out[col] = d[col].to_numpy()
    prev_close = d["close_px"].to_numpy()
    out["gap_now"] = (last["last_px"].to_numpy() / prev_close - 1) * 100
    same = (last["cum_session"] == last["session"]).to_numpy()
    open_px = d["open_px"].to_numpy()
    out["ret_since_open"] = np.where(same, (last["close"].to_numpy() / open_px - 1) * 100, np.nan)
    sd = np.sqrt(np.maximum(last["s2"] / last["n"] - (last["s1"] / last["n"]) ** 2, 0)) * 100
    out["intra_vol"] = np.where(same & (last["n"].to_numpy() >= 3), sd, np.nan)
    out["cumvol_ratio"] = np.where(same, last["cumvol"].to_numpy() / d["avg_volume20"].to_numpy(), np.nan)
    # 첫 30분 수익률: 개장 후 30분 봉이 컷오프 이전에 끝났을 때만
    open_ts = last["open"]
    f30 = cum.set_index(["session", "end"])["close"]
    key = pd.MultiIndex.from_arrays([last["session"], open_ts + pd.Timedelta(minutes=30)])
    px30 = f30.reindex(key).to_numpy()
    ok30 = same & ((open_ts + pd.Timedelta(minutes=30)) <= last["cutoff"]).to_numpy()
    out["first30"] = np.where(ok30, (px30 / open_px - 1) * 100, np.nan)
    out["remain_min"] = ((last["exit_bar"] + BAR) - last["entry_bar"]).dt.total_seconds().to_numpy() / 60
    return out


def scale_for_leverage(f: pd.DataFrame, L: float) -> pd.DataFrame:
    """레버리지 상품으로 계산한 변수를 기초자산 기준으로 근사 변환(FANG+ 전용)."""
    f = f.copy()
    for c in RET_COLS:
        f[c] = f[c] / L
    for c in VOL_COLS:
        f[c] = f[c] / abs(L)
    return f
