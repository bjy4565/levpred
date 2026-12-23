r"""실험: '반등까지 보유' 스윙 규칙의 성공률·기대값 (같은 날 청산 대신 며칠 보유).

규칙은 우리가 맞춘 게 아니라 2008년에 공개된 RSI(2) 평균회귀 규칙을 그대로 사용(→ 2016~2026은 사실상 미래 검증).
  신호: 종가 기준 RSI(2) < 10 그리고 종가 > 200일 이동평균(상승 추세 속 단기 급락)
  진입: 다음 날 시가 (우리 morning 슬롯과 같은 시점)
  청산: 종가가 5일 이동평균 위로 올라온 날 종가 / 최대 10거래일 / (선택) 손절: 기초자산 −S% (종가 기준)
상품 = 3배(또는 각 종목 레버리지) 일일 재조정 복리. 왕복 비용 0.25%.
실행: python scripts\exp_swing.py
"""
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from levpred.config import ROOT, load_universe

COST, MAXH = 0.25, 10


def rsi2(c):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def trades_for(u, stop=None, thr=10, exit_mode="sma5", lev=None, entry="open", cost=COST):
    df = pd.read_parquet(ROOT / "data" / "raw" / "daily" / f"{u.proxy}.parquet")
    df["date"] = pd.to_datetime(df["timestamp"]).dt.tz_convert("America/New_York").dt.date
    df = df.set_index("date")[["open", "close"]].astype(float)
    c, o = df["close"].to_numpy(), df["open"].to_numpy()
    rs = rsi2(df["close"])
    sig = ((rs < thr) & (df["close"] > df["close"].rolling(200).mean())).to_numpy()
    rs = rs.to_numpy()
    sma5 = df["close"].rolling(5).mean().to_numpy()
    L = lev if lev is not None else u.bull_lev
    out, i, n = [], 0, len(df)
    while i < n - 1:
        if not sig[i]:
            i += 1
            continue
        # entry="open": 다음 날 미국 시가 / entry="close": 신호일 미국 종가(≈ 다음 날 아침 국내 상장 ETF 매수 근사)
        e = i + 1 if entry == "open" else i
        px0 = o[e] if entry == "open" else c[i]
        eq, why = 1.0, "max"
        k0 = e if entry == "open" else i + 1
        for k in range(k0, min(k0 + MAXH, n)):
            r = c[k] / o[k] - 1 if (entry == "open" and k == e) else c[k] / c[k - 1] - 1
            eq *= 1 + L * r
            cum = c[k] / px0 - 1
            if stop is not None and cum <= -stop / 100:
                why = "stop"
                break
            if (exit_mode == "sma5" and c[k] > sma5[k]) or (exit_mode == "profit" and c[k] > px0):
                why = "bounce"
                break
        out.append({"underlying": u.key, "signal": df.index[i], "entry": df.index[e], "exit": df.index[k],
                    "days": k - k0 + 1, "rsi": rs[i], "ret": (eq - 1) * 100 - cost, "why": why})
        i = k + 1
    return out


def report(t, name):
    t = t.copy()
    t["win"] = t["ret"] > 0
    w, l = t[t["win"]]["ret"], t[~t["win"]]["ret"]
    yrs = (pd.to_datetime(t["entry"]).max() - pd.to_datetime(t["entry"]).min()).days / 365.25
    return {"규칙": name, "거래/년": len(t) / yrs, "신호일수/년": t["signal"].nunique() / yrs, "성공률": t["win"].mean(),
            "평균이익%": w.mean(), "평균손실%": l.mean(), "거래당기대%": t["ret"].mean(), "최악%": t["ret"].min(),
            "평균보유일": t["days"].mean()}


if __name__ == "__main__":
    uni = [u for u in load_universe() if u.proxy]
    res = {}
    for stop in [None, 5.0, 3.0]:
        t = pd.DataFrame([x for u in uni for x in trades_for(u, stop)])
        t["year"] = pd.to_datetime(t["entry"]).dt.year
        res[stop] = t
    pd.set_option("display.width", 220)
    rows = [report(res[s], f"손절 {'없음' if s is None else f'−{s}%'}") for s in res]
    print(pd.DataFrame(rows).set_index("규칙").round(3).to_string())
    t = res[None]
    t["win"] = t["ret"] > 0
    print("\n연도별(손절 없음)\n", t.groupby("year").agg(거래=("ret", "size"), 성공률=("win", "mean"),
                                                   기대=("ret", "mean"), 최악=("ret", "min")).round(3).to_string())
    print("\n종목군별(손절 없음)")
    grp = {u.key: u.group for u in uni}
    print(t.assign(g=t["underlying"].map(grp)).groupby("g").agg(거래=("ret", "size"), 성공률=("win", "mean"),
                                                               기대=("ret", "mean")).round(3).to_string())
    print("\n청산 사유:", t["why"].value_counts().to_dict())
    t.to_parquet(ROOT / "data" / "processed" / "swing_trades.parquet", index=False)


def near_close_prices(sym, lead=20):
    """거래일별 '장 마감 20분 전' 가격(마감−25분에 시작한 5분봉 종가). 무료 데이터 15분 지연을 감안해 실제로 알 수 있는 값."""
    from levpred.data.calendar import sessions
    from levpred.labels import load_bars
    b = load_bars(sym)
    sch = sessions()
    idx = b.index.tz_convert("UTC") if b.index.tz is not None else b.index.tz_localize("UTC")
    s = pd.Series(b["close"].to_numpy(), index=idx)

    def at(offset_min):
        w = pd.DatetimeIndex(sch["close"]).tz_convert("UTC") - pd.Timedelta(minutes=offset_min)
        return pd.Series(s.reindex(w).to_numpy(), index=sch.index)
    return at(lead + 5), at(5)        # (마감 20분 전 가격, 정규장 마지막 5분봉 종가) — 둘 다 분할만 조정된 원가격


def trades_nearclose(u, lev=None, cost=COST, thr=10, lead=20):
    """신호·청산 판단을 '마감 20분 전 가격'으로 하고, 체결은 마감 직전(=종가)으로. 미래 정보 없음."""
    df = pd.read_parquet(ROOT / "data" / "raw" / "daily" / f"{u.proxy}.parquet")
    df["date"] = pd.to_datetime(df["timestamp"]).dt.tz_convert("America/New_York").dt.date
    c = df.set_index("date")["close"].astype(float)
    nc, rc = near_close_prices(u.proxy, lead)
    # 일봉은 배당 조정(ALL), 5분봉은 분할만 조정 → '마감 20분 전 / 정규장 종가' 비율로 환산
    # (주의: 장후 거래 마지막 봉을 쓰면 장 마감 이후 정보가 섞임 → 반드시 정규장 마지막 봉)
    ratio = (nc.reindex(c.index) / rc.reindex(c.index)).to_numpy()
    p = c.to_numpy() * ratio                                 # 일봉 조정 기준 '마감 20분 전' 가격
    cc = c.to_numpy()
    d = np.diff(cc, prepend=np.nan)
    au = pd.Series(np.clip(d, 0, None)).ewm(alpha=0.5, adjust=False).mean().to_numpy()
    ad = pd.Series(np.clip(-d, 0, None)).ewm(alpha=0.5, adjust=False).mean().to_numpy()
    n = len(cc)
    L = lev if lev is not None else u.bull_lev
    s199 = pd.Series(cc).rolling(199).sum().to_numpy()
    s4 = pd.Series(cc).rolling(4).sum().to_numpy()
    out, i = [], 1
    while i < n - 1:
        if np.isnan(p[i]) or np.isnan(s199[i - 1]):
            i += 1
            continue
        dd = p[i] - cc[i - 1]
        up, dn = 0.5 * au[i - 1] + 0.5 * max(dd, 0), 0.5 * ad[i - 1] + 0.5 * max(-dd, 0)
        rsi = 100 - 100 / (1 + up / dn) if dn > 0 else 100
        sma200 = (s199[i - 1] + p[i]) / 200
        if not (rsi < thr and p[i] > sma200):
            i += 1
            continue
        eq, why, k = 1.0, "max", i
        for k in range(i + 1, min(i + 1 + MAXH, n)):
            eq *= 1 + L * (cc[k] / cc[k - 1] - 1)
            sma5 = (s4[k - 1] + p[k]) / 5 if not np.isnan(p[k]) else np.nan
            if not np.isnan(sma5) and p[k] > sma5:
                why = "bounce"
                break
        out.append({"underlying": u.key, "signal": c.index[i], "entry": c.index[i], "exit": c.index[k],
                    "days": k - i, "rsi": rsi, "ret": (eq - 1) * 100 - cost, "why": why})
        i = k + 1
    return out
