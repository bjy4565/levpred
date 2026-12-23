"""슬롯 일정 → 모델 입력 변수 표. 학습(build_features)과 실시간 예측(predict_now)이 같은 함수를 쓴다.

get_bars(sym) -> 5분봉 DataFrame(index=timestamp UTC, close/vwap/volume).
학습 땐 저장된 parquet, 실시간엔 Alpaca 최근 봉을 넘기면 된다(학습·운영 불일치 방지).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from levpred.config import load_universe
from levpred.features import scale_for_leverage, slot_features

MARKET = {"SPY": "spy", "TLT": "tlt", "XLE": "xle", "GDX": "gdx"}
SLOTS = ["morning", "preopen", "h10", "h11", "h12", "h13", "h14", "h15"]
GROUPS = ["us_index", "sector", "bond", "intl"]


def source_symbols() -> list[str]:
    """변수 계산에 필요한 종목(시장 4종 + 기초자산 대용)."""
    syms = list(MARKET)
    for u in load_universe():
        syms.append(u.proxy if u.proxy else (u.bear if u.bear else u.bull))
    return list(dict.fromkeys(syms))


def build_feature_frame(sched: pd.DataFrame, sch: pd.DataFrame, get_bars: Callable[[str], pd.DataFrame],
                        log: Callable[[str], None] = lambda m: None) -> pd.DataFrame:
    """sched: session, slot, publish, entry_bar, exit_bar, early_close. 반환: (session, slot, underlying)별 변수."""
    sched = sched.reset_index(drop=True)
    mk = []
    for sym, p in MARKET.items():
        f = slot_features(get_bars(sym), sched, sch)[["ret_1d", "ret_5d", "ret_20d", "gap_now", "ret_since_open", "vol_20d"]]
        mk.append(f.add_prefix(f"{p}_"))
    market = pd.concat([sched[["session", "slot"]]] + mk, axis=1)

    parts = []
    for i, u in enumerate(load_universe()):
        if u.proxy:
            f = slot_features(get_bars(u.proxy), sched, sch)
        else:
            sym, L = (u.bear, u.bear_lev) if u.bear else (u.bull, u.bull_lev)
            f = scale_for_leverage(slot_features(get_bars(sym), sched, sch), L)
        f = pd.concat([sched[["session", "slot", "early_close"]], f], axis=1)
        f["underlying"] = u.key
        f["asset_id"] = i
        f["group_id"] = GROUPS.index(u.group)
        parts.append(f)
        log(f"  {u.key} 완료")
    ds = pd.concat(parts, ignore_index=True).merge(market, on=["session", "slot"], how="left")
    ds["rel_5d"] = ds["ret_5d"] - ds["spy_ret_5d"]
    ds["rel_20d"] = ds["ret_20d"] - ds["spy_ret_20d"]
    ds["rel_gap"] = ds["gap_now"] - ds["spy_gap_now"]
    ds["slot_id"] = ds["slot"].map({s: i for i, s in enumerate(SLOTS)})
    sess = pd.to_datetime(ds["session"])
    ds["weekday"] = sess.dt.weekday
    ds["month_end"] = sess.dt.is_month_end.astype(int) | (sess + pd.offsets.BDay(1)).dt.month.ne(sess.dt.month).astype(int)
    ds["early_close"] = ds["early_close"].astype(int)
    ds["sigma_ref"] = ds["ewm_vol"] * np.sqrt(ds["remain_min"] / 390)
    return ds
