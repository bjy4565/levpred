"""실시간 예측·판정·기록. 학습과 같은 변수 함수(assemble)를 쓰고, 봉은 '저장본 + 오늘 받은 봉'을 컷오프에서 자른다."""
from __future__ import annotations

import hashlib
import json
import pickle
from datetime import timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd

from levpred.assemble import build_feature_frame, source_symbols
from levpred.config import ROOT, load_universe
from levpred.data.calendar import sessions
from levpred.features import DELAY
from levpred.labels import BAR, leff, load_bars, slot_schedule
from levpred.macro_features import macro_table

MD = ROOT / "models" / "live"
LIVE = ROOT / "data" / "live"
LOG = LIVE / "predictions.jsonl"
SIM_LOG = LIVE / "sim_predictions.jsonl"
KST = "Asia/Seoul"
CLUSTER = {"sp500": "us_big", "ndx100": "us_big", "tech": "us_big", "fang": "us_big",
           "energy": "energy", "oilgas": "energy", "ust7_10": "ust", "ust20": "ust"}
LATE_MIN = 30


# ---------- 슬롯 고르기 ----------
def pick_slot(now: pd.Timestamp, slot: str | None = None) -> pd.Series:
    """공개 시각이 now 이전인 가장 최근 슬롯(진입 전이어야 함). slot 지정 시 그 슬롯."""
    d0 = (now.tz_convert("America/New_York").normalize() - pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    d1 = (now + pd.Timedelta(days=4)).strftime("%Y-%m-%d")
    s = slot_schedule(d0, d1, complete_only=False)
    s = s[s["publish"] <= now]
    if slot:
        s = s[s["slot"] == slot]
    if s.empty:
        raise RuntimeError("공개된 슬롯이 없습니다")
    r = s.sort_values("publish").iloc[-1]
    if now > r["entry_bar"] + BAR:
        raise RuntimeError(f"최근 슬롯({r['session']} {r['slot']})의 진입 시각이 이미 지났습니다. 다음 슬롯 공개 후 실행하세요")
    return r


# ---------- 봉 ----------
def make_bar_source(cutoff: pd.Timestamp, fetch: bool):
    """저장된 5분봉 + (fetch=True면) Alpaca 최근 봉. 컷오프 이전에 끝난 봉만 반환."""
    live = {}
    if fetch:
        from alpaca.data.enums import Adjustment
        from levpred.data.alpaca_io import FIVE_MIN, fetch_bars, make_client, safe_end
        start = (cutoff - pd.Timedelta(days=5)).to_pydatetime()
        df = fetch_bars(make_client(), source_symbols(), FIVE_MIN, start, safe_end(), Adjustment.SPLIT)
        for sym, g in df.groupby("symbol"):
            live[sym] = g.set_index("timestamp")[["close", "vwap", "volume"]].astype(float)
    cache = {}

    def get(sym):
        if sym not in cache:
            b = load_bars(sym)
            if sym in live:
                b = pd.concat([b, live[sym]])
                b = b[~b.index.duplicated(keep="last")].sort_index()
            cache[sym] = b[b.index + BAR <= cutoff]
        return cache[sym]
    return get


# ---------- 예측 ----------
def load_models():
    with open(MD / "logit.pkl", "rb") as f:
        lg_ = pickle.load(f)
    mk = lgb.Booster(model_str=(MD / "market.txt").read_text(encoding="utf-8"))   # 한글 경로 대응
    mk_cols = json.loads((MD / "market_cols.json").read_text(encoding="utf-8"))
    meta = json.loads((MD / "meta.json").read_text(encoding="utf-8"))
    return lg_, mk, mk_cols, meta


def predict(row: pd.Series, get_bars) -> pd.DataFrame:
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_baselines import design  # 학습과 같은 설계 함수

    lg_, mk, mk_cols, meta = load_models()
    sched = pd.DataFrame([row[["session", "slot", "publish", "entry_bar", "exit_bar", "early_close"]]])
    f = build_feature_frame(sched, sessions(), get_bars)
    X, _ = design(f, lg_["num"], lg_["scaler"])
    X = X.reindex(columns=lg_["columns"], fill_value=0.0)
    f["p"] = lg_["model"].predict_proba(X)[:, 1]
    mrow = f[f["underlying"] == "sp500"].copy()
    mac = macro_table([pd.Timestamp(row["session"])])
    for c in mac.columns:
        mrow[c] = mac.iloc[0][c]
    f["p_mkt"] = float(mk.predict(mrow[mk_cols])[0])
    f["beta"] = f["underlying"].map(meta["beta"]).fillna(1.0)
    return f, meta


# ---------- 판정 ----------
def todays_buys(session) -> list[dict]:
    if not LOG.exists():
        return []
    out, seen = [], set()
    for line in LOG.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["session"] == str(session) and r["slot"] not in seen and not r.get("simulated"):
            seen.add(r["slot"])
            out += r["decision"]["buys"]
    return out


def decide(f: pd.DataFrame, meta: dict, row: pd.Series, prior_buys: list[dict]) -> dict:
    uni = {u.key: u for u in load_universe()}
    rules = meta["rules"]
    cost = rules["cost_roundtrip_pct"]
    f = f.copy()
    f["L"] = f["underlying"].map(lambda k: uni[k].bull_lev)
    f["product"] = f["underlying"].map(lambda k: uni[k].bull)
    le = leff(f["L"].to_numpy(float), f["gap_now"].fillna(0).to_numpy(float))
    f["exp"] = np.abs(le) * (2 * f["p"] - 1).abs() * 0.798 * f["sigma_ref"] - cost
    f["c_up"] = f["p"] > 0.5
    f["c_conf"] = (f["p"] - 0.5).abs() >= meta["conf_threshold"]
    f["c_exp"] = f["exp"] > 0
    f["c_mkt"] = np.sign(f["p_mkt"] - 0.5) * np.sign(f["beta"]) > 0
    vol = float(f.loc[f["underlying"] == "sp500", "spy_vol_20d"].iloc[0])
    vol_ok = vol >= meta["vol_threshold"]
    f["ok"] = f["c_up"] & f["c_conf"] & f["c_exp"] & f["c_mkt"] & vol_ok
    used = {CLUSTER.get(b["underlying"], b["underlying"]) for b in prior_buys}
    room = rules["max_per_day"] - len(prior_buys)
    buys = []
    for _, r in f[f["ok"]].sort_values("exp", ascending=False).iterrows():
        cl = CLUSTER.get(r["underlying"], r["underlying"])
        if room <= 0 or cl in used:
            continue
        used.add(cl)
        room -= 1
        stop = float(leff(r["L"], 0.0) * -rules["stop_underlying_pct"])
        buys.append({"underlying": r["underlying"], "product": r["product"], "lev": float(r["L"]),
                     "p": round(float(r["p"]), 4), "exp_net_pct": round(float(r["exp"]), 3),
                     "stop_product_pct": round(stop, 1)})
    reason = []
    if not vol_ok:
        reason.append(f"시장 변동성 낮음({vol:.2f} < {meta['vol_threshold']:.2f})")
    if not f["ok"].any() and vol_ok:
        reason.append("조건을 모두 통과한 종목 없음")
    if f["ok"].any() and not buys:
        reason.append("오늘 매수 한도(2종목) 또는 같은 묶음 중복")
    return {"buys": buys, "vol": round(vol, 4), "vol_ok": bool(vol_ok), "p_mkt": round(float(f["p_mkt"].iloc[0]), 4),
            "reason": reason, "table": f}


# ---------- 기록(추가만, 해시 체인) ----------
def append_log(rec: dict, path=None) -> dict:
    LOG_ = path or LOG
    LIVE.mkdir(parents=True, exist_ok=True)
    prev = "0" * 64
    if LOG_.exists():
        lines = LOG_.read_text(encoding="utf-8").splitlines()
        if lines:
            prev = json.loads(lines[-1])["hash"]
    rec = {**rec, "prev_hash": prev}
    body = json.dumps(rec, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    rec["hash"] = hashlib.sha256(body.encode("utf-8")).hexdigest()
    with open(LOG_, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    return rec


def verify_log() -> tuple[bool, int]:
    if not LOG.exists():
        return True, 0
    prev = "0" * 64
    lines = LOG.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        r = json.loads(line)
        h = r.pop("hash")
        if r["prev_hash"] != prev:
            return False, i
        body = json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if hashlib.sha256(body.encode("utf-8")).hexdigest() != h:
            return False, i
        prev = h
    return True, len(lines)


def kst(ts) -> str:
    return pd.Timestamp(ts).tz_convert(KST).strftime("%m/%d %H:%M")
